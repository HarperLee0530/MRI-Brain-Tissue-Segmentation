"""Nested binary gate experiment. Outer tissue predictions always come from V3."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data import load_data
from src.data.splits import inner_split
from src.v2.experiment import fingerprint as v2_fingerprint
from src.v2.metrics import confusion, VERSION
from v3.methods import Spec
from v3.run import Bank, candidate_plan, configure_data, fit, partition, read, score, write
from v4.gate import (GateSpec, assess, combine, confusion_by_votes, evaluate,
                     evaluate_vote_table, fit_gate, training_plan, validation_metrics, vote_counts)

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("G1","G2")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def spec_from(data):
    return Spec(**dict(data,local=tuple(data["local"])))


def archive_prediction(root, f, sid, level):
    return root/"predictions"/f"f{f}_selected_{sid}_{level:.2f}.npz"


def load_prediction(path):
    with np.load(path,allow_pickle=False) as data:
        return data["prediction"]


def splits(fold, config, mode):
    train, val = partition(fold,config["seed"])
    if mode=="smoke":
        return train,val,[],[]
    recipe_train,recipe_val = inner_split(train,config["seed"]+100+fold["fold"])
    expected = [set(recipe_train),set(recipe_val),set(val),set(fold["test"])]
    if any(a&b for i,a in enumerate(expected) for b in expected[i+1:]):
        raise ValueError("Recipe, gate validation or outer test split overlap")
    if set(recipe_train+recipe_val)!=set(train):
        raise ValueError("Recipe selection must use only the gate training partition")
    return train,val,recipe_train,recipe_val


def average(results):
    keys = next(iter(results.values()))
    return {k:float(np.mean([r[k] for r in results.values()])) for k in keys}


def choose(trials, baseline, tolerance):
    """G1/G2 may serve as descriptive ablations even if G3 cannot adopt them."""
    by_group={}
    permitted=[]
    for trial in trials:
        trial["recall_drops"],trial["violations"] = assess(trial["mean"],baseline,tolerance)
    for group in GROUPS:
        options=[r for r in trials if r["spec"]["group"]==group]
        valid=[r for r in options if not r["violations"]]
        row=max(valid or options,key=lambda r:r["mean"]["macro_f1"])
        by_group[group]=row["spec"]
        if valid:
            permitted.append(row)
    winner=max(permitted,key=lambda r:r["mean"]["macro_f1"])["spec"] if permitted else None
    return by_group,winner


def tune(bank, fold, cfg, mode):
    v3 = cfg["v3"]
    k_values = cfg["k"]
    f = fold["fold"]
    seed = cfg["seed"]+f
    training,validation,recipe_train,recipe_val=splits(fold,cfg,mode)
    anchor=Spec(normalization=cfg["proxy_fixed_anchor_normalization"])
    if recipe_train:
        options,choice=candidate_plan(bank,dict(v3,rejection=[]),anchor,recipe_train,recipe_val,
                                      v3["budget"][mode],seed)
        proxy=options[choice["selected"]]
        recipe_evidence=dict(protocol="V3 core search wholly within gate fit IDs; fixed predeclared anchor",
                             choice=choice, candidates={n:asdict(s) for n,s in options.items()})
    else:
        proxy=anchor
        recipe_evidence=dict(protocol="fixed recipe for four-person smoke only")
    tissue=fit(bank,training,proxy,v3["budget"][mode],seed,v3["k"])
    assert set(tissue[2]["train"])==set(training)
    parts={}
    for sid in validation:
        _,y,_,mask=bank.subject(sid)
        _,pred,_=score(bank,tissue,sid,proxy,0.,[None],keep=True)
        original=pred[None]
        base=confusion(y,original)
        outside=np.zeros((4,4),dtype=np.int64)
        outside[:,0]=np.bincount(y[~mask],minlength=4)
        parts[sid]=y[mask],original[mask],base,outside
    baseline={sid:validation_metrics(part[2]) for sid,part in parts.items()}
    trials=[]
    samples={}
    for policy in cfg["sampling"]:
        plan=training_plan(bank,training,cfg["gate_budget"][mode],seed,policy)
        samples[policy]={sid:sample[2] for sid,sample in plan.items()}
        for group in GROUPS:
            gate=fit_gate(bank,plan,group,max(k_values))
            grid={(k,t):{} for k in k_values for t in cfg["thresholds"]}
            for sid,(truth,original,_,outside) in parts.items():
                votes=vote_counts(bank,sid,group,0.,gate,k_values,v3["batch"])
                for k in k_values:
                    histogram=confusion_by_votes(truth,original,votes[k],k)
                    for t in cfg["thresholds"]:
                        grid[k,t][sid]=validation_metrics(evaluate_vote_table(outside,histogram,k,t))
            for (k,t),metrics in grid.items():
                spec=GateSpec(group,policy,k,t)
                trials.append(dict(spec=asdict(spec),subjects=metrics,mean=average(metrics)))
    base=average(baseline)
    finalists,winner=choose(trials,base,cfg["recall_tolerance"])
    return dict(fold=f,training=training,validation=validation,test=fold["test"],
                recipe_train=recipe_train,recipe_validation=recipe_val,
                proxy=asdict(proxy),proxy_training=tissue[2],recipe=recipe_evidence,
                disabled=dict(mean=base,subjects=baseline),rejection_tolerance=cfg["recall_tolerance"],
                inner_binary_samples=samples,trials=trials,groups=finalists,G3=winner)


def save_gate(out,f,spec,bank,fold,cfg,mode):
    path=out/"models"/f"f{f}_{spec.group}.joblib"
    info=path.with_suffix(".json")
    if path.exists() and info.exists():
        return joblib.load(path),read(info)
    started=perf_counter()
    plan=training_plan(bank,fold["train"],cfg["gate_budget"][mode],cfg["seed"]+f,spec.sampling)
    fitted=fit_gate(bank,plan,spec.group,max(cfg["k"]))
    data=dict(spec=asdict(spec),training=list(plan),samples={sid:s[2] for sid,s in plan.items()},
              train_seconds=perf_counter()-started)
    temp=path.with_suffix(".tmp")
    joblib.dump(fitted,temp)
    os.replace(temp,path)
    data["model_sha256"]=sha(path)
    write(info,data)
    return fitted,data


def run_fold(source,out,arch,fold,cfg,mode):
    configure_data(source)
    with threadpool_limits(limits=1):
        execute_fold(out,arch,fold,cfg,mode)


def execute_fold(out,arch,fold,cfg,mode):
    f=fold["fold"]
    bank=Bank(cfg["v3"])
    planfile=out/"selection"/f"f{f}.json"
    if planfile.exists():
        plan=read(planfile)
    else:
        started=perf_counter()
        plan=tune(bank,fold,cfg,mode)
        plan["tuning_seconds"]=perf_counter()-started
        write(planfile,plan)
    print(f"{mode} fold {f}: G3 = {plan['G3']}",flush=True)
    fitted={}
    for group in GROUPS:
        spec=GateSpec(**plan["groups"][group])
        fitted[group]=save_gate(out,f,spec,bank,fold,cfg,mode)
    levels=cfg["v3"]["noise"]
    for sid in fold["test"]:
        _,y,_,mask=bank.subject(sid)
        for level in levels:
            path=out/"checkpoints"/f"f{f}_{sid}_{level:.2f}.json"
            if path.exists():
                continue
            source=archive_prediction(arch,f,sid,level)
            base=load_prediction(source)
            assert base.shape==y.shape and (base[mask]>0).all() and not base[~mask].any()
            selection=plan["G3"]
            names=["G0","G1","G2","G3"] if level==0 else ["G0","G3"]
            cached={}
            records=[]
            for name in names:
                chosen=plan["groups"][name] if name in GROUPS else selection if name=="G3" else None
                if chosen:
                    if chosen["group"] not in cached:
                        spec=GateSpec(**chosen)
                        gate,model_data=fitted[spec.group]
                        started=perf_counter()
                        votes=vote_counts(bank,sid,spec.group,level,gate,cfg["k"],cfg["v3"]["batch"])
                        pred=combine(base,mask,votes[spec.k],spec.k,spec.threshold)
                        cached[spec.group]=pred,perf_counter()-started,model_data
                    pred,speed,model_data=cached[chosen["group"]]
                    assert model_data["spec"]==chosen
                else:
                    pred,speed,model_data=combine(base,mask),0.,None
                if name!="G0":
                    predfile=out/"predictions"/f"f{f}_{name}_{sid}_{level:.2f}.npz"
                    temp=predfile.with_suffix(".tmp")
                    with temp.open("wb") as stream:
                        np.savez_compressed(stream,prediction=pred)
                    os.replace(temp,predfile)
                records.append(dict(fold=f,subject=sid,noise=level,group=name,
                                    configuration=chosen, gate_seconds=speed,
                                    train_seconds=model_data["train_seconds"] if model_data else 0.,
                                    archived_prediction_sha256=sha(source), **evaluate(y,pred,base,mask)))
            write(path,records)
        print(f"{mode} fold {f}: saved {sid}",flush=True)


def verify(out, arch, cfg, folds, before, mode):
    records=[r for path in sorted((out/"checkpoints").glob("*.json")) for r in read(path)]
    keys={(r["fold"],r["subject"],r["noise"],r["group"]) for r in records}
    expected={(f["fold"],sid,n,g) for f in folds for sid in f["test"]
              for n in cfg["v3"]["noise"] for g in (("G0","G1","G2","G3") if n==0 else ("G0","G3"))}
    assert len(keys)==len(records) and keys==expected
    archived=pd.read_csv(arch/"per_subject.csv")
    lookup={(r.subject,r.noise):json.loads(r.confusion_matrix_4) for r in
            archived[archived.method=="selected"].itertuples()}
    training=[]
    for fold in folds:
        f=fold["fold"]
        plan=read(out/"selection"/f"f{f}.json")
        assert (plan["training"],plan["validation"],plan["recipe_train"],plan["recipe_validation"])==splits(fold,cfg,mode)
        assert plan["test"]==fold["test"] and plan["proxy_training"]["train"]==plan["training"]
        for trial in plan["trials"]:
            assert set(trial["subjects"])==set(plan["validation"])
            for key,val in average(trial["subjects"]).items():
                assert np.isclose(val,trial["mean"][key],rtol=0,atol=1e-12)
        finalists,winner=choose(plan["trials"],plan["disabled"]["mean"],cfg["recall_tolerance"])
        assert finalists==plan["groups"] and winner==plan["G3"]
        models={g:read(out/"models"/f"f{f}_{g}.json") for g in GROUPS}
        a,b=models["G1"],models["G2"]
        assert set(a["training"])==set(b["training"])==set(fold["train"])
        assert set(a["samples"])==set(b["samples"])==set(fold["train"])
        assert all(sum(a["samples"][s])==sum(b["samples"][s]) for s in fold["train"])
        for group in GROUPS:
            info=models[group]
            assert info["spec"]==plan["groups"][group]
            assert info["model_sha256"]==sha(out/"models"/f"f{f}_{group}.joblib")
            for sid,(other,tissue) in info["samples"].items():
                training.append(dict(fold=f,group=group,subject=sid,sampling=info["spec"]["sampling"],
                                     Other=other,Tissue=tissue,total=other+tissue,other_fraction=other/(other+tissue)))
    subjects={}
    for r in records:
        f,sid,n,g=r["fold"],r["subject"],r["noise"],r["group"]
        if sid not in subjects:
            x,y,sp=load_data.load_subject(sid)
            subjects[sid] = y,load_data.foreground_mask(x,sp)
        y,mask=subjects[sid]
        oldpath=archive_prediction(arch,f,sid,n)
        assert r["archived_prediction_sha256"]==before[oldpath.relative_to(arch).as_posix()]
        base=load_prediction(oldpath)
        pred=base if g=="G0" else load_prediction(out/"predictions"/f"f{f}_{g}_{sid}_{n:.2f}.npz")
        m=evaluate(y,pred,base,mask)
        assert all(m[k]==r[k] for k in m)
        if r["configuration"] is None:
            assert np.array_equal(base,pred)
        if g=="G0":
            assert m["confusion_matrix_4"]==lookup[(sid,n)]
    assert before==source_digest(arch,folds,cfg)
    pd.DataFrame(records).to_csv(out/"per_subject.csv",index=False)
    pd.DataFrame(training).to_csv(out/"training_samples.csv",index=False)
    write(out/"acceptance.json",dict(mode=mode,run_id=out.name,subjects=len(subjects),folds=len(folds),
                                     records=len(records), frozen_G0_exact=True, archives_unchanged=True,
                                     splits_and_inner_selection_verified=True, equal_budget=True,
                                     full_volume_rescore=True))
    print(f"Accepted {len(records)} scores: {out}",flush=True)


def source_digest(arch,folds,cfg):
    files=[arch/"manifest.json",arch/"acceptance.json",arch/"per_subject.csv"]
    files += [archive_prediction(arch,f["fold"],sid,n) for f in folds for sid in f["test"]
              for n in cfg["v3"]["noise"]]
    if arch.parent.name=="full":
        for f in folds:
            number=f["fold"]
            files += [arch/"models"/f"f{number}_selected.{ext}" for ext in ("json","joblib")]
            files += [arch/"selection"/f"fold_{number}.json"]
    return {p.relative_to(arch).as_posix():sha(p) for p in files}


def run(source,mode,jobs):
    cfg=read(ROOT/"v4/config.json")
    configure_data(source)
    old=ROOT/"results/v3/full"/cfg["v3_run"]
    frozen=read(old/"manifest.json")
    cfg["v3"]=frozen["config"]
    reference=read(ROOT/"results/v2/experiments/full"/cfg["v3"]["v2_run"]/"manifest.json")
    assert v2_fingerprint(reference["config"])==cfg["v3"]["v2_run"]
    arch=ROOT/"results/v3"/mode/cfg["v3_run"]
    ok=read(arch/"acceptance.json")
    assert ok["mode"]==mode and ok["prediction_rescore"]=="passed"
    folds=read(arch/"manifest.json")["folds"]
    if mode=="full":
        assert folds==reference["folds"] and ok["records"]==580
        for fold in folds:
            f=fold["fold"]
            saved=read(arch/"models"/f"f{f}_selected.json")
            plan=read(arch/"selection"/f"fold_{f}.json")
            assert set(saved["train"])==set(fold["train"])
            assert saved["spec"]==plan["specs"][plan["selection"]["selected"]]
    before=source_digest(arch,folds,cfg)
    source_code={p.relative_to(ROOT).as_posix():sha(p) for folder in ("v3","v4")
                 for p in sorted((ROOT/folder).glob("*.py")) if p.name!="report.py"}
    shared_config=json.dumps([cfg,source_code],sort_keys=True).encode()
    family=hashlib.sha256(shared_config).hexdigest()[:12]
    rid=hashlib.sha256(shared_config+json.dumps(before,sort_keys=True).encode()).hexdigest()[:12]
    out=ROOT/"results/v4"/mode/rid
    if mode=="full":
        passed=[read(p) for p in (ROOT/"results/v4/smoke").glob("*/manifest.json")
                if (p.parent/"acceptance.json").exists()]
        assert any(p["protocol_fingerprint"]==family for p in passed),"Run same-protocol smoke first"
    for directory in ("checkpoints","models","selection","predictions"):
        (out/directory).mkdir(parents=True,exist_ok=True)
    write(out/"manifest.json",dict(mode=mode,run_id=rid,protocol_fingerprint=family,
                                   config=cfg,source_sha256=source_code,archived_sha256=before,
                                   folds=folds,tissue_outer="frozen archived V3 predictions",metric=VERSION))
    for var in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[var]="1"
    with ProcessPoolExecutor(max_workers=min(jobs,len(folds))) as pool:
        futures=[pool.submit(run_fold,source,out,arch,f,cfg,mode) for f in folds]
        for future in futures:
            future.result()
    verify(out,arch,cfg,folds,before,mode)
    (ROOT/"results/v4"/f"LATEST_{mode.upper()}.txt").write_text(out.relative_to(ROOT).as_posix(),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data-project",required=True,type=lambda value: Path(value).resolve())
    p.add_argument("--mode",choices=["smoke","full"],default="smoke")
    p.add_argument("--jobs",type=int,default=5)
    a=p.parse_args()
    run(a.data_project,a.mode,a.jobs)

