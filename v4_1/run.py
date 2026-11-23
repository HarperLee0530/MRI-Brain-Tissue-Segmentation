"""Read archived selection first, then score reused and threshold-only predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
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
from src.v2.experiment import fingerprint as v2_fingerprint
from v3.run import Bank, configure_data, read, write
from v4.gate import combine, evaluate, vote_counts
from v4.run import ROOT, archive_prediction, load_prediction, sha, splits
from v4_1.selection import RECALLS, decisions

MODES=("replay","smoke","full")


def output_manifest(source):
    """This stage never reads outer predictions or their outcome scores."""
    cfg=read(ROOT/"v4_1/config.json")
    v4=ROOT/"results/v4/full"/cfg["source_run"]
    v4manifest=read(v4/"manifest.json")
    v4accept=read(v4/"acceptance.json")
    assert v4accept["frozen_G0_exact"] and v4accept["full_volume_rescore"]
    assert v4accept["records"]==160 and v4accept["folds"]==5
    cv=v4manifest["config"]
    v3=ROOT/"results/v3/full"/cv["v3_run"]
    v2=read(ROOT/"results/v2/experiments/full"/cv["v3"]["v2_run"]/"manifest.json")
    assert v4manifest["folds"]==read(v3/"manifest.json")["folds"]==v2["folds"]
    configure_data(source)
    assert v2_fingerprint(v2["config"])==cv["v3"]["v2_run"]
    inputs=[v4/"manifest.json",v4/"acceptance.json",*sorted((v4/"selection").glob("*.json"))]
    code=[p for folder in ("v3","v4","v4_1") for p in sorted((ROOT/folder).glob("*.py")) if p.name!="report.py"]
    files={p.relative_to(ROOT).as_posix():sha(p) for p in inputs+code}
    fingerprint=hashlib.sha256(json.dumps([cfg,files],sort_keys=True).encode()).hexdigest()[:12]
    manifest=dict(run_id=fingerprint,config=cfg,source_v4_config=cv,
                  folds=v4manifest["folds"],hashes=files,metric=v4manifest["metric"],
                  threshold_evidence="archived V4 subject-level inner metrics",
                  training=False,outer_tuning=False,
                  undefined_recall_policy="fail closed for enabled candidate if a validation subject lacks any true class")
    return manifest,v4,v3


def replay(manifest,v4):
    cfg=manifest["config"]
    baseline={}
    conservative={}
    for fold in manifest["folds"]:
        f=fold["fold"]
        record=read(v4/"selection"/f"f{f}.json")
        train,val,subtrain,subval=splits(fold,manifest["source_v4_config"],"full")
        assert record["test"]==fold["test"] and record["training"]==train and record["validation"]==val
        assert record["recipe_train"]==subtrain and record["recipe_validation"]==subval
        assert set(val).isdisjoint(fold["test"])
        support={}
        for sid in val:
            _,truth,_=load_data.load_subject(sid)
            n=np.bincount(truth.ravel(),minlength=4)
            support[sid]=dict(zip(RECALLS,[int(x) for x in [*n[1:],n[1:].sum()]]))
        result=decisions(record,support,cfg)
        baseline[str(f)]=dict(spec=result["old"]["spec"],validation=val,replayed=True)
        conservative[str(f)]=dict(validation=val,class_support=support,**result)
        print(f"fold {f}: {result['old']['spec']} -> {result['new']['spec']} ({result['reason']})",flush=True)
    return baseline,conservative


def artifact_paths(manifest,v4,v3):
    paths=[v4/"per_subject.csv",v3/"manifest.json"]
    for fold in manifest["folds"]:
        f=fold["fold"]
        for sid in fold["test"]:
            for noise in manifest["source_v4_config"]["v3"]["noise"]:
                paths += [archive_prediction(v3,f,sid,noise),
                          v4/"predictions"/f"f{f}_G3_{sid}_{noise:.2f}.npz"]
        chosen=read(v4/"selection"/f"f{f}.json")["G3"]
        if chosen:
            paths += [v4/"models"/f"f{f}_{chosen['group']}.{ext}" for ext in ("json","joblib")]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def score_fold(source,out,v4,v3,fold,manifest,decision,smoke):
    configure_data(source)
    with threadpool_limits(limits=1):
        f=fold["fold"]
        cv=manifest["source_v4_config"]
        bank=Bank(cv["v3"])
        old,new=decision["old"],decision["new"]
        fitted=None
        if new["spec"] and new["max_rejected_votes"]!=old["max_rejected_votes"]:
            group=new["spec"]["group"]
            path=v4/"models"/f"f{f}_{group}.joblib"
            evidence=read(path.with_suffix(".json"))
            assert evidence["model_sha256"]==sha(path)
            assert evidence["spec"]==old["spec"]
            assert set(evidence["training"])==set(fold["train"])
            assert {k:v for k,v in old["spec"].items() if k!="threshold"}=={
                k:v for k,v in new["spec"].items() if k!="threshold"}
            fitted=joblib.load(path)
        for sid in (fold["test"][:1] if smoke else fold["test"]):
            _,y,_,mask=bank.subject(sid)
            for level in cv["v3"]["noise"]:
                stem=f"f{f}_{sid}_{level:.2f}"
                cp=out/"checkpoints"/(stem+".json")
                if cp.exists():
                    continue
                first=archive_prediction(v3,f,sid,level)
                second=v4/"predictions"/f"f{f}_G3_{sid}_{level:.2f}.npz"
                a,b=load_prediction(first),load_prediction(second)
                secs=0.
                if new["spec"] is None:
                    c,destination,provenance=a,first,"R0 reuse: disabled"
                elif fitted is None:
                    c,destination,provenance=b,second,"R1 reuse: equivalent threshold"
                else:
                    started=perf_counter()
                    v=vote_counts(bank,sid,new["spec"]["group"],level,fitted,cv["k"],cv["v3"]["batch"])[new["spec"]["k"]]
                    # Verify the same reloaded scaler, KNN and vote prefixes reproduce the old formal predictions.
                    p=combine(a,mask,v,old["spec"]["k"],old["spec"]["threshold"])
                    assert np.array_equal(p,b),"Frozen V4 reload failed to reproduce R1"
                    c=combine(a,mask,v,new["spec"]["k"],new["spec"]["threshold"])
                    secs=perf_counter()-started
                    if new["max_rejected_votes"]<=old["max_rejected_votes"]:
                        assert not np.any((a>0)&(b>0)&(c==0))
                    else:
                        assert not np.any((a>0)&(b==0)&(c>0))
                    destination=out/"predictions"/(stem+".npz")
                    temp=destination.with_suffix(".tmp")
                    with temp.open("wb") as stream:
                        np.savez_compressed(stream,prediction=c)
                    os.replace(temp,destination)
                    provenance="new threshold, frozen veto model"
                records=[]
                for method,p,path,kind in [
                    ("R0",a,first,"V3 archive"),("R1",b,second,"V4 archive"),("R2",c,destination,provenance)
                ]:
                    records.append(dict(fold=f,subject=sid,noise=level,group=method,
                                        prediction_path=path.relative_to(ROOT).as_posix(),origin=kind,
                                        gate_seconds=secs if method=="R2" else 0.,**evaluate(y,p,a,mask)))
                write(cp,records)
            print(f"{'smoke' if smoke else 'full'} fold {f} verified {sid}",flush=True)


def verify(out,v4,v3,manifest,selections,archived,smoke):
    rows=[r for path in sorted((out/"checkpoints").glob("*.json")) for r in read(path)]
    keys={(r["fold"],r["subject"],r["noise"],r["group"]) for r in rows}
    expected={(f["fold"],sid,n,g) for f in manifest["folds"] for sid in (f["test"][:1] if smoke else f["test"])
              for n in manifest["source_v4_config"]["v3"]["noise"] for g in ("R0","R1","R2")}
    assert len(keys)==len(rows) and keys==expected
    records=pd.read_csv(v4/"per_subject.csv")
    historic={(int(r["fold"]),r["subject"],r["noise"],r["group"]):r for r in records.to_dict("records")
              if r["group"] in ("G0","G3")}
    subjects={}
    n_inferred=0
    for row in rows:
        f,sid,n,group=row["fold"],row["subject"],row["noise"],row["group"]
        if sid not in subjects:
            image,y,sp=load_data.load_subject(sid)
            subjects[sid]=y,load_data.foreground_mask(image,sp)
        y,mask=subjects[sid]
        ref=archive_prediction(v3,f,sid,n)
        a=load_prediction(ref)
        p=load_prediction(ROOT/row["prediction_path"])
        actual=evaluate(y,p,a,mask)
        assert all(row[k]==v for k,v in actual.items())
        if group in ("R0","R1"):
            field=historic[(f,sid,n,"G0" if group=="R0" else "G3")]
            assert json.loads(field["confusion_matrix_4"])==actual["confusion_matrix_4"]
            for k in ["macro_f1",*RECALLS,"background_false_positive_rate","rejected_total"]:
                assert np.isclose(field[k],actual[k],rtol=0,atol=1e-12)
        if group=="R2":
            choice=selections[str(f)]["new"]
            if choice["spec"] is None:
                assert np.array_equal(p,a)
            if row["origin"].startswith("new threshold"):
                n_inferred+=1
    assert archived==artifact_paths(manifest,v4,v3)
    pd.DataFrame(rows).to_csv(out/"per_subject.csv",index=False)
    write(out/"acceptance.json",dict(mode="smoke" if smoke else "full",run_id=out.name,
           subjects=len(subjects),records=len(rows),original_selection_replay=True,archives_unchanged=True,
           R0_R1_match=True,saved_predictions_rescored=True,threshold_only=True,outer_labels_used_in_selection=False,
           new_inference_records=n_inferred,training_performed=False))
    print(f"Verified {len(rows)} records and {n_inferred} new threshold predictions: {out}",flush=True)


def run(source,mode,jobs):
    manifest,v4,v3=output_manifest(source)
    baseline,conservative=replay(manifest,v4)
    out=ROOT/"results/v4_1"/mode/manifest["run_id"]
    out.mkdir(parents=True,exist_ok=True)
    write(out/"original_selection_replay.json",baseline)
    write(out/"conservative_selection.json",conservative)
    write(out/"manifest.json",dict(mode=mode,**manifest))
    if mode=="replay":
        return
    if mode=="full":
        smoke=read(ROOT/"results/v4_1/smoke"/out.name/"acceptance.json")
        assert smoke["saved_predictions_rescored"] and smoke["mode"]=="smoke"
    archived=artifact_paths(manifest,v4,v3)
    write(out/"archived_fingerprints.json",archived)
    for dirname in ("checkpoints","predictions"):
        (out/dirname).mkdir(exist_ok=True)
    for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[var]="1"
    with ProcessPoolExecutor(max_workers=min(5,jobs)) as pool:
        futures=[pool.submit(score_fold,source,out,v4,v3,f,manifest,conservative[str(f["fold"])],mode=="smoke")
                 for f in manifest["folds"]]
        for future in futures:
            future.result()
    verify(out,v4,v3,manifest,conservative,archived,mode=="smoke")
    (ROOT/"results/v4_1"/f"LATEST_{mode.upper()}.txt").write_text(out.relative_to(ROOT).as_posix(),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data-project",type=lambda p:Path(p).resolve(),required=True)
    p.add_argument("--mode",choices=MODES,default="replay")
    p.add_argument("--jobs",type=int,default=5)
    a=p.parse_args()
    run(a.data_project,a.mode,a.jobs)

