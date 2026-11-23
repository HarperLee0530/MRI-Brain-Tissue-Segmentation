"""Audit frozen artifacts and diagnose errors without selecting a new model."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import itertools
import json
import os
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, uniform_filter
from scipy.stats import rankdata
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

from src.data import load_data
from src.v2.methods import normalize, physical_window
from src.v2.metrics import confusion, from_confusion
from v3.methods import Spec, decide, scale_features
from v3.run import Bank, configure_data, fit, partition, read, write

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "results/v3/full/667641b258c8"
OUT = ROOT / "results/v3/diagnostics/bottleneck_analysis"
V2_REL = Path("results/v2/experiments/full/36f4c55febf9")
TISSUES = ["CSF", "GM", "WM"]
WEIGHTS = [0., .25, .5, 1., 2.]
CONTRASTS = ["202_3","110_3","205_3","16_3","12_3","8_4","5_8"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matrix_metrics(y, p):
    return from_confusion(confusion(y, p))


def scores(m):
    return {key: m[key] for key in ["macro_f1", *[f"{t}_f1" for t in TISSUES],
                                    *[f"{t}_precision" for t in TISSUES],
                                    *[f"{t}_recall" for t in TISSUES],
                                    "background_false_positive_rate", "predicted_tissue_contamination",
                                    "confusion_matrix_4"]}


def divide(n, d):
    return n / d if d else float("nan")


def oracle_matrices(y, mask):
    inner = np.bincount(y[mask], minlength=4)
    outer = np.bincount(y[~mask], minlength=4)
    allowed = np.diag(inner)
    allowed[:,0] += outer
    cases = {"oracle_allow_other": allowed}
    for i, t in enumerate(TISSUES,1):
        forced = allowed.copy()
        forced[0,0] -= inner[0]
        forced[0,i] += inner[0]
        cases["forced_other_to_"+t] = forced
    return inner, outer, cases


def distance_to_exterior(region, spacing):
    # Padding explicitly counts the volume edge as exterior.
    return distance_transform_edt(np.pad(region,1), sampling=spacing)[1:-1,1:-1,1:-1]


def region_band(distance):
    return np.digitize(distance, [2.,5.], right=True)


def overlap(values, truth):
    a, b = values[truth==0], values[truth>0]
    if not len(a) or not len(b):
        return dict(overlap=float("nan"), separability=float("nan"))
    low, high = np.quantile(values,[.005,.995])
    if high<=low:
        return dict(overlap=1., separability=.5)
    edges = np.r_[-np.inf,np.linspace(low,high,40),np.inf]
    counts_a = np.histogram(a,edges)[0]/len(a)
    counts_b = np.histogram(b,edges)[0]/len(b)
    ranks = rankdata(np.r_[a,b])
    auc = (ranks[len(a):].sum()-len(b)*(len(b)+1)/2)/(len(a)*len(b))
    return dict(overlap=np.minimum(counts_a,counts_b).sum(), separability=max(auc,1-auc),
                Other_median=float(np.median(a)), tissue_median=float(np.median(b)))


def artifact(source, fold, sid):
    v2 = source / V2_REL / "predictions" / f"selected_f{fold}_KNN_nested_selected_{sid}_0.00.npy"
    v3 = V3/"predictions"/f"f{fold}_selected_{sid}_0.00.npz"
    with np.load(v3,allow_pickle=False) as pack:
        new = pack["prediction"]
    return np.load(v2,allow_pickle=False),new,v2,v3


def offline(source, meta):
    frame = pd.read_csv(V3/"per_subject.csv")
    prev = pd.read_csv(source/V2_REL/"tables/per_subject.csv")
    prev = prev[(prev.phase=="selected") & (prev.algorithm=="KNN") & (prev.noise==0)].set_index("subject")
    clean = frame[(frame.method=="selected") & (frame.noise==0)].set_index("subject")
    f0 = frame[(frame.method=="F0") & (frame.noise==0)].set_index("subject")
    training = pd.read_csv(V3/"training_samples.csv")
    reference = training[training.method=="F0"].set_index(["fold","subject"]).total
    assert len(frame)==580 and not frame.duplicated(["fold","subject","method","noise"]).any()
    for row in frame.itertuples():
        canonical = from_confusion(np.array(json.loads(row.confusion_matrix_4)))
        np.testing.assert_allclose([getattr(row,k) for k in ["macro_f1",*[f"{t}_f1" for t in TISSUES]]],
                                   [canonical[k] for k in ["macro_f1",*[f"{t}_f1" for t in TISSUES]]],atol=1e-12,rtol=0)
    assert len(clean)==len(f0)==len(prev)==20
    subjects, oracle, edges, csf, gate, on_disk = [], [], [], [], [], []
    for f in meta["folds"]:
        fold = f["fold"]
        plan = read(V3/"selection"/f"fold_{fold}.json")
        s = plan["selection"]
        saved = read(V3/"models"/f"f{fold}_selected.json")
        assert set(saved["train"])==set(f["train"]) and not set(saved["train"]) & set(f["test"])
        assert saved["spec"]==plan["specs"][s["selected"]]
        assert partition(f,meta["config"]["seed"]) == (s["inner_train"],s["inner_validation"])
        assert s["selected"]==max(s["finalists"],key=lambda n:s["scores"][n]["None"]["mean"])
        for sid,counts in saved["sample_counts"].items():
            assert sum(counts)==reference.loc[fold,sid]
            actual = training[(training.fold==fold)&(training.subject==sid)&(training.method=="selected")].iloc[0]
            assert counts[1:]==actual[TISSUES].tolist()
        for sid in f["test"]:
            image,y,spacing = load_data.load_subject(sid)
            mask = load_data.foreground_mask(image,spacing)
            old,new,oldpath,newpath = artifact(source,fold,sid)
            previous,current = matrix_metrics(y,old),matrix_metrics(y,new)
            assert previous["confusion_matrix_4"]==json.loads(prev.loc[sid,"confusion_matrix_4"])==json.loads(f0.loc[sid,"confusion_matrix_4"])
            assert current["confusion_matrix_4"]==json.loads(clean.loc[sid,"confusion_matrix_4"])
            assert (new[mask]>0).all() and (new[~mask]==0).all()
            on_disk.append(dict(subject=sid,fold=fold,V2_prediction_sha256=sha(oldpath),V3_prediction_sha256=sha(newpath)))
            inner,outer,scenes = oracle_matrices(y,mask)
            assert inner[0]==current["background_false_positives"]
            row = dict(subject=sid,fold=fold,mask_voxels=int(mask.sum()),volume_voxels=y.size,
                       tissue_coverage=divide(inner[1:].sum(),inner[1:].sum()+outer[1:].sum()),
                       mask_other_fraction=divide(inner[0],inner.sum()),
                       forced_other_voxels=inner[0],forced_other_rate=divide(inner[0],inner[0]+outer[0]),
                       forced_other_fraction_of_full_volume=divide(inner[0],y.size),
                       missed_outside=outer[1:].sum(),
                       V2_macro=previous["macro_f1"],V3_macro=current["macro_f1"])
            row["tissue_omission_rate"] = 1-row["tissue_coverage"]
            row["delta_macro"] = row["V3_macro"]-row["V2_macro"]
            for i,t in enumerate(TISSUES,1):
                row[f"{t}_mask_recall"] = divide(inner[i],inner[i]+outer[i])
                row[f"{t}_outside"] = outer[i]
                row[f"{t}_delta"] = current[t+"_f1"]-previous[t+"_f1"]
            for name, cm in scenes.items():
                m = from_confusion(cm)
                if name=="oracle_allow_other":
                    for t in TISSUES:
                        r = row[f"{t}_mask_recall"]
                        np.testing.assert_allclose(m[t+"_f1"],2*r/(1+r))
                    row["oracle_gap"] = m["macro_f1"]-current["macro_f1"]
                oracle.append(dict(subject=sid,scenario=name,**scores(m),gap=m["macro_f1"]-current["macro_f1"]))
            cm = np.asarray(current["confusion_matrix_4"])
            altered = cm.copy()
            altered[0,0] += cm[0,1:].sum()
            altered[0,1:] = 0
            row.update(scores(current))
            row["perfect_other_only_macro"] = from_confusion(altered)["macro_f1"]
            for t in TISSUES:
                row[f"{t}_f1_gain_removing_other_fp"] = from_confusion(altered)[t+"_f1"]-current[t+"_f1"]
            for i,t in enumerate(TISSUES,1):
                row["Other_to_"+t],row[t+"_to_Other"] = cm[0,i],cm[i,0]
            row["mri_p01"],row["mri_p50"],row["mri_p99"] = np.quantile(image[mask],[.01,.5,.99])
            subjects.append(row)
            bands = region_band(distance_to_exterior(mask,spacing)[mask])
            hat, label = new[mask],y[mask]
            for b,name in enumerate(["0-2mm","2-5mm",">5mm"]):
                within = bands==b
                for i,t in enumerate(TISSUES,1):
                    edges.append(dict(subject=sid,band=name,tissue=t,mask_voxels=int(within.sum()),
                                      true_Other=int((within&(label==0)).sum()),
                                      Other_FP=int((within&(label==0)&(hat==i)).sum())))
            csf_depth = distance_to_exterior(y==1,spacing)
            for region,selection in [("boundary", (y==1)&(csf_depth<=2)),("interior",(y==1)&(csf_depth>2))]:
                csf.append(dict(subject=sid,region=region,truth=int(selection.sum()),
                                V2_FN=int((selection&(old!=1)).sum()),V3_FN=int((selection&(new!=1)).sum()),
                                outside_mask=int((selection&~mask).sum()),
                                V3_to_GM=int((selection&(new==2)).sum()),V3_to_WM=int((selection&(new==3)).sum())))
            x = normalize(image,mask,"zscore")
            window = physical_window(meta["config"]["radius_mm"],spacing)
            mu = uniform_filter(x,window,mode="reflect")
            second = uniform_filter(x*x,window,mode="reflect")
            for name,values in [("gray_zscore",x[mask]),("local_mean",mu[mask]),
                                ("local_std",np.sqrt(np.maximum(second[mask]-mu[mask]**2,0)))]:
                gate.append(dict(subject=sid,feature=name,**overlap(values,label)))
    for name, rows in [("per_subject",subjects),("mask_oracle",oracle),("mask_edge",edges),("csf_boundary",csf),("gate_overlap",gate),("prediction_sources",on_disk)]:
        pd.DataFrame(rows).to_csv(OUT/f"{name}.csv",index=False)
    v2mean,v3mean = prev.macro_f1.mean(),clean.macro_f1.mean()
    assert abs(v3mean-.6128432056)<1e-9 and abs(v2mean-.5783679582)<1e-9
    table=[]
    for name in ["F0","csf_0.025","csf_0.05","csf_0.1","csf_0.15","selected"]:
        segment=frame[(frame.method==name)&(frame.noise==0)]
        for r in segment.itertuples():
            cm=np.asarray(json.loads(r.confusion_matrix_4))
            table.append(dict(subject=r.subject,method=name,CSF_precision=r.CSF_precision,CSF_recall=r.CSF_recall,
                              CSF_f1=r.CSF_f1,macro_f1=r.macro_f1,CSF_FP=cm[:,1].sum()-cm[1,1],
                              CSF_FN=cm[1,:].sum()-cm[1,1],CSF_to_GM=cm[1,2],CSF_to_WM=cm[1,3],
                              GM_to_CSF=cm[2,1],WM_to_CSF=cm[3,1],Other_to_CSF=cm[0,1],CSF_tp=cm[1,1]))
    pd.DataFrame(table).to_csv(OUT/"csf_error_breakdown.csv",index=False)
    return dict(formal_csv_rows=len(frame),all_csv_metrics_recomputed=True,baseline_prediction_pairs=len(subjects),
                frozen_V2_macro=v2mean, frozen_V3_macro=v3mean, training_budgets_and_splits_verified=True)


def reindex_knn(model, weight):
    """Coordinates in the saved fitted matrix already incorporate lambda=2."""
    matrix = model._fit_X.copy()
    matrix[:,1:4] *= weight/2.
    return KNeighborsClassifier(model.n_neighbors,algorithm="kd_tree",n_jobs=1).fit(
        matrix,model.classes_[model._y])


def predict(scaled, model, new_weight, batch):
    z = scaled.copy()
    z[:,1:4] *= new_weight/2.
    result = []
    for off in range(0,len(z),batch):
        distances,indices = model.kneighbors(z[off:off+batch])
        result.append(decide(model.classes_[model._y[indices]],distances,[None])[None])
    return np.concatenate(result)


def spatial_fold(source, f, cfg):
    configure_data(source)
    i=f["fold"]
    savedfile = OUT/"spatial_parts"/f"fold_{i}.json"
    if savedfile.exists():
        return read(savedfile)
    with threadpool_limits(limits=1):
        path=V3/"models"/f"f{i}_selected.joblib"
        scaler,model,stored=joblib.load(path)
        spec=Spec(**dict(stored["spec"],local=tuple(stored["spec"]["local"])))
        assert spec.spatial==2. and stored["k"]==cfg["k"]
        assert set(stored["train"])==set(f["train"])
        bank=Bank(cfg)
        models={w: reindex_knn(model,w) for w in WEIGHTS if w!=2.}
        # Fold 3 originally has Std only. Fit the single missing appearance channel
        # on the same train subjects and verify the reconstructed class counts.
        extra=spec.local!=("mean","std")
        if extra:
            compare_spec=replace(spec,local=("mean","std"))
            compare_scaler,compare_model,compare_meta=fit(
                bank,f["train"],compare_spec,cfg["budget"]["full"],cfg["seed"]+i,cfg["k"])
            assert compare_meta["sample_counts"]==stored["sample_counts"]
            np.testing.assert_array_equal(compare_model._y,model._y)
            # The original gray, coordinate and Std channels are unchanged.
            np.testing.assert_allclose(compare_model._fit_X[:,[0,1,2,3,5]],model._fit_X,rtol=1e-6,atol=1e-6)
            appearance_model=reindex_knn(compare_model,0.)
        metrics,pairs,regions=[],[],[]
        started=time.perf_counter()
        for sid in f["test"]:
            _,y,spacing,mask = bank.subject(sid)
            _,frozen,_,_=artifact(source,i,sid)
            original=frozen[mask]
            raw=bank.features(sid,spec,0.)[0]
            scaled=scale_features(scaler,raw,2.)
            p={w:predict(scaled,mdl,w,cfg["batch"]) for w,mdl in models.items()}
            p[2.]=original
            actual=y[mask]
            outside=np.bincount(y[~mask],minlength=4)
            for w,hat in sorted(p.items()):
                m=confusion(actual,hat)
                m[:,0]+=outside
                metrics.append(dict(subject=sid,fold=i,spatial_lambda=w,
                                    difference_in_mask=float(np.mean(hat!=original)),
                                    difference_full_volume=float((hat!=original).sum()/y.size),**scores(from_confusion(m))))
            for a,b in itertools.combinations(WEIGHTS,2):
                changed=p[a]!=p[b]
                c=np.bincount(actual[changed],minlength=4)
                pairs.append(dict(subject=sid,fold=i,a=a,b=b,changed_count=int(changed.sum()),
                                  agreement_mask=float(1-changed.mean()),agreement_volume=float(1-changed.sum()/y.size),
                                  changed_Other=int(c[0]),changed_CSF=int(c[1]),changed_GM=int(c[2]),changed_WM=int(c[3])))
            if extra:
                scaled2=scale_features(compare_scaler,bank.features(sid,compare_spec,0.)[0],2.)
                app=predict(scaled2,appearance_model,0.,cfg["batch"])
                spa=predict(scaled2,compare_model,2.,cfg["batch"])
            else:
                app,spa=p[0.],p[2.]
            band=region_band(distance_to_exterior(mask,spacing)[mask])
            agreed=app==spa
            for j,n in enumerate(["0-2mm","2-5mm",">5mm"]):
                for c,t in enumerate(["Other",*TISSUES]):
                    region=(band==j)&(actual==c)
                    discord=region&~agreed
                    app_ok=app[discord]==c
                    spa_ok=spa[discord]==c
                    regions.append(dict(subject=sid,fold=i,band=n,truth=t,extra_mean_fit=extra,
                                        n=int(region.sum()),agree=int((region&agreed).sum()),
                                        conflict=int(discord.sum()),appearance_correct=int(app_ok.sum()),
                                        spatial_correct=int(spa_ok.sum()),both_wrong=int((~app_ok&~spa_ok).sum())))
            print(f"Spatial diagnostic fold {i}: {sid} complete",flush=True)
        result=dict(metrics=metrics,pairs=pairs,regions=regions,source_model_sha256=sha(path),
                    added_channel_fit=extra,seconds=time.perf_counter()-started)
        write(savedfile,result)
        return result


def run(source, jobs, stage):
    OUT.mkdir(parents=True,exist_ok=True)
    configure_data(source)
    met=read(V3/"manifest.json")
    acceptance=read(V3/"acceptance.json")
    assert acceptance["mode"]=="full" and acceptance["records"]==580
    inputs=[V3/"per_subject.csv",V3/"manifest.json",V3/"acceptance.json",V3/"training_samples.csv",
            *sorted((V3/"selection").glob("*.json"))]
    fingerprints={p.relative_to(ROOT).as_posix():sha(p) for p in inputs}
    if stage in {"all","offline"}:
        evidence=offline(source,met)
        write(OUT/"offline_verification.json",evidence)
        print("Offline verification complete",flush=True)
    if stage in {"all","spatial"}:
        for var in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"]:
            os.environ[var]="1"
        with ProcessPoolExecutor(max_workers=min(jobs,5)) as pool:
            workers=[pool.submit(spatial_fold,source,f,met["config"]) for f in met["folds"]]
            spatial=[w.result() for w in workers]
        for key,name,expected in [("metrics","spatial_sensitivity",100),("pairs","spatial_agreement",200),("regions","appearance_conflicts",240)]:
            frame=pd.DataFrame([r for fold in spatial for r in fold[key]])
            assert len(frame)==expected
            frame.to_csv(OUT/f"{name}.csv",index=False)
        assert sum(part["added_channel_fit"] for part in spatial)==1
        evidence=read(OUT/"offline_verification.json")
        assert fingerprints=={p.relative_to(ROOT).as_posix():sha(p) for p in inputs}
        write(OUT/"manifest.json",dict(source_v3="667641b258c8",source_v2="36f4c55febf9",
             source_files_sha256=fingerprints,baseline_verification=evidence,
             fixed_lambda_weights=WEIGHTS,extra_outer_inference=True,core_candidate_search=False,
             light_refits="20 spatial KD indices plus one matched Mean+Std scaler/KNN and its appearance index",
             spatial_folds=[{k:v for k,v in f.items() if k not in {"metrics","pairs","regions"}} for f in spatial],
             outer_labels_used_for="post-hoc diagnostics and metrics only",
             script_sha256=sha(Path(__file__))))
        print("Spatial diagnostic and artifact verification complete",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-project",required=True,type=lambda p:Path(p).resolve())
    parser.add_argument("--jobs",type=int,default=5)
    parser.add_argument("--stage",choices=["all","offline","spatial"],default="all")
    args=parser.parse_args()
    run(args.data_project,args.jobs,args.stage)

