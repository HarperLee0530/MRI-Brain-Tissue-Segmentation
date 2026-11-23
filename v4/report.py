"""Publish measured V4 metrics, paired subject contrasts and diagnostic figures."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from src.data import load_data
from v3.run import configure_data, read
from v4.run import ROOT, archive_prediction, load_prediction

GROUPS = ["G0","G1","G2","G3"]
TISSUES = ["CSF","GM","WM"]
COLORS = ["#000000","#4FC3F7","#F5B7B1","#F7DC6F"]
METRICS = ["macro_f1", *[f"{t}_{m}" for t in TISSUES for m in ["precision","recall","f1"]],
           "background_false_positive_rate","tissue_recall","tissue_missed_detection_rate",
           "gate_tissue_recall","gate_other_recall","gate_seconds","train_seconds"]
REJECT = ["rejected_Other", *[f"rejected_{t}" for t in TISSUES]]
DELTA = ["macro_f1", *[f"{t}_f1" for t in TISSUES], "CSF_recall",
         "tissue_recall","background_false_positive_rate"]


def save(out,name):
    plt.tight_layout()
    plt.savefig(out/"figures"/f"{name}.png",dpi=180)
    plt.close()


def paired(data):
    rows=[]
    measures=[]
    rng=np.random.default_rng(4043)
    for level,sweep in data.groupby("noise"):
        baseline=sweep[sweep.group=="G0"].set_index("subject").sort_index()
        for method in [g for g in GROUPS[1:] if g in set(sweep.group)]:
            current=sweep[sweep.group==method].set_index("subject").sort_index()
            assert set(baseline.index)==set(current.index)
            for m in DELTA:
                d=(current[m]-baseline[m]).to_numpy()
                observed=d[rng.integers(0,len(d),(10000,len(d)))].mean(axis=1)
                low,high=np.quantile(observed,[.025,.975])
                measures.append(dict(group=method,noise=level,metric=m,n=len(d),delta_mean=d.mean(),
                    sample_sd=d.std(ddof=1),ci95_low=low,ci95_high=high,
                    improved=int((d>1e-12).sum()),decreased=int((d< -1e-12).sum()),
                    unchanged=int((np.abs(d)<=1e-12).sum())))
            selected=current[DELTA]-baseline[DELTA]
            for sid,row in selected.iterrows():
                rows.append(dict(group=method,noise=level,subject=sid,**row.to_dict()))
    return pd.DataFrame(rows),pd.DataFrame(measures)


def plots(out, source, manifest, clean, data, deltas):
    (out/"figures").mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False})
    averages=clean.groupby("group").mean(numeric_only=True).loc[GROUPS]
    for name,cols,colors,title in [
        ("macro_f1",["macro_f1"],["#28768d"],"Corrected three-tissue Macro-F1"),
        ("other_fp",["background_false_positive_rate"],["#34617a"],"Other to tissue false-positive rate"),
        ("recall",[f"{t}_recall" for t in TISSUES]+["tissue_recall"],COLORS[1:]+["#648078"],"Recall at the same scored volume"),
        ("tissue_f1",[f"{t}_f1" for t in TISSUES],COLORS[1:],"Per-tissue F1")
    ]:
        averages[cols].plot.bar(figsize=(7.4,4.2),rot=0,color=colors,legend=len(cols)>1)
        plt.ylabel(title)
        save(out,name)
    reject=clean.groupby("group")[REJECT].sum().loc[GROUPS]
    reject.columns=["Correctly rejected Other","Rejected true CSF","Rejected true GM","Rejected true WM"]
    reject.plot.bar(stacked=True,rot=0,color=COLORS,figsize=(7.8,4.6))
    plt.ylabel("Rejected voxels pooled over subjects")
    save(out,"rejection")
    fig,axes=plt.subplots(1,3,figsize=(11,3.6))
    for g,label in [("G0","Frozen V3"),("G3","V4 selected")]:
        block=data[data.group==g].groupby("noise")
        for ax,key,title in zip(axes,["macro_f1","background_false_positive_rate","CSF_recall"],
                                ["Corrected Macro-F1","Other FP rate","CSF recall"]):
            line=block[key].mean()
            ax.plot(line.index*100,line,marker="o",label=label)
            ax.set(title=title,xlabel="Synthetic Gaussian noise (%)",xticks=[0,3,5])
    axes[0].legend()
    save(out,"noise")
    change=deltas[(deltas.group=="G3") & (deltas.noise==0)].sort_values("macro_f1")
    plt.figure(figsize=(9,4))
    plt.bar(change.subject,change.macro_f1,
            color=np.where(change.macro_f1>=0,"#28768d","#B16845"))
    plt.axhline(0,color=".5",linewidth=.8)
    plt.xticks(rotation=55)
    plt.ylabel("Subject Macro-F1 change (G3 minus G0)")
    save(out,"paired_subjects")
    configure_data(source)
    sid=sorted(clean.subject.unique())[0]
    fold=int(clean[clean.subject==sid].fold.iloc[0])
    _,truth,_=load_data.load_subject(sid)
    archive=ROOT/"results/v3/full"/manifest["config"]["v3_run"]
    old=load_prediction(archive_prediction(archive,fold,sid,0))
    new=load_prediction(out/"predictions"/f"f{fold}_G3_{sid}_0.00.npz")
    i=truth.shape[1]//2
    fig,axes=plt.subplots(1,3,figsize=(8.5,3.7))
    for ax,array,title in zip(axes,[truth,old,new],["Ground Truth","Frozen V3","V4 selected"]):
        ax.imshow(array[:,i,:].T,origin="lower",interpolation="nearest",
                  cmap=ListedColormap(COLORS), norm=BoundaryNorm(np.arange(-.5,4.5),4))
        ax.set_title(title); ax.axis("off")
    fig.legend([Patch(color=c) for c in COLORS],["Other",*TISSUES],loc="lower center",ncol=4)
    fig.subplots_adjust(bottom=.17)
    fig.savefig(out/"figures"/"local_gate_segmentation.png",dpi=180)
    plt.close(fig)
    return sid,i


def results(out,source):
    ok=read(out/"acceptance.json")
    assert ok["mode"]=="full" and ok["records"]==160 and ok["subjects"]==20
    assert ok["full_volume_rescore"] and ok["frozen_G0_exact"]
    manifest=read(out/"manifest.json")
    data=pd.read_csv(out/"per_subject.csv")
    assert len(data)==ok["records"]
    clean=data[data.noise==0]
    mean=clean.groupby("group").mean(numeric_only=True).loc[GROUPS]
    assert abs(mean.loc["G0","macro_f1"]-.6128432056)<1e-9
    d,summary=paired(data)
    data.groupby(["group","noise"])[METRICS].agg(["mean","std","count"]).to_csv(out/"summary.csv")
    d.to_csv(out/"paired_subjects.csv",index=False)
    summary.to_csv(out/"paired.csv",index=False)
    rejection_fields=["fold","subject","group","noise","rejected_total",*REJECT,
                      "gate_tissue_recall","gate_other_recall"]
    data[rejection_fields].to_csv(out/"gate_rejection_breakdown.csv",index=False)
    data[data.group.isin(["G0","G3"])][["fold","subject","group","noise",*METRICS]].to_csv(out/"noise_results.csv",index=False)
    sid,sl=plots(out,source,manifest,clean,data,d)
    info=[read(path) for path in sorted((out/"selection").glob("*.json"))]
    eligible=sum(p["G3"] is not None for p in info)
    change=summary[(summary.group=="G3")&(summary.noise==0)&(summary.metric=="macro_f1")].iloc[0]
    csf_drop=mean.loc["G3","CSF_recall"]-mean.loc["G0","CSF_recall"]
    other_drop=mean.loc["G3","background_false_positive_rate"]-mean.loc["G0","background_false_positive_rate"]
    label="increased" if change.delta_mean>1e-12 else "decreased" if change.delta_mean< -1e-12 else "was identical"
    decision=("The average improved on this cohort, but the result needs independent replication."
              if change.ci95_low>0 else
              "The paired interval includes zero or favors the reference. The data do not establish a robust gain.")
    lines=[
        "# V4 binary tissue gate results","",
        f"Formal run **{out.name}** evaluated {ok['subjects']} subjects in the five archived V3 folds. "
        "Every G0 prediction reuses the archive and reproduces its complete 4×4 confusion matrix. "
        "G1/G2 are separately tuned active ablations, and G3 can keep the gate disabled.",
        "",
        "| Zero noise | Macro-F1 (mean ± SD) | CSF F1 | GM F1 | WM F1 | Other FP | CSF recall | Overall tissue detection recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g,r in mean.iterrows():
        sd=clean[clean.group==g].macro_f1.std()
        lines.append(f"| {g} | {r.macro_f1:.4f} ± {sd:.4f} | {r.CSF_f1:.4f} | {r.GM_f1:.4f} | "
                     f"{r.WM_f1:.4f} | {r.background_false_positive_rate:.4%} | "
                     f"{r.CSF_recall:.4f} | {r.tissue_recall:.4f} |")
    lines+=["",f"V4 G3 **{label}** relative to G0 by **{change.delta_mean:+.4f}** Macro-F1 "
             f"(paired SD {change.sample_sd:.4f}, descriptive subject bootstrap 95% interval "
             f"[{change.ci95_low:+.4f}, {change.ci95_high:+.4f}]). CSF recall changed by "
             f"{csf_drop*100:+.3f} percentage points and Other FP by {other_drop*100:+.3f} points. "+decision,
             "",
             "## Prespecified selection","",
             f"G3 enabled a gate in **{eligible}/{len(info)} folds**. A gate needed strictly better inner Macro-F1 and "
             "no mean recall drop above 0.02 per tissue or for overall tissue detection. Inner tissue "
             "configurations were selected and fitted without the gate-validation subjects.",
             "",
             "| Fold | Proxy Macro-F1 without gate | G1 / G2 (sampling, k, threshold) | Eligible trials | G3 decision | Inner G3 gain |",
             "|---:|---:|---|---:|---|---:|"]
    detail=[]
    def fmt(s):
        return "Disabled" if not s else f"{s['group']} {s['sampling']}, k={s['k']}, t={s['threshold']:.2f}"
    for p in info:
        chosen=p["G3"]
        base=p["disabled"]["mean"]["macro_f1"]
        row=next((r for r in p["trials"] if r["spec"]==chosen),None)
        gain=row["mean"]["macro_f1"]-base if row else 0.
        lines.append(f"| {p['fold']} | {base:.4f} | {fmt(p['groups']['G1'])} / {fmt(p['groups']['G2'])} | "
                     f"{sum(not t['violations'] for t in p['trials'])}/{len(p['trials'])} | {fmt(chosen)} | {gain:+.4f} |")
        for r in p["trials"]:
            detail.append(dict(fold=p["fold"],**r["spec"],**r["mean"],**{f"{k}_drop":v for k,v in r["recall_drops"].items()},
                               rejection_reason="; ".join(r["violations"])))
    grid = pd.DataFrame(detail)
    grid.to_csv(out/"gate_selection.csv",index=False)
    matched = grid.pivot(index=["fold","sampling","k","threshold"],columns="group",
                         values=["macro_f1","CSF_recall","tissue_recall"])
    comparison = matched.xs("G2",axis=1,level=1)-matched.xs("G1",axis=1,level=1)
    comparison.to_csv(out/"matched_inner_space_delta.csv")
    lines+=["","The fixed sample budget and common acquisition rule apply to every matched training candidate. "
            "G1 and G2 can choose different hyperparameters through inner validation. Their outer comparison therefore "
            "reflects separately tuned pipelines. Spatial-only paired inner contrasts can be recovered from the matched "
            "sampling/k/threshold rows in matched_inner_space_delta.csv. Ineligible active settings remain descriptive ablations "
            "and cannot win G3.","",
            "## What the gate rejected","",
            "| Group | Total | Correct Other | True CSF | True GM | True WM | In-mask Tissue recall | In-mask Other recall |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g,window in clean.groupby("group"):
        vals=[int(window[c].sum()) for c in ["rejected_total",*REJECT]]
        lines.append(f"| {g} | "+" | ".join(f"{value:,}" for value in vals)+
                     f" | {window.gate_tissue_recall.mean():.2%} | {window.gate_other_recall.mean():.2%} |")
    detection_change = mean.loc["G3","tissue_recall"]-mean.loc["G0","tissue_recall"]
    precision_delta = mean.loc["G3","CSF_precision"]-mean.loc["G0","CSF_precision"]
    limit = manifest["config"]["recall_tolerance"]
    exceeded = [label for label,delta in (("CSF recall",csf_drop),("overall tissue detection recall",detection_change))
                if delta < -limit]
    lines += ["",
              f"On outer subjects, CSF precision changed by {precision_delta*100:+.3f} percentage points "
              f"and overall tissue detection recall by {detection_change*100:+.3f} points. "
              + ("The outer mean recall loss exceeded the inner 2-point tolerance for "
                 + " and ".join(exceeded) + ". " if exceeded else "")
              + "The tolerance governed inner selection only. An outer breach is evidence of a trade-off, "
                "and was retained without retuning. The F1 comparison and recall protection answer different questions."]
    lines+=["","The overall tissue recall in the main table counts a true tissue marked as any tissue. "
            "Per-tissue recall requires its exact tissue class. Gate recall denominators contain only in-mask voxels. "
            "Rejecting a true tissue can leave its correct-class FN in place or introduce a new FN, depending on the "
            "original tissue prediction. These measures should be read together.","",
            "## Noise robustness","",
            "| Noise | Group | Macro-F1 | CSF F1 | CSF recall | Overall tissue recall | Other FP |",
            "|---:|---|---:|---:|---:|---:|---:|"]
    for (n,g),block in data[data.group.isin(["G0","G3"])].groupby(["noise","group"]):
        s=block.mean(numeric_only=True)
        lines.append(f"| {n:.0%} | {g} | {s.macro_f1:.4f} | {s.CSF_f1:.4f} | "
                     f"{s.CSF_recall:.4f} | {s.tissue_recall:.4f} | {s.background_false_positive_rate:.4%} |")
    f=d[(d.group=="G3")&(d.noise==0)]
    named=lambda data: ", ".join(f"{r.subject} ({r.macro_f1:+.4f})" for r in data.sort_values("macro_f1").itertuples()) or "none"
    lines+=["","## Subject differences and limitations","",
             f"Improved ({int(change.improved)}): {named(f[f.macro_f1>1e-12])}.",
             f"Decreased ({int(change.decreased)}): {named(f[f.macro_f1< -1e-12])}. "
             f"Unchanged: {int(change.unchanged)}.",
             "",
             "The same IBSR cohort informed V2, V3, diagnosis and V4. Pairing quantifies variation among subjects "
             "in this run. Shared folds and repeated development limit independence and inference. Results are "
             "exploratory. Fixed clean mask/range and synthetic Gaussian noise do not represent all acquisition changes. "
             "The oracle diagnostic values use truth and are not gate performance.",
             "",
             f"The local comparison uses subject {sid}, native axis 1, slice {sl}. The figure and full volumes "
             "remain local under IBSR terms.",
             ""]
    rel="../"+out.relative_to(ROOT).as_posix()
    lines+=[" · ".join(f"[{f}]({rel}/{f})" for f in
        ["manifest.json","acceptance.json","per_subject.csv","summary.csv","paired.csv","gate_selection.csv",
         "matched_inner_space_delta.csv","gate_rejection_breakdown.csv","training_samples.csv","noise_results.csv"]),
        "",f"![Selected noise comparison]({rel}/figures/noise.png)",""]
    (ROOT/"reports/V4_RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    print(mean[["macro_f1",*[t+"_f1" for t in TISSUES],"background_false_positive_rate","CSF_recall"]].to_string())
    print(f"Selected {eligible}/{len(info)}; formal output {out}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=lambda v:Path(v).resolve())
    p.add_argument("--data-project",required=True,type=lambda v:Path(v).resolve())
    a=p.parse_args()
    results(a.run,a.data_project)
