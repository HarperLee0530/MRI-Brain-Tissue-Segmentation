"""Write paired results, inner/outer recall comparisons and six aggregate figures."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from v3.run import read
from v4.run import ROOT
from v4_1.selection import RECALLS

GROUPS=["R0","R1","R2"]
TISSUES=("CSF","GM","WM")
COLORS=["#4FC3F7","#F5B7B1","#F7DC6F"]
REJECTION=["rejected_Other",*[f"rejected_{t}" for t in TISSUES]]
METRICS=["macro_f1",*[f"{t}_{m}" for t in TISSUES for m in ("precision","recall","f1")],
         "tissue_recall","background_false_positive_rate","gate_other_recall","gate_tissue_recall"]
PAIR=[m for m in METRICS if not m.startswith("gate_")]


def paired(data):
    rng=np.random.default_rng(4043)
    rows, subjects=[],[]
    for level,slice_ in data.groupby("noise"):
        for a,b in [("R2","R0"),("R2","R1"),("R1","R0")]:
            left=slice_[slice_.group==a].set_index("subject").sort_index()
            right=slice_[slice_.group==b].set_index("subject").sort_index()
            assert left.index.equals(right.index)
            differences=left[PAIR]-right[PAIR]
            for metric,x in differences.items():
                v=x.to_numpy()
                simulated=v[rng.integers(0,len(v),size=(10000,len(v)))].mean(axis=1)
                low,high=np.quantile(simulated,[.025,.975])
                rows.append(dict(group=a,reference=b,noise=level,metric=metric,n=len(v),mean=v.mean(),
                                 sd=v.std(ddof=1),low=low,high=high,
                                 improved=int((v>1e-12).sum()),declined=int((v< -1e-12).sum()),
                                 unchanged=int((np.abs(v)<=1e-12).sum())))
                subjects.extend(dict(group=a,reference=b,noise=level,metric=metric,subject=sid,delta=float(delta))
                                for sid,delta in x.items())
    return pd.DataFrame(rows),pd.DataFrame(subjects)


def guardrails(clean,choices,archive):
    rows=[]
    labels={"old":"R1","new":"R2"}
    for f,decision in choices.items():
        archived=read(archive/"selection"/f"f{f}.json")
        subset=clean[clean.fold==int(f)]
        base=subset[subset.group=="R0"].set_index("subject")
        for ver in ("old","new"):
            ref=decision[ver]
            alternative=subset[subset.group==labels[ver]].set_index("subject")
            assert set(base.index)==set(alternative.index)
            for metric in RECALLS:
                for sid,val in ref["by_subject"].items():
                    rows.append(dict(group=labels[ver],stage="inner",fold=int(f),subject=sid,metric=metric,
                                     recall_loss=val[metric],baseline_recall=archived["disabled"]["subjects"][sid][metric],
                                     threshold=ref["spec"]["threshold"] if ref["spec"] else None))
                for sid,x in base.iterrows():
                    rows.append(dict(group=labels[ver],stage="outer",fold=int(f),subject=sid,metric=metric,
                                     recall_loss=x[metric]-alternative.loc[sid,metric],baseline_recall=x[metric],
                                     threshold=ref["spec"]["threshold"] if ref["spec"] else None))
    return pd.DataFrame(rows)


def save(out,name):
    plt.tight_layout()
    plt.savefig(out/"figures"/f"{name}.png",dpi=180)
    plt.close()


def figures(out,data,clean,loss):
    (out/"figures").mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False})
    mean=clean.groupby("group").mean(numeric_only=True).loc[GROUPS]
    for name,fields,colors,title in [
        ("macro_f1",["macro_f1"],["#287589"],"Corrected Macro-F1"),
        ("recall",list(RECALLS[:3]),COLORS,"Recall"),
        ("other_fp",["background_false_positive_rate"],["#287589"],"Other false-positive rate")
    ]:
        mean[fields].plot.bar(rot=0,figsize=(6.8,3.7),color=colors,legend=len(fields)>1)
        plt.ylabel(title)
        save(out,name)
    breakdown=clean.groupby("group")[REJECTION].sum().loc[GROUPS]
    breakdown.columns=["Correct Other","True CSF","True GM","True WM"]
    breakdown.plot.bar(stacked=True,rot=0,color=["#000000",*COLORS],figsize=(7.2,4.1))
    plt.ylabel("Rejected voxels (pooled)")
    save(out,"rejection")
    observed=loss[(loss.stage=="outer")&(loss.group=="R2")]
    order=observed.groupby("subject").recall_loss.max().sort_values().index
    plot=observed.pivot(index="subject",columns="metric",values="recall_loss").loc[order,list(RECALLS)]*100
    plot.plot.bar(rot=55,color=[*COLORS,"#608776"],figsize=(9.8,4.3))
    plt.axhline(5,color="#a34f31",linestyle="--",linewidth=1)
    plt.ylabel("Recall loss vs V3 (percentage points)")
    save(out,"subject_recall_loss")
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.6))
    for g in GROUPS:
        df=data[data.group==g].groupby("noise")
        for ax,m,t in zip(axes,["macro_f1","background_false_positive_rate","CSF_recall"],
                          ["Corrected Macro-F1","Other FP rate","CSF recall"]):
            vals=df[m].mean()
            ax.plot(vals.index*100,vals,marker="o",label=g)
            ax.set(title=t,xlabel="Gaussian noise (%)",xticks=[0,3,5])
    axes[0].legend()
    save(out,"noise")


def clean_table(mean):
    yield "| Group | Macro-F1 | CSF F1 | GM F1 | WM F1 | Other FP rate | CSF recall | GM recall | WM recall | Tissue detection recall |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for g,r in mean.iterrows():
        parts=[f"{r[c]:.4f}" for c in ["macro_f1","CSF_f1","GM_f1","WM_f1"]]
        parts += [f"{r[c]:.4%}" for c in ["background_false_positive_rate",*RECALLS]]
        yield f"| {g} | "+" | ".join(parts)+" |"


def report(out):
    ok=read(out/"acceptance.json")
    m=read(out/"manifest.json")
    assert ok["mode"]=="full" and ok["records"]==180 and ok["subjects"]==20 and ok["R0_R1_match"]
    picks=read(out/"conservative_selection.json")
    original=ROOT/"results/v4/full"/m["config"]["source_run"]
    data=pd.read_csv(out/"per_subject.csv")
    assert len(data)==180 and set(data.group)==set(GROUPS)
    clean=data[data.noise==0]
    mean=clean.groupby("group").mean(numeric_only=True).loc[GROUPS]
    s,subs=paired(data)
    s.to_csv(out/"paired.csv",index=False)
    subs.to_csv(out/"paired_subjects.csv",index=False)
    data.groupby(["group","noise"])[METRICS].agg(["mean","std","count"]).to_csv(out/"summary.csv")
    loss=guardrails(clean,picks,original)
    loss.to_csv(out/"recall_guardrail_analysis.csv",index=False)
    data[["subject","fold","group","noise","rejected_total",*REJECTION,
          "gate_other_recall","gate_tissue_recall"]].to_csv(out/"rejection_breakdown.csv",index=False)
    data[["subject","fold","group","noise",*METRICS]].to_csv(out/"noise_results.csv",index=False)
    figures(out,data,clean,loss)
    delta=s[(s.group=="R2")&(s.noise==0)&(s.metric=="macro_f1")].set_index("reference")
    rr=mean.loc["R2",list(RECALLS)]-mean.loc["R1",list(RECALLS)]
    rf=mean.loc["R0",list(RECALLS)]-mean.loc["R2",list(RECALLS)]
    within=bool((rf<=.02+1e-12).all())
    severe=loss[(loss.group=="R2")&(loss.stage=="outer")&(loss.recall_loss>.05+1e-12)]
    compared=loss.groupby(["group","stage","metric"]).recall_loss.agg(["mean","max"])
    inner_base=loss[(loss.group=="R2")&(loss.stage=="inner")].groupby("metric").baseline_recall.mean()
    headline=("Conservative selection improved all four recalls relative to V4, at a cost in precision and Macro-F1."
              if (rr>1e-12).all() and delta.loc["R1","mean"]<0 else
              "Conservative selection produced a mixed recall and Macro-F1 trade-off relative to V4.")
    final_rule=("The mean outer loss was within the original 2-point tolerance for all four recall measures."
                if within else "At least one mean outer recall loss exceeded the original 2-point tolerance.")
    lines=["# V4.1 recall-protection results","",
           f"Formal run **{out.name}** verified all {ok['records']} rows for the five frozen folds, "
           "for R0 (original V3), R1 (original V4 G3) and R2 (conservative threshold). "
           f"Existing predictions were reused wherever possible. The run made {ok['new_inference_records']} "
           "necessary threshold-only predictions and fitted zero models.","",
           *clean_table(mean),"",headline,final_rule,"",
           "| Fold | V4 threshold | V4.1 threshold | Old max rejected votes | New max rejected votes | Inner Macro-F1 gain vs Disabled |",
           "|---:|---:|---:|---:|---:|---:|"]
    for f,entry in picks.items():
        a,b=entry["old"],entry["new"]
        fmt=lambda choice: f"{choice['spec']['threshold']:.2f}" if choice["spec"] else "Disabled"
        lines.append(f"| {f} | {fmt(a)} | {fmt(b)} | {a['max_rejected_votes']} | {b['max_rejected_votes']} | {b['gain']:+.4f} |")
    lines+=["","The same model, scaler and neighbor count were used within each enabled fold. "
            "A rejected-boundary value of −1 means Disabled. All thresholds and rejection reasons, including "
            "equivalent thresholds, are listed in conservative_selection.json.","",
            "| Contrast | Mean Macro-F1 change | Paired SD | Descriptive 95% bootstrap | Improved / declined / unchanged subjects |",
            "|---|---:|---:|---|---|"]
    for ref,r in delta.iterrows():
        lines.append(f"| R2 − {ref} | {r['mean']:+.4f} | {r.sd:.4f} | [{r.low:+.4f}, {r.high:+.4f}] | "
                     f"{int(r.improved)} / {int(r.declined)} / {int(r.unchanged)} |")
    lines+=["","## Tissue protection and rejection composition","",
            "| Metric | Recall change R2−R1 | Recall loss R0−R2 | Within 2 points on outer mean |",
            "|---|---:|---:|---|"]
    for k in RECALLS:
        lines.append(f"| {k} | {rr[k]*100:+.3f} pp | {rf[k]*100:+.3f} pp | {'Yes' if rf[k]<=.02+1e-12 else 'No'} |")
    lines+=["",f"Outer subject-level losses above five points in R2: **{severe.subject.nunique()} subjects**. "
            + ("Cases: "+", ".join(f"{r.subject}/{r.metric} ({r.recall_loss*100:.2f} pp)"
                                    for r in severe.sort_values("recall_loss",ascending=False).itertuples())+"."
               if len(severe) else "No R2 subject crossed this level in the measured outer conditions at zero noise."),
            "",
            "| Group | Correctly rejected Other | Rejected CSF | Rejected GM | Rejected WM | In-mask Other recall | In-mask Tissue recall |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for g,block in clean.groupby("group"):
        counts=[int(block[k].sum()) for k in REJECTION]
        lines.append(f"| {g} | "+" | ".join(f"{v:,}" for v in counts)+
            f" | {block.gate_other_recall.mean():.2%} | {block.gate_tissue_recall.mean():.2%} |")
    lost=clean.groupby("group")[REJECTION].sum()
    less=lost.loc["R1"]-lost.loc["R2"]
    lines+=["",f"Relative to R1, R2 avoided rejecting **{int(less[1:].sum()):,}** true tissue voxels "
            f"while correctly rejecting **{int(less.iloc[0]):,} fewer** Other voxels. Other FP increased "
            f"{(mean.loc['R2','background_false_positive_rate']-mean.loc['R1','background_false_positive_rate'])*100:+.3f} "
            "percentage points. Tissue recall counts any predicted tissue on true tissue; class recall requires the exact label.",
            "",
            "## Why the original mean constraint did not transfer","",
            "| Recall | R1 inner mean / worst | R1 outer mean / worst | R2 inner mean / worst | R2 outer mean / worst |",
            "|---|---|---|---|---|"]
    for k in RECALLS:
        line=[]
        for g,stage in [("R1","inner"),("R1","outer"),("R2","inner"),("R2","outer")]:
            r=compared.loc[g,stage,k]
            line.append(f"{r['mean']*100:.2f} / {r['max']*100:.2f} pp")
        lines.append(f"| {k} | "+" | ".join(line)+" |")
    lines+=["","The original V4 rule constrained the four-person validation mean in each fold, so a large "
            "individual loss could be masked by smaller losses for the remaining subjects. The V4 tissue proxy "
            "was selected and fitted inside its gate-training population. The final frozen V3 tissue model and "
            "the final gate used a different fitting population. Their disagreement and the new held-out "
            "subjects could change which correct predictions are rejected.",
            "",
            "The observed disabled-proxy / frozen-V3 recall means were "
            +"; ".join(f"{k}: {inner_base[k]:.4f} / {mean.loc['R0',k]:.4f}" for k in RECALLS)
            +". Different subjects and model fits both change these averages. This comparison does not isolate a causal effect.",
            "",
            "## Noise robustness","",
            "| Noise | Condition | Macro-F1 | CSF F1 | CSF recall | Tissue recall | Other FP rate |",
            "|---:|---|---:|---:|---:|---:|---:|"]
    for (level,g),block in data.groupby(["noise","group"]):
        r=block.mean(numeric_only=True)
        lines.append(f"| {level:.0%} | {g} | {r.macro_f1:.4f} | {r.CSF_f1:.4f} | {r.CSF_recall:.4%} | "
                     f"{r.tissue_recall:.4%} | {r.background_false_positive_rate:.4%} |")
    lines+=["","## Conclusion and limits","",
            headline+" "+final_rule,
            "The gate uses one discrete vote threshold. With k=5, thresholds 0.25 and 0.35 are the "
            "same outcome and 0.15 already rejects only zero votes. There is no intermediate active rule "
            "between that boundary and disabling the gate. V4.1 uses this coarse trade-off without expanding the search.",
            "The same 20 subjects motivated several iterations. Bootstrap intervals are descriptive and do not "
            "establish performance on new subjects or clinical scanners. The synthetic noise protocol used the original clean mask and range.",
            ""]
    rel="../"+out.relative_to(ROOT).as_posix()
    lines+=[" · ".join(f"[{f}]({rel}/{f})" for f in ["manifest.json","acceptance.json","original_selection_replay.json",
             "conservative_selection.json","per_subject.csv","recall_guardrail_analysis.csv","paired.csv",
             "rejection_breakdown.csv","noise_results.csv"]),"",f"![Noise results]({rel}/figures/noise.png)",""]
    (ROOT/"reports/V4_1_RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    print(mean[["macro_f1","CSF_f1","GM_f1","WM_f1","background_false_positive_rate",*RECALLS]].to_string())
    print("Published report from",out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=lambda x:Path(x).resolve())
    report(p.parse_args().run)

