"""Generate measured V3 comparisons and figures from accepted saved outputs."""
import argparse
import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from v3.run import ROOT, configure_data, load_data, read

TISSUES = ["CSF", "GM", "WM"]
COLORS = ["#000000", "#4FC3F7", "#F5B7B1", "#F7DC6F"]
METRICS = [f"{t}_f1" for t in TISSUES] + ["macro_f1", "background_false_positive_rate"]


def paired(reference, candidate):
    x = np.asarray(candidate-reference)
    rng = np.random.default_rng(4043)
    simulated = x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1)
    low, high = np.quantile(simulated, [.025, .975])
    return dict(n=len(x), mean=x.mean(), low=low, high=high)


def saved_plot(out, name):
    plt.tight_layout()
    plt.savefig(out/"figures"/f"{name}.png", dpi=200)
    plt.close()


def bars(out, clean, names, title, filename, fields=("macro_f1",)):
    avg = clean.groupby("method")[list(fields)].mean().loc[names]
    avg.plot.bar(figsize=(9,4), rot=20, color=COLORS[1:1+len(fields)], legend=len(fields)>1)
    plt.ylabel("Subject mean")
    plt.title(title)
    plt.ylim(0, 1)
    saved_plot(out, filename)


def figures(out, records, source, manifest):
    (out/"figures").mkdir(exist_ok=True)
    clean = records[records.noise==0]
    sampling = ["F0", *[f"csf_{x:g}" for x in manifest["config"]["sampling"]]]
    spatial = ["lambda_0","lambda_0.25","lambda_0.5","F0","lambda_2"]
    fusion = ["F0","F1","F2","F3","F4","F5"]
    bars(out, clean, sampling, "CSF target sampling at a matched budget", "sampling")
    bars(out, clean, spatial, "Spatial axis scaling (F0: lambda = 1)", "spatial")
    bars(out, clean, fusion, "Composable feature sets", "fusion")
    bars(out, clean, ["F0","selected","selected_reject"], "Tissue F1",
         "tissue_f1", tuple(f"{t}_f1" for t in TISSUES))
    reject = [f"reject_{x:g}" for x in manifest["config"]["rejection"]]
    bars(out, clean, ["F0","selected",*reject,"selected_reject"], "Other-to-tissue false-positive rate",
         "other_fp", ("background_false_positive_rate",))
    labels = {"F0": "Frozen V2 KNN", "selected": "V3 core KNN", "dummy": "Training majority"}
    curve = records[records.method.isin(labels)]
    fig, ax = plt.subplots(figsize=(7,4))
    for name in labels:
        group = curve[curve.method==name]
        stats = group.groupby("noise").macro_f1.agg(["mean","std"])
        ax.errorbar(stats.index*100,stats["mean"],yerr=stats["std"],marker="o",capsize=3,label=labels[name])
    ax.set(xlabel="Synthetic Gaussian noise (%)", ylabel="Corrected Macro-F1 (mean +/- SD)",
           xticks=[0,3,5], ylim=(0,1))
    ax.legend()
    saved_plot(out,"noise")
    # Prefer the prospectively fixed first subject, not the best improvement.
    configure_data(source)
    sid = sorted(clean.subject.unique())[0]
    f = int(clean[clean.subject==sid].fold.iloc[0])
    _, y, _ = load_data.load_subject(sid)
    v2 = source/"results/v2/experiments/full"/manifest["config"]["v2_run"]
    v2_pred = np.load(v2/"predictions"/f"selected_f{f}_KNN_nested_selected_{sid}_0.00.npy", mmap_mode="r")
    with np.load(out/"predictions"/f"f{f}_selected_{sid}_0.00.npz") as pack:
        v3_pred = pack["prediction"]
    k = y.shape[1]//2
    fig, axes = plt.subplots(1,3,figsize=(9,3.7),facecolor="white")
    for ax, array, title in zip(axes,[y,v2_pred,v3_pred],["Ground Truth","V2 selected","V3 selected"]):
        ax.imshow(array[:,k,:].T, cmap=ListedColormap(COLORS),
                  norm=BoundaryNorm(np.arange(-.5,4.5),4), origin="lower", interpolation="nearest")
        ax.axis("off")
        ax.set_title(title)
    fig.legend([Patch(color=c) for c in COLORS],["Other",*TISSUES],loc="lower center",ncol=4)
    fig.subplots_adjust(bottom=.17)
    fig.savefig(out/"figures"/"local_segmentation_not_for_publication.png",dpi=200)
    plt.close(fig)
    return sid, k


def analyze(out, source):
    manifest = read(out/"manifest.json")
    accepted = read(out/"acceptance.json")
    assert accepted["mode"] == "full" and accepted["frozen_V2"] == "exact confusion match"
    frame = pd.read_csv(out/"per_subject.csv")
    assert len(frame)==accepted["records"]
    clean = frame[frame.noise==0]
    report_metrics = METRICS + [f"{t}_{m}" for t in TISSUES for m in ["precision","recall"]]
    fields = ["missed_tissue_rate", "predict_seconds","train_seconds", "active_feature_bytes",
              "model_training_matrix_bytes","spatial_distance_share"]
    def missed_rate(value):
        matrix = np.asarray(ast.literal_eval(value))
        return matrix[1:,0].sum() / matrix[1:,:].sum()

    frame["missed_tissue_rate"] = frame.confusion_matrix_4.map(missed_rate)
    frame.groupby(["method","noise"])[report_metrics+fields].agg(["mean","std","count"]).to_csv(out/"summary.csv")
    frame.groupby(["method","noise","fold"])[report_metrics+fields].mean().to_csv(out/"per_fold.csv")
    f0 = clean[clean.method=="F0"].set_index("subject").sort_index()
    changes=[]
    for method, part in clean.groupby("method"):
        if method=="F0":
            continue
        part = part.set_index("subject").sort_index()
        for metric in METRICS:
            changes.append(dict(method=method,metric=metric,**paired(f0[metric],part[metric])))
    intervals = pd.DataFrame(changes)
    intervals.to_csv(out/"paired.csv",index=False)
    selected = clean[clean.method=="selected"].set_index("subject").sort_index()
    rejected = clean[clean.method=="selected_reject"].set_index("subject").sort_index()
    for field in METRICS:
        selected[field+" delta"] = selected[field]-f0[field]
    selected[[f+" delta" for f in METRICS]].to_csv(out/"selected_subject_deltas.csv")
    sample_rows=[]
    for path in sorted((out/"models").glob("*.json")):
        meta = read(path)
        fold, name = path.stem.split("_",1)
        for sid, n in meta["sample_counts"].items():
            sample_rows.append(dict(fold=int(fold[1:]), method=name, subject=sid, CSF=n[1],GM=n[2],WM=n[3],total=sum(n)))
    training = pd.DataFrame(sample_rows)
    reference = training[training.method=="F0"].set_index(["fold","subject"])["total"]
    observed = training.set_index(["fold","subject"])
    assert np.array_equal(observed["total"].to_numpy(), reference.reindex(observed.index).to_numpy())
    for audit in manifest["v2_sampling_audit"]:
        expected = audit["counts"][1:]
        counts = training[(training.method=="F0") & (training.fold==audit["fold"])][TISSUES].sum().tolist()
        assert counts==expected, (audit["fold"], counts, expected)
    training.to_csv(out/"training_samples.csv",index=False)
    sid, k = figures(out, frame, source, manifest)
    def metric_row(name, df):
        return f"| {name} | " + " | ".join(f"{df[f].mean():.4f}" for f in METRICS[:-1]) + \
            f" | {df[METRICS[-1]].mean():.4%} |"
    arch = pd.read_csv(ROOT/"results/v2/experiments/full"/manifest["config"]["v2_run"]/"tables/per_subject.csv")
    archived_kmeans = arch[(arch.phase=="selected") & (arch.algorithm=="KMeans") & (arch.noise==0)]
    assert len(archived_kmeans)==accepted["subjects"]
    ci = intervals[(intervals.method=="selected") & (intervals.metric=="macro_f1")].iloc[0]
    fp = rejected.background_false_positive_rate.mean()-selected.background_false_positive_rate.mean()
    lines = [
        "# V3 formal results",
        "",
        f"Formal run **{manifest['run_id']}** contains {accepted['records']} records on "
        f"{accepted['subjects']} IBSR subjects using the five frozen V2 outer folds. F0 exactly reproduced "
        "all 60 V2 KNN confusion matrices at 0%, 3% and 5% noise. Archived V2 K-Means and A/B/C/D remain in the [V2 report](V2_RESULTS.md).",
        "",
        "| Clean condition | CSF F1 | GM F1 | WM F1 | Macro-F1 | Other FP rate |",
        "|---|---:|---:|---:|---:|---:|",
        metric_row("F0 / V2 selected KNN", f0),
        metric_row("V3 core nested selection", selected),
        metric_row("V3 optional nested rejection", rejected),
        metric_row("Training majority in the same mask", clean[clean.method=="dummy"]),
        metric_row("Archived V2 K-Means", archived_kmeans),
        "",
        f"The V3 core change was **{ci['mean']:+.4f}** Macro-F1 with a descriptive paired bootstrap "
        f"95% interval [{ci['low']:+.4f}, {ci['high']:+.4f}]. CSF F1 changed "
        f"by **{selected['CSF_f1 delta'].mean():+.4f}** and the Other FP rate changed "
        f"by **{selected['background_false_positive_rate delta'].mean()*100:+.3f} percentage points**. "
        f"The optional rule changed Other FP by {fp*100:+.3f} points relative to the core selection and "
        f"Macro-F1 by {rejected.macro_f1.mean()-selected.macro_f1.mean():+.4f}.",
        "",
        "## Controlled comparisons",
        "",
        "Sampling and spatial scaling change one factor relative to each fold's F0 recipe. "
        "Fusion is a prespecified feature suite at the original sampling and lambda=1. "
        "F2–F4 add local features to unnormalized F1. F5 changes normalization relative to F4. "
        "Rejection thresholds below use the same selected KNN. Outer means describe effects and were excluded from selection.",
        "",
        "| Condition | CSF F1 | GM F1 | WM F1 | Macro-F1 | Other FP rate |",
        "|---|---:|---:|---:|---:|---:|",
        *[metric_row(name, group) for name, group in clean.groupby("method")],
        "",
        "## Fold selections and training exposure",
        "",
        "| Fold | V2 actual counts CSF / GM / WM | CSF share | Sampling winner | Spatial winner | Fusion winner | Final (local; normalization) | CSF target | Spatial lambda | Rejection threshold |",
        "|---|---|---:|---|---|---|---|---:|---:|---:|",
    ]
    for audit in manifest["v2_sampling_audit"]:
        f = audit["fold"]
        plan = read(out/"selection"/f"fold_{f}.json")
        info = plan["selection"]
        spec = plan["specs"][info["selected"]]
        counts = " / ".join(map(str,audit["counts"][1:]))
        a,b,c = [info["winners"][i] for i in ("sampling","spatial","fusion")]
        local = "+".join(spec["local"]) or "none"
        lines.append(f"| {f} | {counts} | {audit['csf_share']:.2%} | {a} | {b} | {c} | "
                     f"{info['selected']} ({local}; {spec['normalization']}) | "
                     f"{spec['csf']} | {spec['spatial']} | {info['threshold']} |")
    lines += ["", "## Effects and trade-offs", "",
              "All candidates used their reference fold and subject's exact F0 supervised sample count.",
              "", "| Family | Highest descriptive outer mean | Delta Macro-F1 vs reference | Delta CSF F1 | CSF precision / recall |",
              "|---|---|---:|---:|---:|"]
    family_names = {
        "Sampling": ["F0",*[f"csf_{x:g}" for x in manifest["config"]["sampling"]]],
        "Axis scaling": ["F0",*[f"lambda_{x:g}" for x in manifest["config"]["spatial"] if x != 1]],
        "Feature fusion": ["F0","F1","F2","F3","F4","F5"],
        "Optional rejection": ["selected",*[f"reject_{x:g}" for x in manifest["config"]["rejection"]]],
    }
    for family, options in family_names.items():
        winner = max(options, key=lambda n: clean[clean.method==n].macro_f1.mean())
        group = clean[clean.method==winner]
        base = selected if family=="Optional rejection" else f0
        diff = group.macro_f1.mean()-base.macro_f1.mean()
        csf = group.CSF_f1.mean()-base.CSF_f1.mean()
        lines.append(f"| {family} | {winner} | {diff:+.4f} | {csf:+.4f} | "
                     f"{group.CSF_precision.mean():.4f} / {group.CSF_recall.mean():.4f} |")
    over = clean[clean.method=="csf_0.15"]
    strict = clean[clean.method=="reject_0.8"]
    lines += ["", "These comparisons summarize the prespecified sweeps. The outer means did not set any fold's configuration. "
              "Rejection rows are relative to the no-rejection V3 core in this table.", "",
              f"The 15% CSF target increased mean CSF recall from {f0.CSF_recall.mean():.4f} to "
              f"{over.CSF_recall.mean():.4f}, while precision fell from {f0.CSF_precision.mean():.4f} "
              f"to {over.CSF_precision.mean():.4f}. Each tested target lowered Macro-F1 relative to F0. "
              f"Threshold 0.8 reduced Other FP to {strict.background_false_positive_rate.mean():.4%}, "
              f"but CSF recall fell to {strict.CSF_recall.mean():.4f} and Macro-F1 to {strict.macro_f1.mean():.4f}.", ""]
    lines += ["## Distance and resource diagnostics", "",
              "| Condition | Spatial share of expected squared distance | Active feature buffer MiB | Prediction seconds / volume |",
              "|---|---:|---:|---:|"]
    for name in ["lambda_0","lambda_0.25","lambda_0.5","F0","lambda_2","F4","F5","selected"]:
        group = clean[clean.method==name]
        lines.append(f"| {name} | {group.spatial_distance_share.mean():.2%} | "
                     f"{group.active_feature_bytes.mean()/2**20:.2f} | {group.predict_seconds.mean():.2f} |")
    lines += ["", "## Controlled noise experiment", "",
              "| Method | 0% | 3% | 5% | 0% to 5% drop |", "|---|---:|---:|---:|---:|"]
    for name in ["F0","selected","selected_reject","dummy"]:
        avg = frame[frame.method==name].groupby("noise").macro_f1.mean()
        lines.append(f"| {name} | {avg[0]:.4f} | {avg[.03]:.4f} | {avg[.05]:.4f} | {avg[0]-avg[.05]:+.4f} |")
    rel = "../"+out.relative_to(ROOT).as_posix()
    lines += ["", f"![Noise comparison]({rel}/figures/noise.png)", "",
              "The optional rejection scores appear in the table. The chart focuses on the core model, V2 and the majority reference."]
    links = [f"[{name}]({rel}/{name})" for name in ["manifest.json","acceptance.json","per_subject.csv",
             "summary.csv","paired.csv","selected_subject_deltas.csv","training_samples.csv"]]
    lines += ["", "## Interpretation and reproducibility", "",
        "Paired intervals resample subjects with replacement. Shared training folds and exploratory "
        "reuse of the V2 cohort limit inference. A favorable point estimate does not establish a "
        "generalizable improvement. For independent comparison, V3 would need another cohort.",
        "",
        "Higher CSF sampling can change class priors and trade precision for recall. Spatial channels "
        "can improve locality but do not align anatomy. Added channels may dilute useful distances. "
        "These mechanisms motivate the design; they are not identified as causal by the observed F1 differences.",
        "",
        "The tables report realized counts, per-tissue precision and recall, missed tissue rate, "
        "mean timing and actual feature buffer bytes. Bank preparation can be shared across candidates. "
        "Timings depend on fold-level parallelism. Buffer bytes do not include process overhead.",
        "",
        f"The local GT–V2–V3 figure uses subject {sid}, native axis 1, slice {k}, and the same discrete palette. "
        "The figure and label arrays stay in the local experiment directory under the IBSR terms.",
        "", " · ".join(links), ""]
    (ROOT/"reports/V3_RESULTS.md").write_text("\n".join(lines),encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=lambda x: Path(x).resolve())
    p.add_argument("--data-project", required=True, type=lambda x: Path(x).resolve())
    a = p.parse_args()
    analyze(a.run, a.data_project)
