"""Generate diagnostic evidence, aggregate figures, and course-aligned conclusions."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

from diagnostics.bottleneck import (
    CONTRASTS, OUT, ROOT, TISSUES, V3, artifact, configure_data, load_data,
    normalize, overlap, physical_window, read,
)

LABELS = ["Other", *TISSUES]
COLORS = ["#000000", "#4FC3F7", "#F5B7B1", "#F7DC6F"]
REPORT_LINK = "../results/v3/diagnostics/bottleneck_analysis"


def csv(name):
    return pd.read_csv(OUT/f"{name}.csv")


def save(name):
    plt.tight_layout()
    plt.savefig(OUT/"figures"/f"{name}.png", dpi=180)
    plt.close()


def appearance_overlap(subjects, radius):
    records=[]
    for sid in subjects:
        image,y,spacing=load_data.load_subject(sid)
        mask=load_data.foreground_mask(image,spacing)
        x=normalize(image,mask,"zscore")
        size=physical_window(radius,spacing)
        mu=uniform_filter(x,size,mode="reflect")
        second=uniform_filter(x*x,size,mode="reflect")
        inside=mask & np.isin(y,[1,2])
        for name, values in [("gray_zscore",x[inside]),("local_mean",mu[inside]),
                             ("local_std",np.sqrt(np.maximum(second[inside]-mu[inside]**2,0)))]:
            m=overlap(values,y[inside]-1)
            records.append(dict(subject=sid,feature=name,overlap=m["overlap"],
                                separability=m["separability"]))
    df=pd.DataFrame(records)
    df.to_csv(OUT/"csf_gm_overlap.csv",index=False)
    return df


def sample_plot(source, subjects):
    # Outcome-selected examples for fault inspection only.
    fig,axes=plt.subplots(len(CONTRASTS),3,figsize=(8.7,2.15*len(CONTRASTS)))
    for row,sid in enumerate(CONTRASTS):
        info=subjects.loc[sid]
        _, y, _=load_data.load_subject(sid)
        old,new,_,_=artifact(source,int(info.fold),sid)
        i=y.shape[1]//2
        for col,arr in enumerate([y,old,new]):
            ax=axes[row,col]
            ax.imshow(arr[:,i,:].T,origin="lower",interpolation="nearest",
                      cmap=ListedColormap(COLORS),norm=BoundaryNorm(np.arange(-.5,4.5),4))
            if row==0:
                ax.set_title(["Ground truth","V2 selected","V3 selected"][col])
            ax.set_xticks([]); ax.set_yticks([])
            if col==0:
                ax.set_ylabel(f"{sid} ({info.delta_macro:+.3f})")
    fig.legend([Patch(color=c) for c in COLORS],LABELS,loc="lower center",ncol=4)
    fig.tight_layout(rect=[0,.04,1,1])
    fig.savefig(OUT/"figures"/"local_case_slices.png",dpi=180)
    plt.close(fig)


def plots(subjects, oracle, edges, csf, spatial, pairs, regions, worst, source):
    (OUT/"figures").mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    plt.figure(figsize=(6,5))
    plt.scatter(subjects.V2_macro,subjects.V3_macro,color="#17607B")
    plt.plot([0,1],[0,1],"--",color=".5")
    for sid in CONTRASTS:
        row=subjects.loc[sid]
        plt.annotate(sid,(row.V2_macro,row.V3_macro),xytext=(4,3),textcoords="offset points",fontsize=7)
    plt.xlabel("V2 Macro-F1");plt.ylabel("V3 Macro-F1")
    save("subject_v2_v3")
    plt.figure(figsize=(6,4))
    plt.scatter(subjects.tissue_coverage,subjects.V3_macro,color="#17607B")
    plt.xlabel("Fraction of true tissue covered by mask");plt.ylabel("V3 Macro-F1")
    save("coverage_vs_f1")
    cm=np.sum([np.array(json.loads(m)) for m in subjects.confusion_matrix_4],axis=0)
    norm=cm/cm.sum(axis=1,keepdims=True)
    fig,ax=plt.subplots(figsize=(5.8,4.8))
    image=ax.imshow(norm,cmap="Blues",vmin=0,vmax=1)
    for i,j in np.ndindex(4,4):
        ax.text(j,i,f"{norm[i,j]:.1%}",ha="center",va="center",color="white" if norm[i,j]>.52 else "black")
    ax.set(xticks=range(4),yticks=range(4),xticklabels=LABELS,yticklabels=LABELS,
           xlabel="Prediction",ylabel="Ground truth")
    fig.colorbar(image,ax=ax)
    save("confusion_matrix")
    group=csf.groupby("region")[["truth","V2_FN","V3_FN"]].sum()
    group[["V2_FN","V3_FN"]].div(group.truth,axis=0).plot.bar(color=["#788a99","#17607B"],rot=0,figsize=(5.4,4))
    plt.ylabel("Pooled CSF miss rate")
    save("csf_boundary")
    pivot=spatial.pivot(index="subject",columns="spatial_lambda",values="macro_f1")
    plt.figure(figsize=(7,4.4))
    for sid,line in pivot.iterrows():
        plt.plot(line.index,line,color="#72909b",alpha=.3)
        if sid in CONTRASTS[:4]:
            plt.annotate(sid,(2,line[2.]),xytext=(3,0),textcoords="offset points",fontsize=7)
    plt.plot(pivot.columns,pivot.mean(),color="#12566d",marker="o",linewidth=2,label="Subject mean")
    plt.xlabel("Fixed spatial lambda");plt.ylabel("Macro-F1");plt.legend()
    save("spatial_lambda")
    both=regions.groupby("truth")[["conflict","appearance_correct","spatial_correct","both_wrong"]].sum().reindex(LABELS)
    both[["appearance_correct","spatial_correct","both_wrong"]].div(both.conflict,axis=0).plot.bar(
        stacked=True,rot=0,color=["#687a8d","#4FC3F7","#cfd7da"],figsize=(7.2,4.2))
    plt.ylabel("Share of predictions in conflict")
    save("appearance_spatial_agreement")
    worst[[t+"_delta" for t in TISSUES]].plot.bar(color=COLORS[1:],rot=0,figsize=(7.2,4))
    plt.axhline(0,color=".35",linewidth=.8);plt.ylabel("V3 minus V2 tissue F1")
    save("case_tissue_changes")
    edge=edges.pivot_table(index="band",columns="tissue",values="Other_FP",aggfunc="sum").reindex(["0-2mm","2-5mm",">5mm"])
    edge[TISSUES].plot.bar(stacked=True,color=COLORS[1:],rot=0,figsize=(6.6,4))
    plt.ylabel("Other voxels assigned to tissue")
    save("other_error_sources")
    summary=oracle.groupby("scenario").macro_f1.mean()
    summary.loc["Actual V3"]=subjects.V3_macro.mean()
    summary.loc["Correct Other only"]=subjects.perfect_other_only_macro.mean()
    summary.sort_values().plot.barh(color="#448ba0",figsize=(7.3,4))
    plt.xlabel("Subject mean Macro-F1");plt.xlim(0,1)
    save("mask_oracle")
    sample_plot(source,subjects)


def report(source):
    configure_data(source)
    manifest=read(OUT/"manifest.json")
    frozen=read(V3/"manifest.json")
    b=csv("per_subject").set_index("subject")
    oracle=csv("mask_oracle")
    edges=csv("mask_edge")
    csf=csv("csf_boundary")
    breakdown=csv("csf_error_breakdown")
    gate=csv("gate_overlap")
    spatial=csv("spatial_sensitivity")
    pairs=csv("spatial_agreement")
    regions=csv("appearance_conflicts")
    assert len(b)==20 and len(oracle)==80 and len(spatial)==100 and len(regions)==240
    assert np.isclose(b.V3_macro.mean(),manifest["baseline_verification"]["frozen_V3_macro"])
    assert edges.Other_FP.sum()==b[["Other_to_"+t for t in TISSUES]].to_numpy().sum()
    assert np.array_equal(regions["conflict"],regions.appearance_correct+regions.spatial_correct+regions.both_wrong)
    csf_gm=appearance_overlap(b.index,frozen["config"]["radius_mm"])
    pivot=spatial.pivot(index="subject",columns="spatial_lambda",values="macro_f1")
    np.testing.assert_allclose(pivot[2.].sort_index(),b.V3_macro.sort_index(),atol=1e-12,rtol=0)
    training_stats=pd.read_csv(V3/"per_subject.csv")
    clean=training_stats[training_stats.noise==0].pivot(index="subject",columns="method",values="macro_f1")
    cases=b.loc[CONTRASTS].copy()
    cases["lambda2_minus_0"]=pivot[2.]-pivot[0.]
    cases["lambda_sweep_range"]=pivot.max(axis=1)-pivot.min(axis=1)
    cases["local_Std_increment_unscaled_F3_minus_F1"]=clean.F3-clean.F1
    cases["local_Std_increment_unscaled_F4_minus_F2"]=clean.F4-clean.F2
    cases["zscore_increment_F5_minus_F4"]=clean.F5-clean.F4
    for col in ["mri_p01","mri_p50","mri_p99"]:
        cases[col+"_cohort_percentile"]=b[col].rank(pct=True,method="average")
    case_cols=["V2_macro","V3_macro","delta_macro","tissue_coverage","mask_other_fraction",
               "mri_p01","mri_p50","mri_p99","mri_p01_cohort_percentile","mri_p50_cohort_percentile",
               "mri_p99_cohort_percentile","lambda2_minus_0","lambda_sweep_range",
               *[t+"_delta" for t in TISSUES],"CSF_precision","CSF_recall","CSF_f1",
               "local_Std_increment_unscaled_F3_minus_F1","local_Std_increment_unscaled_F4_minus_F2",
               "zscore_increment_F5_minus_F4"]
    cases[case_cols].to_csv(OUT/"worst_subject_comparison.csv")
    plots(b,oracle,edges,csf,spatial,pairs,regions,cases,source)

    actual=b.V3_macro.mean()
    old=b.V2_macro.mean()
    mean_oracle=oracle.groupby("scenario").macro_f1.mean()
    upper=mean_oracle["oracle_allow_other"]
    correction=b.perfect_other_only_macro.mean()-actual
    fp=b[["Other_to_"+t for t in TISSUES]].sum()
    # Mask-band volumes are repeated once per class. Other FP counts are disjoint across classes.
    band_vol=edges[edges.tissue=="CSF"].groupby("band").mask_voxels.sum()
    band_fp=edges.groupby("band").Other_FP.sum()
    fpr=b.forced_other_rate.mean()
    fr=b.predicted_tissue_contamination.mean()
    by_region=csf.groupby("region")[["truth","V2_FN","V3_FN","outside_mask","V3_to_GM","V3_to_WM"]].sum()
    rates=by_region[["V2_FN","V3_FN"]].div(by_region.truth,axis=0)
    counts=breakdown.groupby("method")[["CSF_FP","CSF_FN","CSF_to_GM","CSF_to_WM","GM_to_CSF","WM_to_CSF","Other_to_CSF","CSF_tp"]].sum()
    fractions=breakdown.groupby("method")[["CSF_precision","CSF_recall","CSF_f1"]].mean()
    disagreement=regions[["n","agree","conflict","appearance_correct","spatial_correct","both_wrong"]].sum()
    reg=regions.groupby("truth")[["n","agree","conflict","appearance_correct","spatial_correct","both_wrong"]].sum().reindex(LABELS)
    delta=pivot[2.]-pivot[0.]
    lower=pivot[2.]-pivot[1.]
    raw_inc=clean.F5-clean.F4
    mean_sig=gate.groupby("feature")[["overlap","separability"]].mean()
    mean_csf=csf_gm.groupby("feature")[["overlap","separability"]].mean()
    bcounts=counts.loc["selected"]
    difficult=", ".join(cases.index[:4])
    how="**Prioritize a small, training-only binary tissue gate, with CSF-specific error tracking.**"
    second="**Then test a small appearance-versus-spatial disagreement rule only if its benefit survives nested and external evaluation.**"
    lines=[
        "# V3 bottleneck diagnosis","",
        "## Verified baseline","",
        f"The 580 formal CSV records were checked against the stored 4×4 matrices. The 20 zero-noise saved "
        f"predictions of each version were rescored directly against aligned truth. V2 selected KNN Macro-F1 is **{old:.4f}** "
        f"and V3 core is **{actual:.4f}**. V3 CSF / GM / WM F1 are "
        + " / ".join(f"{b[t+'_f1'].mean():.4f}" for t in TISSUES)+f". Other FP is **{fpr:.4%}**.",
        "The saved inner choices, held-out subject IDs and actual training counts were cross-checked. "
        "All case selection, oracle use and sensitivity scoring below are retrospective diagnostics.",
        "",
        "## A. Candidate mask and upper bound","",
        f"Subject-mean candidate tissue coverage is **{b.tissue_coverage.mean():.2%}** "
        f"(range {b.tissue_coverage.min():.2%}–{b.tissue_coverage.max():.2%}); tissue omission is "
        f"{b.tissue_omission_rate.mean():.2%}. Mask Other contamination is **{b.mask_other_fraction.mean():.2%}**. "
        f"Pooled outside-mask tissue misses total {b.missed_outside.sum():,}. "
        "The mask is computed using only the fixed MRI rule.", "",
        "| Tissue | Mean mask recall | Outside-mask misses | F1 gain from correcting this tissue's Other FP only |",
        "|---|---:|---:|---:|",
        *[f"| {t} | {b[t+'_mask_recall'].mean():.2%} | {b[t+'_outside'].sum():,} | "
          f"{b[t+'_f1_gain_removing_other_fp'].mean():+.4f} |" for t in TISSUES],
        "",
        "| Diagnostic scenario | CSF F1 | GM F1 | WM F1 | Macro-F1 | Other FP |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, group in oracle.groupby("scenario"):
        lines.append(f"| {name} | "+" | ".join(f"{group[t+'_f1'].mean():.4f}" for t in TISSUES)
                     +f" | {group.macro_f1.mean():.4f} | {group.background_false_positive_rate.mean():.4%} |")
    lines += [
        "",
        f"Oracle A permits correct prediction of Other inside the mask and yields **{upper:.4f}** "
        f"(gap **{upper-actual:+.4f}**). Each tissue has precision 1 and F1 = 2r/(1+r) for "
        "mask recall r. The three forced-label cases are illustrative scenarios. Their ordering depends on "
        "which tissue absorbs the false positives and the tissue denominators.",
        f"Under forced three-class inference, {int(b.forced_other_voxels.sum()):,} true Other voxels are labeled tissue. "
        f"This is {fpr:.4%} of true Other by subject mean and "
        f"{b.forced_other_fraction_of_full_volume.mean():.4%} of the full scored volume by subject mean.",
        "",
        "## B. Other false positives and gate feasibility","",
        f"Other → CSF / GM / WM counts are **{fp.iloc[0]:,} / {fp.iloc[1]:,} / {fp.iloc[2]:,}**. "
        "The reverse counts, which are tissue misses outside the mask for V3 core, are "
        + " / ".join(f"{b[t+'_to_Other'].sum():,}" for t in TISSUES)+".",
        f"Other FP rate divides by true Other. Predicted-tissue contamination divides by all predicted "
        f"tissue and averages **{fr:.2%}**. The evaluation label Other includes non-target or unlabeled structures. "
        f"Correcting only true Other false positives would lift Macro-F1 by **{correction:+.4f}** "
        f"to **{b.perfect_other_only_macro.mean():.4f}**. This truth-based intervention is a diagnostic bound for "
        "perfect rejection with all other predictions unchanged. Its gain cannot be added to other counterfactual gains.",
        "",
        "| Physical distance to mask exterior | Mask voxels | Other FP | Share of all Other FP | Other fraction in band |",
        "|---|---:|---:|---:|---:|",
        *[f"| {band} | {band_vol[band]:,} | {band_fp[band]:,} | {band_fp[band]/band_fp.sum():.2%} | "
          f"{band_fp[band]/band_vol[band]:.2%} |" for band in ["0-2mm","2-5mm",">5mm"]],
        "",
        "Distances use center-to-nearest exterior voxel in physical units. In-mask Other appearance was compared "
        "to true tissue using per-subject histogram overlap and an oriented univariate rank AUC "
        "(larger direction chosen retrospectively). These are descriptive separability statistics.",
        "",
        "| Feature | Tissue–Other overlap | Oriented AUC | CSF–GM overlap | Oriented AUC |",
        "|---|---:|---:|---:|---:|",
        *[f"| {f} | {mean_sig.loc[f,'overlap']:.3f} | {mean_sig.loc[f,'separability']:.3f} | "
          f"{mean_csf.loc[f,'overlap']:.3f} | {mean_csf.loc[f,'separability']:.3f} |"
          for f in ["gray_zscore","local_mean","local_std"]],
        "",
        "Overlap means a threshold on one appearance feature is likely to trade false positives for tissue misses. "
        "No binary gate was trained. Spatial context and multivariate combination still require validation.",
        "",
        "## C. Spatial dependency","",
        "The saved standardized training examples, training-fitted scaler, local channels, normalization and voting "
        "were fixed while rebuilding four neighbor indices per fold. Lambda 2 uses the saved core predictions. "
        "This isolates sensitivity within the final V3 recipe; it does not mix in the F0 spatial ablation. "
        "The original 81.14% diagnostic describes expected squared-distance variance, not decision attribution.",
        "",
        "| Spatial lambda | Macro-F1 | CSF F1 | GM F1 | WM F1 | Prediction changed inside mask vs lambda 2 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for w,df in spatial.groupby("spatial_lambda"):
        lines.append(f"| {w:g} | {df.macro_f1.mean():.4f} | "
                     +" | ".join(f"{df[t+'_f1'].mean():.4f}" for t in TISSUES)
                     +f" | {df.difference_in_mask.mean():.2%} |")
    lines += [
        "",
        f"Lambda 2 versus 0 raises Macro-F1 in {(delta>0).sum()}/20 subjects. Cases harmed: "
        +(", ".join(f"{sid} ({v:+.4f})" for sid,v in delta[delta<0].sort_values().items()) or "none")
        +". Against lambda 1, affected cases often differ. Lambda 2 harmed "
        +(", ".join(f"{sid} ({v:+.4f})" for sid,v in lower[lower<0].sort_values().items()) or "none")+".",
        "Largest gains versus lambda 0: "
        +", ".join(f"{sid} ({v:+.4f})" for sid,v in delta.nlargest(4).items())+".",
        "",
        f"The strict Mean+Std matched appearance and spatial recipes agree on "
        f"**{disagreement.agree/disagreement.n:.2%}** of in-mask voxels (pooled). On disagreement, "
        f"appearance is correct in **{disagreement.appearance_correct/disagreement.conflict:.2%}** and "
        f"spatial in **{disagreement.spatial_correct/disagreement.conflict:.2%}**. Other conflicts cannot be "
        "correct for either three-class model. Fold 3 required one additional Mean+Std fit using the same "
        "training samples, because its selected V3 recipe used Std only.",
        "",
        "| True class on disagreement | Conflicts | Appearance only correct | Spatial only correct | Neither correct |",
        "|---|---:|---:|---:|---:|",
        *[f"| {t} | {reg.loc[t,'conflict']:,} | {reg.loc[t,'appearance_correct']:,} | "
          f"{reg.loc[t,'spatial_correct']:,} | {reg.loc[t,'both_wrong']:,} |" for t in LABELS],
        "",
        "Spatial agreement, changed truth labels, and win/loss counts by physical band and subject are saved in "
        "the sensitivity tables. These outcomes neither select a new lambda nor establish that a learned "
        "adaptive gate would identify the voxels that benefit.",
        "",
        "## D. CSF errors","",
        f"Mean precision/recall/F1 are **{b.CSF_precision.mean():.4f} / {b.CSF_recall.mean():.4f} / {b.CSF_f1.mean():.4f}**. "
        f"V3 has {bcounts.CSF_FN:,} pooled CSF false negatives and {bcounts.CSF_FP:,} false positives. "
        f"CSF→GM = {bcounts.CSF_to_GM:,}, CSF→WM = {bcounts.CSF_to_WM:,}; "
        f"GM→CSF = {bcounts.GM_to_CSF:,}, WM→CSF = {bcounts.WM_to_CSF:,}, "
        f"Other→CSF = {bcounts.Other_to_CSF:,}.",
        "",
        "| True CSF region | Voxels | V2 miss rate | V3 miss rate | V3 misses outside mask | V2 minus V3 missed CSF |",
        "|---|---:|---:|---:|---:|---:|",
        *[f"| {name} | {by_region.loc[name,'truth']:,} | {rates.loc[name,'V2_FN']:.2%} | "
          f"{rates.loc[name,'V3_FN']:.2%} | {by_region.loc[name,'outside_mask']:,} | "
          f"{by_region.loc[name,'V2_FN']-by_region.loc[name,'V3_FN']:,} |" for name in ["boundary","interior"]],
        "",
        "Boundary is true CSF at center distance ≤2 mm from non-CSF, including padded volume exterior. "
        "The truth-derived distances were never exposed to the feature pipeline.",
        "",
        "| Sampling | CSF precision | CSF recall | CSF false positives | GM→CSF | Other→CSF |",
        "|---|---:|---:|---:|---:|---:|",
        *[f"| {n} | {fractions.loc[n,'CSF_precision']:.4f} | "
          f"{fractions.loc[n,'CSF_recall']:.4f} | {counts.loc[n,'CSF_FP']:,} | "
          f"{counts.loc[n,'GM_to_CSF']:,} | {counts.loc[n,'Other_to_CSF']:,} |"
          for n in ["F0","csf_0.025","csf_0.05","csf_0.1","csf_0.15"]],
        "",
        "Increasing CSF sampling at equal supervision increased positive predictions and lowered precision. "
        "The univariate overlap, confusion directions and dependence on lambda are compatible with weak appearance "
        "separability and reliance on spatial context. Boundary errors and low training share are observed; "
        "these measurements do not independently identify the causes of each misclassified voxel.",
        "",
        "## E. Retrospective case comparison","",
        f"V3 increased subject Macro-F1 in {(b.delta_macro>0).sum()} cases and decreased it in {(b.delta_macro<0).sum()}. "
        f"The four declines ({difficult}) and three positive controls were selected from known outcomes.",
        "",
        "| Subject | Δ Macro | Δ CSF / GM / WM | Mask recall | Mask Other | MRI P01 / P50 / P99 | λ2−λ0 | λ range | Std gain F3−F1 / F4−F2 |",
        "|---|---:|---|---:|---:|---|---:|---:|---|",
    ]
    for sid,r in cases.iterrows():
        lines.append(f"| {sid} | {r.delta_macro:+.4f} | "
                     +" / ".join(f"{r[t+'_delta']:+.3f}" for t in TISSUES)
                     +f" | {r.tissue_coverage:.2%} | {r.mask_other_fraction:.2%} | "
                     f"{r.mri_p01:.1f} / {r.mri_p50:.1f} / {r.mri_p99:.1f} | {r.lambda2_minus_0:+.4f} | "
                     f"{r.lambda_sweep_range:.4f} | {r.local_Std_increment_unscaled_F3_minus_F1:+.4f} / "
                     f"{r.local_Std_increment_unscaled_F4_minus_F2:+.4f} |")
    lines += ["",
        "P01/P50/P99 are raw in-mask MRI summaries, with cohort percentiles in the CSV. "
        "A tail value suggests intensity variation, not a scanner artifact diagnosis. "
        "F3−F1 and F4−F2 isolate adding Std in the frozen unnormalized lambda=1 comparisons. "
        "They do not identify the causal contribution of Std to the final nested-model decline.",
        "",
        "## F. Priorities for a later study","",
        "| Priority | Bottleneck | Evidence | Severity |",
        "|---|---|---|---|",
        f"| 1 | Other FP / representation | Perfect Other-only correction +{correction:.4f}; "
        f"{band_fp['>5mm']/band_fp.sum():.1%} of those errors are >5 mm from exterior | High, subject to gate recall |",
        f"| 2 | CSF confusions and spatial sensitivity | {bcounts.CSF_FN:,} CSF misses, "
        f"{bcounts.CSF_FP:,} erroneous CSF calls; λ2−λ0 mean {delta.mean():+.4f} with voxel-level spatial harms | High; strongly interrelated |",
        f"| 3 | Intensity / local features | V3 F5−F4 Z-score mean {raw_inc.mean():+.4f}, range "
        f"{raw_inc.min():+.4f} to {raw_inc.max():+.4f}; no uniform benefit | Secondary, subject dependent |",
        f"| 4 | Candidate-mask omission | Mean omission {b.tissue_omission_rate.mean():.2%}; "
        f"mask-only perfect classification upper bound {upper:.4f} | Lower as an omission bottleneck |",
        "",
        how,second,
        "Gate validation should quantify tissue misses rather than assume false-positive reductions improve Macro-F1. "
        "Spatial adaptation is conditional because fixed spatial weighting was usually helpful, and the retrospective "
        "conflicts alone do not show that a gate can predict which model will be right.",
        "",
        "## COMP4043 alignment and verification","",
        "| Diagnostic | Lecture and slide | Connection |",
        "|---|---|---|",
        "| Intensity overlap / masks / local features | Lecture 03 P24–25 and P36–38 | Preprocessing, normalization, feature creation and relevance. Physical mask and anatomical boundaries are project-specific diagnostics. |",
        "| CSF sampling | Lecture 03 P56–57 | Skew and no-replacement sampling. Minority quota adjustment is an application extension. |",
        "| Coordinate scales and disagreement | Lecture 04 Advanced P32–34 | Euclidean KNN and attribute axis stretching; scales change distances, not voting weights. |",
        "| Historical control | Lecture 05 P22–23 | Centroids and distance objective; archived K-Means stays unchanged. |",
        "| Binary and adaptive gates | Course concepts applied | Further supervised decision-rule extensions, not algorithms ascribed to the slides. |",
        "",
        "Data, historical model files and prediction artifacts were read only. The manifests record source fingerprints. "
        "There was no candidate search, no label-informed mask update, and no new formal V4 model. "
        "The same 20 IBSR subjects already informed V3 development; future tests should disclose repeated-cohort "
        "selection bias and seek external validation.",
        "",
        f"[Source and inference manifest]({REPORT_LINK}/manifest.json) · "
        f"[Per-subject table]({REPORT_LINK}/per_subject.csv) · "
        f"[All lambda pairs]({REPORT_LINK}/spatial_agreement.csv) · "
        f"[Verification log]({REPORT_LINK}/verification.json) · "
        "[Reproduction and recommendations](V4_RESEARCH_RECOMMENDATIONS.md)", ""]
    (ROOT/"reports/V3_BOTTLENECK_DIAGNOSIS.md").write_text("\n".join(lines),encoding="utf-8")
    summary=[
        "# V3 bottleneck summary","",
        f"- Verified frozen V3 core **{actual:.4f} Macro-F1**, against V2 **{old:.4f}**.",
        f"- Oracle A **{upper:.4f}**, with **{b.tissue_coverage.mean():.2%}** tissue coverage. The forced-label "
        f"scenarios span **{mean_oracle.filter(like='forced').min():.4f}–{mean_oracle.filter(like='forced').max():.4f}** "
        "and keep all in-mask Other false positives.",
        f"- Perfect Other-only correction **+{correction:.4f}**. Mask Other contamination "
        f"**{b.mask_other_fraction.mean():.2%}**. **{band_fp['>5mm']/band_fp.sum():.1%}** of these false positives are >5 mm inside.",
        f"- Within the fixed final recipe, λ2 vs λ0 is **{delta.mean():+.4f}** by subject mean. "
        f"On strict Mean+Std disagreements, spatial is correct **{disagreement.spatial_correct/disagreement.conflict:.2%}**, "
        f"appearance **{disagreement.appearance_correct/disagreement.conflict:.2%}**.",
        f"- CSF boundary/interior miss rates **{rates.loc['boundary','V3_FN']:.2%} / {rates.loc['interior','V3_FN']:.2%}**. "
        f"Most false-positive CSF comes from {'Other' if bcounts.Other_to_CSF>bcounts.GM_to_CSF else 'GM'} when comparing the two largest candidates.",
        "", how, second, "", "[Full diagnosis](V3_BOTTLENECK_DIAGNOSIS.md)", ""]
    (ROOT/"reports/V3_BOTTLENECK_SUMMARY.md").write_text("\n".join(summary),encoding="utf-8")
    recommendations=[
        "# V4 research recommendations","",
        "These are proposed tests, with no V4 model fitted during this diagnosis.","",
        "## 1. Binary tissue gate with CSF safeguards","",
        f"Perfect Other-only correction adds {correction:+.4f} Macro-F1. "
        "A gate is supervised KNN (Lecture 04 P32–34) with a task-specific two-stage decision rule. "
        "Use original mask, frozen tissue model, whole-volume evaluation and matched sample/query budgets. "
        "Fit one compact binary KNN per fold from separately sampled tissue and Other on the training subjects. "
        "Compare appearance alone and appearance plus relative XYZ at a single prespecified scale, with the gate disabled as control. "
        "Make no outer choices. Keep tissue/CSF recall as an inner guardrail because low precision gains can be offset by tissue omissions. "
        "This requires one extra lightweight fit per candidate and KNN neighbor queries, not a new MRI pipeline.",
        "",
        "## 2. Conditional spatial contribution","",
        f"Spatial λ2 gives {delta.mean():+.4f} over λ0 on the fixed V3 feature sets; strict Mean+Std tests also expose harmful voxels. "
        "If the first experiment clarifies the frequent Other errors, use the disagreement analysis to design a small "
        "rule based on training-only observable signals such as relative neighbor agreement. Compare fixed λ0, fixed "
        "λ2, and one prespecified rule with the same samples, preprocessing and split. Two frozen indices per fold "
        "are enough for a first evaluation. Defer any learned gate if the small rule is unstable. "
        "An adaptive rule extends attribute axis scaling in Lecture 04 P32–34.",
        "",
        "For both experiments, lock candidate lists before evaluation, preserve a baseline, and disclose reuse of the IBSR 20. "
        "The identified worst subjects are for auditing only. Evaluate generalization on another cohort when possible.",
        "",
        "## Reproduce this diagnostic","",
        "From the diagnosis branch with the original authorized data project and locally retained V2/V3 outputs:",
        "",
        "```powershell",
        '$project = "C:\\path\\to\\MRI_Brain_Tissue_Segmentation2.0"',
        '$python = Join-Path $project ".venv\\Scripts\\python.exe"',
        "& $python -B -m pytest -q -p no:cacheprovider tests/test_bottleneck.py",
        "& $python -B -m diagnostics.bottleneck --data-project $project --jobs 5",
        "& $python -B -m diagnostics.report --data-project $project",
        "```",
        "",
        "Retain the original V3 selected joblib/NPZ files in the V3 checkout and original V2 selected NPY files "
        "in the original data project. Diagnostic spatial checkpoint JSON files support a resumed run. "
        "For a fresh reproduction use an empty diagnostic output directory. "
        "No IBSR image, label array or model binary is included in publication.",
        ""]
    (ROOT/"reports/V4_RESEARCH_RECOMMENDATIONS.md").write_text("\n".join(recommendations),encoding="utf-8")
    verify={"diagnostic_subjects":len(b),"oracle_scenarios":len(oracle),"spatial_subject_conditions":len(spatial),
            "pairwise_lambda_records":len(pairs),"fixed_v3_lambda2_csv_match":"passed",
            "edge_false_positive_conservation":"passed","disagreement_partition":"passed",
            "plots":len(list((OUT/"figures").glob("*.png"))),"diagnostic_unit_tests":2}
    (OUT/"verification.json").write_text(json.dumps(verify,indent=2)+"\n",encoding="utf-8")
    print(f"Verified diagnosis and reports: {OUT}",flush=True)


if __name__=="__main__":
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument("--data-project",required=True,type=lambda x:Path(x).resolve())
    report(p.parse_args().data_project)

