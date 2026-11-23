# V3 bottleneck diagnosis

## Verified baseline

The 580 formal CSV records were checked against the stored 4×4 matrices. The 20 zero-noise saved predictions of each version were rescored directly against aligned truth. V2 selected KNN Macro-F1 is **0.5784** and V3 core is **0.6128**. V3 CSF / GM / WM F1 are 0.5042 / 0.6371 / 0.6972. Other FP is **5.8686%**.
The saved inner choices, held-out subject IDs and actual training counts were cross-checked. All case selection, oracle use and sensitivity scoring below are retrospective diagnostics.

## A. Candidate mask and upper bound

Subject-mean candidate tissue coverage is **98.03%** (range 92.58%–99.85%); tissue omission is 1.97%. Mask Other contamination is **30.15%**. Pooled outside-mask tissue misses total 130,553. The mask is computed using only the fixed MRI rule.

| Tissue | Mean mask recall | Outside-mask misses | F1 gain from correcting this tissue's Other FP only |
|---|---:|---:|---:|
| CSF | 99.93% | 93 | +0.1287 |
| GM | 96.89% | 127,190 | +0.2059 |
| WM | 99.86% | 3,270 | +0.0456 |

| Diagnostic scenario | CSF F1 | GM F1 | WM F1 | Macro-F1 | Other FP |
|---|---:|---:|---:|---:|---:|
| forced_other_to_CSF | 0.1595 | 0.9839 | 0.9993 | 0.7143 | 5.8686% |
| forced_other_to_GM | 0.9996 | 0.7225 | 0.9993 | 0.9071 | 5.8686% |
| forced_other_to_WM | 0.9996 | 0.9839 | 0.6473 | 0.8770 | 5.8686% |
| oracle_allow_other | 0.9996 | 0.9839 | 0.9993 | 0.9943 | 0.0000% |

Oracle A permits correct prediction of Other inside the mask and yields **0.9943** (gap **+0.3814**). Each tissue has precision 1 and F1 = 2r/(1+r) for mask recall r. The three forced-label cases are illustrative scenarios. Their ordering depends on which tissue absorbs the false positives and the tissue denominators.
Under forced three-class inference, 4,314,367 true Other voxels are labeled tissue. This is 5.8686% of true Other by subject mean and 5.2750% of the full scored volume by subject mean.

## B. Other false positives and gate feasibility

Other → CSF / GM / WM counts are **60,786 / 3,865,286 / 388,295**. The reverse counts, which are tissue misses outside the mask for V3 core, are 93 / 127,190 / 3,270.
Other FP rate divides by true Other. Predicted-tissue contamination divides by all predicted tissue and averages **30.15%**. The evaluation label Other includes non-target or unlabeled structures. Correcting only true Other false positives would lift Macro-F1 by **+0.1267** to **0.7396**. This truth-based intervention is a diagnostic bound for perfect rejection with all other predictions unchanged. Its gain cannot be added to other counterfactual gains.

| Physical distance to mask exterior | Mask voxels | Other FP | Share of all Other FP | Other fraction in band |
|---|---:|---:|---:|---:|
| 0-2mm | 870,758 | 602,741 | 13.97% | 69.22% |
| 2-5mm | 2,348,802 | 1,339,202 | 31.04% | 57.02% |
| >5mm | 8,663,348 | 2,372,424 | 54.99% | 27.38% |

Distances use center-to-nearest exterior voxel in physical units. In-mask Other appearance was compared to true tissue using per-subject histogram overlap and an oriented univariate rank AUC (larger direction chosen retrospectively). These are descriptive separability statistics.

| Feature | Tissue–Other overlap | Oriented AUC | CSF–GM overlap | Oriented AUC |
|---|---:|---:|---:|---:|
| gray_zscore | 0.448 | 0.784 | 0.373 | 0.880 |
| local_mean | 0.445 | 0.802 | 0.543 | 0.786 |
| local_std | 0.584 | 0.734 | 0.461 | 0.805 |

Overlap means a threshold on one appearance feature is likely to trade false positives for tissue misses. No binary gate was trained. Spatial context and multivariate combination still require validation.

## C. Spatial dependency

The saved standardized training examples, training-fitted scaler, local channels, normalization and voting were fixed while rebuilding four neighbor indices per fold. Lambda 2 uses the saved core predictions. This isolates sensitivity within the final V3 recipe; it does not mix in the F0 spatial ablation. The original 81.14% diagnostic describes expected squared-distance variance, not decision attribution.

| Spatial lambda | Macro-F1 | CSF F1 | GM F1 | WM F1 | Prediction changed inside mask vs lambda 2 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.4924 | 0.1897 | 0.6411 | 0.6463 | 17.44% |
| 0.25 | 0.5343 | 0.2787 | 0.6466 | 0.6775 | 13.24% |
| 0.5 | 0.5614 | 0.3496 | 0.6458 | 0.6889 | 10.23% |
| 1 | 0.5903 | 0.4318 | 0.6422 | 0.6970 | 6.42% |
| 2 | 0.6128 | 0.5042 | 0.6371 | 0.6972 | 0.00% |

Lambda 2 versus 0 raises Macro-F1 in 20/20 subjects. Cases harmed: none. Against lambda 1, affected cases often differ. Lambda 2 harmed 202_3 (-0.0250), 205_3 (-0.0082), 110_3 (-0.0012), 4_8 (-0.0007).
Largest gains versus lambda 0: 15_3 (+0.2280), 12_3 (+0.2013), 6_10 (+0.1633), 11_3 (+0.1592).

The strict Mean+Std matched appearance and spatial recipes agree on **82.25%** of in-mask voxels (pooled). On disagreement, appearance is correct in **26.31%** and spatial in **32.71%**. Other conflicts cannot be correct for either three-class model. Fold 3 required one additional Mean+Std fit using the same training samples, because its selected V3 recipe used Std only.

| True class on disagreement | Conflicts | Appearance only correct | Spatial only correct | Neither correct |
|---|---:|---:|---:|---:|
| Other | 845,640 | 0 | 0 | 845,640 |
| CSF | 48,219 | 3,223 | 39,073 | 5,923 |
| GM | 656,855 | 286,227 | 369,959 | 669 |
| WM | 558,386 | 265,355 | 280,912 | 12,119 |

Spatial agreement, changed truth labels, and win/loss counts by physical band and subject are saved in the sensitivity tables. These outcomes neither select a new lambda nor establish that a learned adaptive gate would identify the voxels that benefit.

## D. CSF errors

Mean precision/recall/F1 are **0.4868 / 0.5998 / 0.5042**. V3 has 47,218 pooled CSF false negatives and 91,144 false positives. CSF→GM = 39,677, CSF→WM = 7,448; GM→CSF = 16,012, WM→CSF = 14,346, Other→CSF = 60,786.

| True CSF region | Voxels | V2 miss rate | V3 miss rate | V3 misses outside mask | V2 minus V3 missed CSF |
|---|---:|---:|---:|---:|---:|
| boundary | 71,248 | 60.58% | 45.81% | 83 | 10,524 |
| interior | 47,612 | 24.38% | 30.62% | 10 | -2,972 |

Boundary is true CSF at center distance ≤2 mm from non-CSF, including padded volume exterior. The truth-derived distances were never exposed to the feature pipeline.

| Sampling | CSF precision | CSF recall | CSF false positives | GM→CSF | Other→CSF |
|---|---:|---:|---:|---:|---:|
| F0 | 0.4181 | 0.5262 | 99,855 | 11,726 | 82,613 |
| csf_0.025 | 0.3694 | 0.6123 | 137,869 | 23,880 | 102,977 |
| csf_0.05 | 0.3038 | 0.7210 | 212,364 | 53,177 | 136,145 |
| csf_0.1 | 0.2446 | 0.8116 | 322,849 | 106,688 | 168,503 |
| csf_0.15 | 0.2064 | 0.8568 | 428,416 | 158,326 | 201,844 |

Increasing CSF sampling at equal supervision increased positive predictions and lowered precision. The univariate overlap, confusion directions and dependence on lambda are compatible with weak appearance separability and reliance on spatial context. Boundary errors and low training share are observed; these measurements do not independently identify the causes of each misclassified voxel.

## E. Retrospective case comparison

V3 increased subject Macro-F1 in 16 cases and decreased it in 4. The four declines (202_3, 110_3, 205_3, 16_3) and three positive controls were selected from known outcomes.

| Subject | Δ Macro | Δ CSF / GM / WM | Mask recall | Mask Other | MRI P01 / P50 / P99 | λ2−λ0 | λ range | Std gain F3−F1 / F4−F2 |
|---|---:|---|---:|---:|---|---:|---:|---|
| 202_3 | -0.0958 | -0.164 / -0.022 / -0.101 | 99.46% | 6.25% | 54.0 / 134.0 / 179.0 | +0.0151 | 0.0568 | +0.0749 / +0.0952 |
| 110_3 | -0.0438 | -0.080 / -0.037 / -0.014 | 99.73% | 10.46% | 70.0 / 150.0 / 200.0 | +0.0915 | 0.0927 | +0.0748 / +0.0154 |
| 205_3 | -0.0270 | -0.055 / -0.006 / -0.020 | 99.48% | 5.62% | 57.0 / 142.0 / 187.0 | +0.1113 | 0.1195 | +0.0596 / +0.0550 |
| 16_3 | -0.0078 | -0.057 / -0.023 / +0.057 | 97.71% | 51.35% | 15.0 / 71.0 / 169.0 | +0.1420 | 0.1420 | +0.0677 / +0.0272 |
| 12_3 | +0.1122 | +0.309 / -0.016 / +0.044 | 99.70% | 52.09% | 18.0 / 126.0 / 195.0 | +0.2013 | 0.2013 | +0.0803 / +0.0163 |
| 8_4 | +0.0900 | +0.259 / +0.014 / -0.003 | 97.22% | 5.12% | 55.0 / 149.0 / 221.0 | +0.1126 | 0.1126 | +0.0686 / +0.0413 |
| 5_8 | +0.0824 | -0.112 / +0.014 / +0.346 | 96.68% | 44.87% | 23.0 / 83.0 / 193.0 | +0.1592 | 0.1592 | +0.0224 / +0.0049 |

P01/P50/P99 are raw in-mask MRI summaries, with cohort percentiles in the CSV. A tail value suggests intensity variation, not a scanner artifact diagnosis. F3−F1 and F4−F2 isolate adding Std in the frozen unnormalized lambda=1 comparisons. They do not identify the causal contribution of Std to the final nested-model decline.

## F. Priorities for a later study

| Priority | Bottleneck | Evidence | Severity |
|---|---|---|---|
| 1 | Other FP / representation | Perfect Other-only correction +0.1267; 55.0% of those errors are >5 mm from exterior | High, subject to gate recall |
| 2 | CSF confusions and spatial sensitivity | 47,218 CSF misses, 91,144 erroneous CSF calls; λ2−λ0 mean +0.1205 with voxel-level spatial harms | High; strongly interrelated |
| 3 | Intensity / local features | V3 F5−F4 Z-score mean -0.0018, range -0.1076 to +0.0941; no uniform benefit | Secondary, subject dependent |
| 4 | Candidate-mask omission | Mean omission 1.97%; mask-only perfect classification upper bound 0.9943 | Lower as an omission bottleneck |

**Prioritize a small, training-only binary tissue gate, with CSF-specific error tracking.**
**Then test a small appearance-versus-spatial disagreement rule only if its benefit survives nested and external evaluation.**
Gate validation should quantify tissue misses rather than assume false-positive reductions improve Macro-F1. Spatial adaptation is conditional because fixed spatial weighting was usually helpful, and the retrospective conflicts alone do not show that a gate can predict which model will be right.

## COMP4043 alignment and verification

| Diagnostic | Lecture and slide | Connection |
|---|---|---|
| Intensity overlap / masks / local features | Lecture 03 P24–25 and P36–38 | Preprocessing, normalization, feature creation and relevance. Physical mask and anatomical boundaries are project-specific diagnostics. |
| CSF sampling | Lecture 03 P56–57 | Skew and no-replacement sampling. Minority quota adjustment is an application extension. |
| Coordinate scales and disagreement | Lecture 04 Advanced P32–34 | Euclidean KNN and attribute axis stretching; scales change distances, not voting weights. |
| Historical control | Lecture 05 P22–23 | Centroids and distance objective; archived K-Means stays unchanged. |
| Binary and adaptive gates | Course concepts applied | Further supervised decision-rule extensions, not algorithms ascribed to the slides. |

Data, historical model files and prediction artifacts were read only. The manifests record source fingerprints. There was no candidate search, no label-informed mask update, and no new formal V4 model. The same 20 IBSR subjects already informed V3 development; future tests should disclose repeated-cohort selection bias and seek external validation.

[Source and inference manifest](../results/v3/diagnostics/bottleneck_analysis/manifest.json) · [Per-subject table](../results/v3/diagnostics/bottleneck_analysis/per_subject.csv) · [All lambda pairs](../results/v3/diagnostics/bottleneck_analysis/spatial_agreement.csv) · [Verification log](../results/v3/diagnostics/bottleneck_analysis/verification.json) · [Reproduction and recommendations](V4_RESEARCH_RECOMMENDATIONS.md)
