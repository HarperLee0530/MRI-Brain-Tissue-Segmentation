# V3 formal results

Formal run **667641b258c8** contains 580 records on 20 IBSR subjects using the five frozen V2 outer folds. F0 exactly reproduced all 60 V2 KNN confusion matrices at 0%, 3% and 5% noise. Archived V2 K-Means and A/B/C/D remain in the [V2 report](V2_RESULTS.md).

| Clean condition | CSF F1 | GM F1 | WM F1 | Macro-F1 | Other FP rate |
|---|---:|---:|---:|---:|---:|
| F0 / V2 selected KNN | 0.4478 | 0.6422 | 0.6450 | 0.5784 | 5.8686% |
| V3 core nested selection | 0.5042 | 0.6371 | 0.6972 | 0.6128 | 5.8686% |
| V3 optional nested rejection | 0.5105 | 0.6354 | 0.6918 | 0.6126 | 5.8025% |
| Training majority in the same mask | 0.0000 | 0.5823 | 0.0000 | 0.1941 | 5.8686% |
| Archived V2 K-Means | 0.0746 | 0.5998 | 0.6427 | 0.4390 | 5.8686% |

The V3 core change was **+0.0345** Macro-F1 with a descriptive paired bootstrap 95% interval [+0.0128, +0.0540]. CSF F1 changed by **+0.0564** and the Other FP rate changed by **+0.000 percentage points**. The optional rule changed Other FP by -0.066 points relative to the core selection and Macro-F1 by -0.0003.

## Controlled comparisons

Sampling and spatial scaling change one factor relative to each fold's F0 recipe. Fusion is a prespecified feature suite at the original sampling and lambda=1. F2–F4 add local features to unnormalized F1. F5 changes normalization relative to F4. Rejection thresholds below use the same selected KNN. Outer means describe effects and were excluded from selection.

| Condition | CSF F1 | GM F1 | WM F1 | Macro-F1 | Other FP rate |
|---|---:|---:|---:|---:|---:|
| F0 | 0.4478 | 0.6422 | 0.6450 | 0.5784 | 5.8686% |
| F1 | 0.3271 | 0.6356 | 0.6559 | 0.5396 | 5.8686% |
| F2 | 0.4139 | 0.6363 | 0.6739 | 0.5747 | 5.8686% |
| F3 | 0.4715 | 0.6360 | 0.7027 | 0.6034 | 5.8686% |
| F4 | 0.4717 | 0.6369 | 0.7044 | 0.6043 | 5.8686% |
| F5 | 0.4567 | 0.6458 | 0.7051 | 0.6025 | 5.8686% |
| csf_0.025 | 0.4455 | 0.6423 | 0.6450 | 0.5776 | 5.8686% |
| csf_0.05 | 0.4163 | 0.6413 | 0.6450 | 0.5675 | 5.8686% |
| csf_0.1 | 0.3662 | 0.6379 | 0.6440 | 0.5494 | 5.8686% |
| csf_0.15 | 0.3242 | 0.6345 | 0.6420 | 0.5336 | 5.8686% |
| dummy | 0.0000 | 0.5823 | 0.0000 | 0.1941 | 5.8686% |
| lambda_0 | 0.1272 | 0.6108 | 0.5615 | 0.4332 | 5.8686% |
| lambda_0.25 | 0.3658 | 0.6449 | 0.6349 | 0.5486 | 5.8686% |
| lambda_0.5 | 0.4059 | 0.6443 | 0.6396 | 0.5632 | 5.8686% |
| lambda_2 | 0.4887 | 0.6385 | 0.6529 | 0.5934 | 5.8686% |
| reject_0.5 | 0.5000 | 0.6370 | 0.6972 | 0.6114 | 5.8319% |
| reject_0.6 | 0.4829 | 0.6255 | 0.6796 | 0.5960 | 5.5328% |
| reject_0.7 | 0.4514 | 0.6032 | 0.6463 | 0.5670 | 5.2123% |
| reject_0.8 | 0.4033 | 0.5647 | 0.5953 | 0.5211 | 4.8128% |
| selected | 0.5042 | 0.6371 | 0.6972 | 0.6128 | 5.8686% |
| selected_reject | 0.5105 | 0.6354 | 0.6918 | 0.6126 | 5.8025% |

## Fold selections and training exposure

| Fold | V2 actual counts CSF / GM / WM | CSF share | Sampling winner | Spatial winner | Fusion winner | Final (local; normalization) | CSF target | Spatial lambda | Rejection threshold |
|---|---|---:|---|---|---|---|---:|---:|---:|
| 0 | 549 / 21042 / 12655 | 1.60% | F0 | lambda_2 | F5 | combined (mean+std; zscore) | None | 2.0 | 0.5 |
| 1 | 533 / 20227 / 12379 | 1.61% | F0 | lambda_2 | F5 | combined (mean+std; zscore) | None | 2.0 | None |
| 2 | 566 / 21800 / 13169 | 1.59% | F0 | lambda_2 | F5 | combined (mean+std; zscore) | None | 2.0 | None |
| 3 | 473 / 20265 / 12269 | 1.43% | csf_0.05 | lambda_2 | F3 | combined (std; none) | 0.05 | 2.0 | 0.6 |
| 4 | 455 / 19586 / 11817 | 1.43% | F0 | lambda_2 | F4 | combined (mean+std; none) | None | 2.0 | None |

## Effects and trade-offs

All candidates used their reference fold and subject's exact F0 supervised sample count.

| Family | Highest descriptive outer mean | Delta Macro-F1 vs reference | Delta CSF F1 | CSF precision / recall |
|---|---|---:|---:|---:|
| Sampling | F0 | +0.0000 | +0.0000 | 0.4181 / 0.5262 |
| Axis scaling | lambda_2 | +0.0150 | +0.0409 | 0.4932 / 0.5197 |
| Feature fusion | F4 | +0.0259 | +0.0238 | 0.4733 / 0.5679 |
| Optional rejection | selected | +0.0000 | +0.0000 | 0.4868 / 0.5998 |

These comparisons summarize the prespecified sweeps. The outer means did not set any fold's configuration. Rejection rows are relative to the no-rejection V3 core in this table.

The 15% CSF target increased mean CSF recall from 0.5262 to 0.8568, while precision fell from 0.4181 to 0.2064. Each tested target lowered Macro-F1 relative to F0. Threshold 0.8 reduced Other FP to 4.8128%, but CSF recall fell to 0.3241 and Macro-F1 to 0.5211.

## Distance and resource diagnostics

| Condition | Spatial share of expected squared distance | Active feature buffer MiB | Prediction seconds / volume |
|---|---:|---:|---:|
| lambda_0 | 0.00% | 9.07 | 2.31 |
| lambda_0.25 | 15.79% | 9.07 | 7.69 |
| lambda_0.5 | 42.86% | 9.07 | 8.23 |
| F0 | 75.00% | 9.07 | 8.62 |
| lambda_2 | 92.31% | 9.07 | 7.99 |
| F4 | 50.00% | 13.60 | 19.51 |
| F5 | 50.00% | 13.60 | 22.47 |
| selected | 81.14% | 13.17 | 17.12 |

## Controlled noise experiment

| Method | 0% | 3% | 5% | 0% to 5% drop |
|---|---:|---:|---:|---:|
| F0 | 0.5784 | 0.5737 | 0.5667 | +0.0117 |
| selected | 0.6128 | 0.6089 | 0.6015 | +0.0113 |
| selected_reject | 0.6126 | 0.6085 | 0.6012 | +0.0113 |
| dummy | 0.1941 | 0.1941 | 0.1941 | +0.0000 |

![Noise comparison](../results/v3/full/667641b258c8/figures/noise.png)

The optional rejection scores appear in the table. The chart focuses on the core model, V2 and the majority reference.

## Interpretation and reproducibility

Paired intervals resample subjects with replacement. Shared training folds and exploratory reuse of the V2 cohort limit inference. A favorable point estimate does not establish a generalizable improvement. For independent comparison, V3 would need another cohort.

Higher CSF sampling can change class priors and trade precision for recall. Spatial channels can improve locality but do not align anatomy. Added channels may dilute useful distances. These mechanisms motivate the design; they are not identified as causal by the observed F1 differences.

The tables report realized counts, per-tissue precision and recall, missed tissue rate, mean timing and actual feature buffer bytes. Bank preparation can be shared across candidates. Timings depend on fold-level parallelism. Buffer bytes do not include process overhead.

The local GT–V2–V3 figure uses subject 100_23, native axis 1, slice 31, and the same discrete palette. The figure and label arrays stay in the local experiment directory under the IBSR terms.

[manifest.json](../results/v3/full/667641b258c8/manifest.json) · [acceptance.json](../results/v3/full/667641b258c8/acceptance.json) · [per_subject.csv](../results/v3/full/667641b258c8/per_subject.csv) · [summary.csv](../results/v3/full/667641b258c8/summary.csv) · [paired.csv](../results/v3/full/667641b258c8/paired.csv) · [selected_subject_deltas.csv](../results/v3/full/667641b258c8/selected_subject_deltas.csv) · [training_samples.csv](../results/v3/full/667641b258c8/training_samples.csv)
