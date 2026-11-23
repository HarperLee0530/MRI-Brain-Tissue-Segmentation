# V4.1 recall-protection results

Formal run **f605e4f4f142** verified all 180 rows for the five frozen folds, for R0 (original V3), R1 (original V4 G3) and R2 (conservative threshold). Existing predictions were reused wherever possible. The run made 36 necessary threshold-only predictions and fitted zero models.

| Group | Macro-F1 | CSF F1 | GM F1 | WM F1 | Other FP rate | CSF recall | GM recall | WM recall | Tissue detection recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | 0.6128 | 0.5042 | 0.6371 | 0.6972 | 5.8686% | 59.9822% | 85.0954% | 72.1382% | 98.0330% |
| R1 | 0.6605 | 0.5470 | 0.7166 | 0.7180 | 2.5126% | 57.0360% | 82.1424% | 71.9126% | 95.7984% |
| R2 | 0.6457 | 0.5347 | 0.6910 | 0.7114 | 3.8118% | 58.7077% | 83.5346% | 72.0423% | 96.8577% |

Conservative selection improved all four recalls relative to V4, at a cost in precision and Macro-F1.
The mean outer loss was within the original 2-point tolerance for all four recall measures.

| Fold | V4 threshold | V4.1 threshold | Old max rejected votes | New max rejected votes | Inner Macro-F1 gain vs Disabled |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.15 | Disabled | 0 | -1 | +0.0000 |
| 1 | Disabled | Disabled | -1 | -1 | +0.0000 |
| 2 | 0.25 | 0.15 | 1 | 0 | +0.0443 |
| 3 | 0.50 | 0.35 | 10 | 7 | +0.0927 |
| 4 | 0.35 | 0.25 | 7 | 5 | +0.0466 |

The same model, scaler and neighbor count were used within each enabled fold. A rejected-boundary value of −1 means Disabled. All thresholds and rejection reasons, including equivalent thresholds, are listed in conservative_selection.json.

| Contrast | Mean Macro-F1 change | Paired SD | Descriptive 95% bootstrap | Improved / declined / unchanged subjects |
|---|---:|---:|---|---|
| R2 − R0 | +0.0329 | 0.0542 | [+0.0109, +0.0569] | 9 / 3 / 8 |
| R2 − R1 | -0.0148 | 0.0342 | [-0.0308, -0.0016] | 5 / 11 / 4 |

## Tissue protection and rejection composition

| Metric | Recall change R2−R1 | Recall loss R0−R2 | Within 2 points on outer mean |
|---|---:|---:|---|
| CSF_recall | +1.672 pp | +1.275 pp | Yes |
| GM_recall | +1.392 pp | +1.561 pp | Yes |
| WM_recall | +0.130 pp | +0.096 pp | Yes |
| tissue_recall | +1.059 pp | +1.175 pp | Yes |

Outer subject-level losses above five points in R2: **2 subjects**. Cases: 4_8/GM_recall (13.12 pp), 8_4/CSF_recall (11.76 pp), 8_4/GM_recall (10.36 pp), 4_8/tissue_recall (9.52 pp), 4_8/CSF_recall (7.61 pp), 8_4/tissue_recall (7.24 pp).

| Group | Correctly rejected Other | Rejected CSF | Rejected GM | Rejected WM | In-mask Other recall | In-mask Tissue recall |
|---|---:|---:|---:|---:|---:|---:|
| R0 | 0 | 0 | 0 | 0 | 0.00% | 100.00% |
| R1 | 2,462,578 | 9,430 | 131,670 | 15,126 | 48.91% | 97.68% |
| R2 | 1,509,359 | 5,593 | 67,554 | 7,094 | 32.67% | 98.77% |

Relative to R1, R2 avoided rejecting **75,985** true tissue voxels while correctly rejecting **953,219 fewer** Other voxels. Other FP increased +1.299 percentage points. Tissue recall counts any predicted tissue on true tissue; class recall requires the exact label.

## Why the original mean constraint did not transfer

| Recall | R1 inner mean / worst | R1 outer mean / worst | R2 inner mean / worst | R2 outer mean / worst |
|---|---|---|---|---|
| CSF_recall | 1.21 / 4.07 pp | 2.95 / 21.74 pp | 0.20 / 1.71 pp | 1.27 / 11.76 pp |
| GM_recall | 1.20 / 3.74 pp | 2.95 / 20.43 pp | 0.31 / 1.57 pp | 1.56 / 13.12 pp |
| WM_recall | 0.11 / 1.38 pp | 0.23 / 1.63 pp | 0.05 / 0.64 pp | 0.10 / 0.70 pp |
| tissue_recall | 0.90 / 3.28 pp | 2.23 / 15.46 pp | 0.25 / 1.45 pp | 1.18 / 9.52 pp |

The original V4 rule constrained the four-person validation mean in each fold, so a large individual loss could be masked by smaller losses for the remaining subjects. The V4 tissue proxy was selected and fitted inside its gate-training population. The final frozen V3 tissue model and the final gate used a different fitting population. Their disagreement and the new held-out subjects could change which correct predictions are rejected.

The observed disabled-proxy / frozen-V3 recall means were CSF_recall: 0.5898 / 0.5998; GM_recall: 0.8503 / 0.8510; WM_recall: 0.6842 / 0.7214; tissue_recall: 0.9797 / 0.9803. Different subjects and model fits both change these averages. This comparison does not isolate a causal effect.

## Noise robustness

| Noise | Condition | Macro-F1 | CSF F1 | CSF recall | Tissue recall | Other FP rate |
|---:|---|---:|---:|---:|---:|---:|
| 0% | R0 | 0.6128 | 0.5042 | 59.9822% | 98.0330% | 5.8686% |
| 0% | R1 | 0.6605 | 0.5470 | 57.0360% | 95.7984% | 2.5126% |
| 0% | R2 | 0.6457 | 0.5347 | 58.7077% | 96.8577% | 3.8118% |
| 3% | R0 | 0.6089 | 0.5025 | 60.1255% | 98.0330% | 5.8686% |
| 3% | R1 | 0.6556 | 0.5439 | 57.0342% | 95.7818% | 2.5289% |
| 3% | R2 | 0.6411 | 0.5321 | 58.8317% | 96.8579% | 3.8225% |
| 5% | R0 | 0.6015 | 0.5002 | 60.3354% | 98.0330% | 5.8686% |
| 5% | R1 | 0.6468 | 0.5397 | 57.1806% | 95.7429% | 2.5516% |
| 5% | R2 | 0.6327 | 0.5282 | 58.9995% | 96.8519% | 3.8378% |

## Conclusion and limits

Conservative selection improved all four recalls relative to V4, at a cost in precision and Macro-F1. The mean outer loss was within the original 2-point tolerance for all four recall measures.
The gate uses one discrete vote threshold. With k=5, thresholds 0.25 and 0.35 are the same outcome and 0.15 already rejects only zero votes. There is no intermediate active rule between that boundary and disabling the gate. V4.1 uses this coarse trade-off without expanding the search.
The same 20 subjects motivated several iterations. Bootstrap intervals are descriptive and do not establish performance on new subjects or clinical scanners. The synthetic noise protocol used the original clean mask and range.

[manifest.json](../results/v4_1/full/f605e4f4f142/manifest.json) · [acceptance.json](../results/v4_1/full/f605e4f4f142/acceptance.json) · [original_selection_replay.json](../results/v4_1/full/f605e4f4f142/original_selection_replay.json) · [conservative_selection.json](../results/v4_1/full/f605e4f4f142/conservative_selection.json) · [per_subject.csv](../results/v4_1/full/f605e4f4f142/per_subject.csv) · [recall_guardrail_analysis.csv](../results/v4_1/full/f605e4f4f142/recall_guardrail_analysis.csv) · [paired.csv](../results/v4_1/full/f605e4f4f142/paired.csv) · [rejection_breakdown.csv](../results/v4_1/full/f605e4f4f142/rejection_breakdown.csv) · [noise_results.csv](../results/v4_1/full/f605e4f4f142/noise_results.csv)

![Noise results](../results/v4_1/full/f605e4f4f142/figures/noise.png)
