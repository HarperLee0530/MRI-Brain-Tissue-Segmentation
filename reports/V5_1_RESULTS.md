# V5.1 results and benchmark

Run `d3a8fd14d3d9` completed the 20-subject mask study in 157.4 seconds. M0
matched the historical voxel masks and V5 subject-level metrics. All 59
tests passed, including the 52 existing tests.

| Mask | Precision | Tissue coverage | CSF coverage | GM coverage | WM coverage | Dice |
|---|---:|---:|---:|---:|---:|---:|
| M0 | 69.85% | 98.03% | 99.93% | 96.89% | 99.86% | 0.7988 |
| M5 | 71.12% | 97.75% | 99.59% | 96.44% | 99.87% | 0.8079 |
| M6 | 71.96% | 97.25% | 96.34% | 95.74% | 99.84% | 0.8128 |
| M7 | 70.89% | 97.98% | 99.89% | 96.81% | 99.86% | 0.8073 |
| M8 | 71.87% | 97.31% | 86.91% | 96.18% | 99.82% | 0.8124 |
| M9 | 72.29% | 96.57% | 73.44% | 95.39% | 99.76% | 0.8128 |

These subject-weighted descriptive means do not select configurations.
See [diagnostics](V5_1_MASK_DIAGNOSIS.md) for false-positive counts, class-specific
losses and 3D fill overlap.

| Fold | Selected | Other eligible options | Rejections |
|---:|---|---|---|
| 0 | M5 | M7 | M6/M8/M9 exceed CSF mean loss. M8/M9 exceed the individual cap; M9 also exceeds overall mean loss. |
| 1 | M5 | M7 | M6/M8/M9 exceed overall, CSF and GM mean loss and the individual cap. |
| 2 | M8 | M5, M7 | M6 exceeds GM mean loss. M9 exceeds overall, CSF and GM mean loss and the individual cap. |
| 3 | M5 | M7 | M6 exceeds GM mean loss. M8/M9 exceed CSF mean loss and the individual cap; M9 also exceeds GM mean loss. |
| 4 | M5 | M7 | M6/M8/M9 exceed CSF mean loss and the individual cap. M9 also exceeds overall and GM mean loss. |

M8 passed the fold 2 inner screen with a 0.58-point mean CSF loss and a
1.91-point worst individual tissue loss. Its whole-cohort descriptive loss
shows why inner eligibility is not a guarantee for unseen subjects.

## Fold 0 runtime benchmark

The predeclared first eligible fold used M5. Fresh training used 16 subjects,
34,875 tissue samples and 32,000 binary samples. Tissue KNN used the frozen
11-neighbor recipe. The G2 gate used the frozen 5-neighbor vote and 0.15
threshold. Four new tissue and four gate predictions processed about
3.01 million candidate voxels. Fit, inference, save and prediction re-score
took 106.9 seconds. A Windows process sample during the run recorded a
1.10 GB peak working set as of the sample time.

| Group | Macro-F1 | Other FP rate | Tissue detection recall |
|---|---:|---:|---:|
| A: M0 with V3 | 0.6030 | 8.97% | 98.84% |
| B: M5 with V3 | 0.6013 | 8.33% | 98.62% |
| C: M0 with V4 | 0.6606 | 4.09% | 98.56% |
| D: M5 with V4 | 0.6550 | 3.95% | 98.42% |

This runtime benchmark covers four outer subjects and does not determine the
overall V5.1 outcome. The new mask improved the benchmark's Other FP rate
with modest decreases in Macro-F1 and tissue detection recall. The same
checkpoint was reused after approval.

## Complete five-fold evaluation

All results below are equally weighted across subjects. B and D use the
same inner-selected mask and shared tissue predictions. C and D use the
same frozen fold-specific V4 gate policy.

| Group | Macro-F1 | Other FP rate | Tissue detection recall | CSF precision | CSF recall | CSF F1 | GM F1 | WM F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A: M0 + tissue KNN | 0.6128 | 5.87% | 98.03% | 48.68% | 59.98% | 0.5042 | 0.6371 | 0.6972 |
| B: Selected mask + tissue KNN | 0.6301 | 5.34% | 97.72% | 56.39% | 58.47% | 0.5400 | 0.6498 | 0.7005 |
| C: M0 + V4 gate | 0.6605 | 2.51% | 95.80% | 59.29% | 57.04% | 0.5470 | 0.7166 | 0.7180 |
| D: Selected mask + V4 gate | 0.6638 | 2.36% | 95.77% | 59.78% | 55.03% | 0.5450 | 0.7253 | 0.7213 |

| Fold | Mask | A | B | C | D | D−C | Seconds |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | M5 | 0.6030 | 0.6013 | 0.6606 | 0.6550 | −0.0056 | 106.9 |
| 1 | M5 | 0.6634 | 0.6845 | 0.6634 | 0.6845 | +0.0212 | 37.3 |
| 2 | M8 | 0.5123 | 0.5766 | 0.6391 | 0.6506 | +0.0115 | 89.7 |
| 3 | M5 | 0.5984 | 0.6038 | 0.6350 | 0.6292 | −0.0058 | 80.8 |
| 4 | M5 | 0.6872 | 0.6844 | 0.7046 | 0.6999 | −0.0047 | 75.0 |

Full downstream processing took 389.6 seconds including the benchmark;
the remaining four folds took 282.7 seconds. The frozen fold 1 gate was
disabled by the historical policy. Across the study, 20 tissue inferences
and 16 gate inferences ran. B improved over A by 0.0173 Macro-F1
(14 improved, 6 declined); D improved over C by 0.0033 (11 improved,
9 declined). The paired CSV includes all subject-level metrics and
error counts. The gain with the gate was smaller, with a 2.01-point CSF
recall loss and a small CSF F1 loss. The exploratory design and mixed
subject outcomes limit the case for replacing V4 as the default.

[Downstream error decomposition](V5_1_DOWNSTREAM_DIAGNOSIS.md)

[Run tables and selections](../results/v5_1/d3a8fd14d3d9/) ·
[Aggregate figures](../figures/v5_1/) · [Reproduce](V5_1_METHODOLOGY.md)
