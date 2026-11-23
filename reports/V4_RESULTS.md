# V4 binary tissue gate results

Formal run **938375f4829c** evaluated 20 subjects in the five archived V3 folds. Every G0 prediction reuses the archive and reproduces its complete 4×4 confusion matrix. G1/G2 are separately tuned active ablations, and G3 can keep the gate disabled.

| Zero noise | Macro-F1 (mean ± SD) | CSF F1 | GM F1 | WM F1 | Other FP | CSF recall | Overall tissue detection recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| G0 | 0.6128 ± 0.1048 | 0.5042 | 0.6371 | 0.6972 | 5.8686% | 0.5998 | 0.9803 |
| G1 | 0.6139 ± 0.0912 | 0.4907 | 0.6489 | 0.7020 | 5.2081% | 0.5240 | 0.9712 |
| G2 | 0.6708 ± 0.0740 | 0.5509 | 0.7352 | 0.7264 | 1.9386% | 0.5679 | 0.9571 |
| G3 | 0.6605 ± 0.0785 | 0.5470 | 0.7166 | 0.7180 | 2.5126% | 0.5704 | 0.9580 |

V4 G3 **increased** relative to G0 by **+0.0477** Macro-F1 (paired SD 0.0700, descriptive subject bootstrap 95% interval [+0.0176, +0.0777]). CSF recall changed by -2.946 percentage points and Other FP by -3.356 points. The average improved on this cohort, but the result needs independent replication.

## Prespecified selection

G3 enabled a gate in **4/5 folds**. A gate needed strictly better inner Macro-F1 and no mean recall drop above 0.02 per tissue or for overall tissue detection. Inner tissue configurations were selected and fitted without the gate-validation subjects.

| Fold | Proxy Macro-F1 without gate | G1 / G2 (sampling, k, threshold) | Eligible trials | G3 decision | Inner G3 gain |
|---:|---:|---|---:|---|---:|
| 0 | 0.6853 | G1 natural, k=11, t=0.15 / G2 natural, k=5, t=0.15 | 3/48 | G2 natural, k=5, t=0.15 | +0.0185 |
| 1 | 0.5743 | G1 natural, k=21, t=0.15 / G2 natural, k=11, t=0.25 | 0/48 | Disabled | +0.0000 |
| 2 | 0.6683 | G1 natural, k=21, t=0.15 / G2 natural, k=5, t=0.25 | 9/48 | G2 natural, k=5, t=0.25 | +0.0624 |
| 3 | 0.4995 | G1 natural, k=21, t=0.15 / G2 natural, k=21, t=0.50 | 12/48 | G2 natural, k=21, t=0.50 | +0.1030 |
| 4 | 0.6265 | G1 natural, k=21, t=0.15 / G2 natural, k=21, t=0.35 | 7/48 | G2 natural, k=21, t=0.35 | +0.0554 |

The fixed sample budget and common acquisition rule apply to every matched training candidate. G1 and G2 can choose different hyperparameters through inner validation. Their outer comparison therefore reflects separately tuned pipelines. Spatial-only paired inner contrasts can be recovered from the matched sampling/k/threshold rows in matched_inner_space_delta.csv. Ineligible active settings remain descriptive ablations and cannot win G3.

## What the gate rejected

| Group | Total | Correct Other | True CSF | True GM | True WM | In-mask Tissue recall | In-mask Other recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| G0 | 0 | 0 | 0 | 0 | 0 | 100.00% | 0.00% |
| G1 | 551,629 | 486,147 | 16,438 | 34,829 | 14,215 | 99.06% | 15.37% |
| G2 | 3,049,763 | 2,886,768 | 9,770 | 137,886 | 15,339 | 97.58% | 59.33% |
| G3 | 2,618,804 | 2,462,578 | 9,430 | 131,670 | 15,126 | 97.68% | 48.91% |

On outer subjects, CSF precision changed by +10.607 percentage points and overall tissue detection recall by -2.235 points. The outer mean recall loss exceeded the inner 2-point tolerance for CSF recall and overall tissue detection recall. The tolerance governed inner selection only. An outer breach is evidence of a trade-off, and was retained without retuning. The F1 comparison and recall protection answer different questions.

The overall tissue recall in the main table counts a true tissue marked as any tissue. Per-tissue recall requires its exact tissue class. Gate recall denominators contain only in-mask voxels. Rejecting a true tissue can leave its correct-class FN in place or introduce a new FN, depending on the original tissue prediction. These measures should be read together.

## Noise robustness

| Noise | Group | Macro-F1 | CSF F1 | CSF recall | Overall tissue recall | Other FP |
|---:|---|---:|---:|---:|---:|---:|
| 0% | G0 | 0.6128 | 0.5042 | 0.5998 | 0.9803 | 5.8686% |
| 0% | G3 | 0.6605 | 0.5470 | 0.5704 | 0.9580 | 2.5126% |
| 3% | G0 | 0.6089 | 0.5025 | 0.6013 | 0.9803 | 5.8686% |
| 3% | G3 | 0.6556 | 0.5439 | 0.5703 | 0.9578 | 2.5289% |
| 5% | G0 | 0.6015 | 0.5002 | 0.6034 | 0.9803 | 5.8686% |
| 5% | G3 | 0.6468 | 0.5397 | 0.5718 | 0.9574 | 2.5516% |

## Subject differences and limitations

Improved (11): 100_23 (+0.0037), 6_10 (+0.0274), 5_8 (+0.0900), 2_4 (+0.0919), 11_3 (+0.0964), 111_2 (+0.1027), 7_8 (+0.1192), 12_3 (+0.1322), 17_3 (+0.1351), 13_3 (+0.1460), 16_3 (+0.1500).
Decreased (5): 4_8 (-0.0650), 8_4 (-0.0559), 202_3 (-0.0147), 205_3 (-0.0034), 110_3 (-0.0022). Unchanged: 4.

The same IBSR cohort informed V2, V3, diagnosis and V4. Pairing quantifies variation among subjects in this run. Shared folds and repeated development limit independence and inference. Results are exploratory. Fixed clean mask/range and synthetic Gaussian noise do not represent all acquisition changes. The oracle diagnostic values use truth and are not gate performance.

The local comparison uses subject 100_23, native axis 1, slice 31. The figure and full volumes remain local under IBSR terms.

[manifest.json](../results/v4/full/938375f4829c/manifest.json) · [acceptance.json](../results/v4/full/938375f4829c/acceptance.json) · [per_subject.csv](../results/v4/full/938375f4829c/per_subject.csv) · [summary.csv](../results/v4/full/938375f4829c/summary.csv) · [paired.csv](../results/v4/full/938375f4829c/paired.csv) · [gate_selection.csv](../results/v4/full/938375f4829c/gate_selection.csv) · [matched_inner_space_delta.csv](../results/v4/full/938375f4829c/matched_inner_space_delta.csv) · [gate_rejection_breakdown.csv](../results/v4/full/938375f4829c/gate_rejection_breakdown.csv) · [training_samples.csv](../results/v4/full/938375f4829c/training_samples.csv) · [noise_results.csv](../results/v4/full/938375f4829c/noise_results.csv)

![Selected noise comparison](../results/v4/full/938375f4829c/figures/noise.png)
