# Brain MRI Tissue Segmentation: A Comparative Study of K-Means and KNN

This COMP4043 Data Mining project uses handcrafted features and traditional machine learning to segment cerebrospinal fluid (CSF), gray matter (GM), and white matter (WM) in the IBSR 20Normals T1 dataset. It compares supervised KNN with K-Means clustering mapped to tissues using training labels.

## Research questions

How do K-Means and KNN compare? What do smoothing and local statistics contribute? How sensitive is performance to synthetic Gaussian noise? Can relative spatial features and training-only model selection improve tissue F1?

## Method

IBSR images → alignment verification → MRI candidate mask → preprocessing and features → K-Means or KNN → whole-volume evaluation → ablation and noise analysis.

The study uses subject-level five-fold cross-validation. Model and parameter selection use inner validation on training subjects. The original A/B/C/D comparisons retain their definitions.

| Condition | Features |
|---|---|
| A | Raw intensity |
| B | Gaussian-smoothed intensity |
| C | Raw intensity and local standard deviation |
| D | Smoothed intensity and local standard deviation |

| Area | V1 | V2 |
|---|---|---|
| Evaluation | Tissue-only metrics | Full-volume 4×4 confusion matrix; Other-to-tissue errors count as false positives |
| Preprocessing | Original MRI processing | Subject-wise Z-score and robust normalization experiments |
| Features | Intensity and local standard deviation | Relative physical coordinates, local mean, gradient and spacing-aware standard deviation |
| KNN | Uniform voting | Distance weighting and nested method selection |
| Error analysis | Tissue confusion | Other false positives, CSF errors, mask and sampling audits |
| Reporting | Baseline segmentation figures | Consistent palette and subject-level paired comparisons |

## Formal results

V1 historical run: `db7ef88cac23`. V2 formal run: `36f4c55febf9`. Values are means over 20 equally weighted subjects under zero synthetic noise.

| Algorithm | V1 historical tissue-only | V1 predictions rescored | V2 same-budget baseline | V2 nested-selected |
|---|---:|---:|---:|---:|
| KMeans | 0.4697 | 0.3841 | 0.3856 | 0.4390 |
| KNN | 0.6020 | 0.4625 | 0.4519 | 0.5784 |

The corrected Macro-F1 averages three tissue F1 values computed from the full 4×4 confusion matrix. The historical tissue-only scores use a different denominator. V1 uses a nominal 12,000 training samples per subject and V2 uses 3,000, so the V2 baseline is the appropriate comparator for feature gains.

| KNN metric | V2 baseline | V2 nested-selected |
|---|---:|---:|
| CSF F1 | 0.1545 | 0.4478 |
| GM F1 | 0.6051 | 0.6422 |
| WM F1 | 0.5962 | 0.6450 |
| Macro-F1 | 0.4519 | 0.5784 |

The nested-selected KNN improved corrected Macro-F1 by **0.1264 (28.0% relative)** over the V2 baseline. CSF F1 increased by **0.2934**. These are tissue F1 scores averaged over subjects.

- Relative coordinates were the strongest individual KNN enhancement, reaching **0.5369**. Local mean plus standard deviation reached **0.5016**.
- Four folds selected spatial coordinates plus normalization and one selected spatial coordinates alone. This estimates the performance of the selection rule across folds. The effect of either feature in the combination is not isolated by that result.
- The selected KNN scored **0.5784**, **0.5737** and **0.5667** at 0%, 3% and 5% Gaussian noise, respectively, under the controlled protocol.
- Standalone Z-score and balanced sampling lowered KNN Macro-F1. Explicit Other classification reduced background false positives and lowered tissue Macro-F1.

![Formal KNN and K-Means noise ablation](results/v2/experiments/full/36f4c55febf9/figures/layers_noise.png)

[Independent ablation plot](results/v2/experiments/full/36f4c55febf9/figures/singles_macro_f1.png) · [Selected tissue F1 plot](results/v2/experiments/full/36f4c55febf9/figures/selected_tissue_f1.png) · [V1 historical results](reports/FINAL_RESULTS.md) · [V2 verified results](reports/V2_RESULTS.md) · [Methodology](reports/V2_METHODOLOGY.md) · [Changelog](reports/V2_CHANGELOG.md)

The formal V2 run contains 420 independent ablation records, 480 A/B/C/D noise records and 120 nested-selection records. The saved acceptance log reports 30 passing tests. The repository retains aggregate plots; subject images, tissue label maps and prediction slices require IBSR permission for publication. Locally generated segmentation figures use Other `#000000`, CSF `#4FC3F7`, GM `#F5B7B1`, and WM `#F7DC6F`.

## V3: course-aligned experiments

V3 examines exact-budget CSF-aware sampling, scaling the coordinate axes after standardization, and combining spatial and local intensity features. It retains historical K-Means and A/B/C/D controls and adds a training-majority reference inside the same MRI mask.

| Clean condition | CSF F1 | GM F1 | WM F1 | Macro-F1 | Other FP |
|---|---:|---:|---:|---:|---:|
| Frozen V2 selected KNN | 0.4478 | 0.6422 | 0.6450 | 0.5784 | 5.8686% |
| V3 nested-selected core KNN | 0.5042 | 0.6371 | 0.6972 | 0.6128 | 5.8686% |
| V3 with optional nested rejection | 0.5105 | 0.6354 | 0.6918 | 0.6126 | 5.8025% |
| Training majority | 0.0000 | 0.5823 | 0.0000 | 0.1941 | 5.8686% |

The paired core change in Macro-F1 was **+0.0345**, with a descriptive 95% bootstrap interval of [+0.0128, +0.0540]. The fold-specific F0 models exactly reproduced the saved V2 confusion matrices. Other false positives remain fixed for the three-class core because it uses the same mask. The optional threshold can reduce them, with trade-offs reported per tissue.

The selection rule uses training-only inner validation. Outer comparisons describe the preset candidates. V3 was motivated by V2 results on the same cohort, so independent validation is still needed.

[V3 results](reports/V3_RESULTS.md) ? [Course slide mapping](reports/V3_LECTURE_ALIGNMENT.md) ? [Protocol and reproduction](reports/V3_METHODOLOGY.md) ? [Changelog](reports/V3_CHANGELOG.md)

## V4: tested binary tissue gate

V4 tests whether a supervised binary KNN can reject in-mask Other voxels while preserving tissue recall. All outer comparisons reuse the frozen V3 predictions. The gate uses local appearance, with relative XYZ in G2. Recall constraints and gate settings are evaluated on training-only held-out subjects.

| Condition | Macro-F1 | CSF F1 | GM F1 | WM F1 | Other FP |
|---|---:|---:|---:|---:|---:|
| V3 frozen core | 0.6128 | 0.5042 | 0.6371 | 0.6972 | 5.8686% |
| V4 appearance gate | 0.6139 | 0.4907 | 0.6489 | 0.7020 | 5.2081% |
| V4 appearance + spatial gate | 0.6708 | 0.5509 | 0.7352 | 0.7264 | 1.9386% |
| V4 inner-selected rule | 0.6605 | 0.5470 | 0.7166 | 0.7180 | 2.5126% |

G3 enabled a gate in 4/5 folds. The inner-selected gate improved mean Macro-F1 on these subjects. The paired mean change was **+0.0477** with a descriptive 95% bootstrap interval [+0.0176, +0.0777]. The repeated use of IBSR 20 motivates independent validation.

[V4 results](reports/V4_RESULTS.md) ? [Methodology](reports/V4_METHODOLOGY.md) ? [COMP4043 alignment](reports/V4_LECTURE_ALIGNMENT.md) ? [Changelog](reports/V4_CHANGELOG.md)

## Reproduce the study

The repository preserves the checksum-verified pre-V2 source snapshot at `v1.0` and the V2 publication at `v2.0`. For environment setup, authorized dataset preparation and experiment commands, see the [reproduction guide](README_RUN.md). The [V2 run manifest](results/v2/experiments/full/36f4c55febf9/manifest.json), [formal acceptance record](results/v2/experiments/full/36f4c55febf9/final_acceptance.json) and [per-subject results](results/v2/experiments/full/36f4c55febf9/tables/per_subject.csv) support score and split auditing.

```text
src/             data handling, models, evaluation and V2 experiments
configs/         registered settings and feature candidates
tests/           regression and dataset checks
data/metadata/   checksum and alignment evidence
results/         selected manifests, metrics, plots and verification evidence
reports/         experiment analysis and reporting utilities
```

## Limitations and acknowledgment

The dataset has 20 subjects and uses handcrafted features. CSF remains difficult, and Other-class false positives persist. Consistent orientation does not guarantee anatomical correspondence between subjects. Synthetic noise on an MRI with a fixed clean-image mask differs from clinical acquisition variability. These results do not establish clinical performance.

The 20 normal MR brain data sets and their manual segmentations were provided by the Center for Morphometric Analysis at Massachusetts General Hospital and are available at http://www.cma.mgh.harvard.edu/ibsr/. See the [official IBSR 20Normals download listing](https://www.nitrc.org/frs/?group_id=48) and the accompanying README for research-use terms, participation and publication permissions.
# V5 candidate mask refinement

V5 tests whether a more selective MRI-only mask can reduce Other contamination
without sacrificing tissue coverage. All five inner validations retained M0.
The clean full-volume Macro-F1 was 0.6128 for the tissue KNN and 0.6605 with the
frozen V4 gate. Both equal the matched historical baselines.

See [V5 results and reproduction](reports/V5_RESULTS.md) and the
[mask audit](reports/V5_MASK_AUDIT.md).

# V5.1 decoupled mask refinement

The 20-subject mask study selected 2 mm closing with slice filling (M5) in
four folds and 2 mm closing without slice filling (M8) in one fold.
The complete five-fold evaluation raised mean gated Macro-F1 from 0.6605 to
0.6638 while mean CSF recall fell by 2.01 percentage points.
See [V5.1 results](reports/V5_1_RESULTS.md) and
[reproduction commands](reports/V5_1_METHODOLOGY.md).

