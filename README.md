# MRI Brain Tissue Segmentation

COMP4043 Data Mining and Knowledge Discovery. This project asks whether
classical KNN with MRI features and a binary tissue gate can reduce non-target
false positives while retaining CSF, GM and WM.

## Final recommended model

**V4 G3 — Inner-selected Binary Tissue/Other KNN Gate**  
Formal Run ID `938375f4829c`. Full-volume Macro-F1 **0.6605**.

The model uses the original 4 mm candidate mask, V3 intensity and spatial
features with fold-selected local statistics, training-only standardization,
and Euclidean tissue KNN. An inner-selected gate can reject tissue predictions
as Other. The gate is disabled on fold 1 by the original selection policy.

## Dataset and evaluation

IBSR 20Normals provides 20 paired MRIs and manual segmentations. Fixed,
subject-level five-fold evaluation holds out each subject once. Four-class
confusion matrices include the full volume. CSF, GM and WM F1 are averaged
equally, and the reported score weights subjects equally.

| V4 G3 metric | Result |
|---|---:|
| Macro-F1 | 0.6605 |
| CSF / GM / WM F1 | 0.5470 / 0.7166 / 0.7180 |
| CSF Recall | 57.04% |
| Other false-positive rate | 2.5126% |
| Overall tissue detection recall | 95.80% |

V4 G3 improved over V3's 0.6128 by 0.0477 (11 improved, 4 tied, 5 declined).
The archived subject bootstrap interval is [0.0176, 0.0777]. V4 G2's 0.6708
is an ablation score. G3 is the configuration chosen by the inner protocol.

## Research history

| Version | Role |
|---|---|
| V1 | Algorithm selection |
| V2 | Feature engineering |
| V3 | Optimized tissue KNN baseline |
| V4 G3 | Final recommended model |
| V4.1 | Recall protection study |
| V5 | Mask ablation |
| V5.1 | Mask refinement and trade-offs |

V5.1 reached a higher observed mean Macro-F1 of 0.6638, but its 0.0033 gain
was mixed (11 improved, 9 declined; two folds improved), CSF recall fell to
55.03%, and another mask selection step was needed. V4 G3 remains the
recommended model.

## Reproduction and repository structure

- [Reproduction guide](reports/V4_REPRODUCTION_GUIDE.md) for data setup, audit, smoke and frozen-recipe refitting.
- [Reproducibility audit](reports/V4_FINAL_REPRODUCIBILITY_AUDIT.md) and [acceptance](reports/V4_FINAL_ACCEPTANCE.json).
- `v4/` contains the historical runner, gate, config and reporting. `v3/` and `src/` supply shared dependencies.
- [Formal V4 results](reports/V4_RESULTS.md), [archived run](results/v4/full/938375f4829c/), and [V5.1 results](reports/V5_1_RESULTS.md).
- `tests/` covers data, features, selection, evaluation and historical compatibility.

## Limitations

The cohort has 20 participants and informed multiple design iterations.
There is no independent external validation. Inner recall constraints are
empirical selection rules. Synthetic Gaussian perturbations do not establish
clinical robustness. Access to MRI and labels is governed by IBSR terms.
