# V4.1 conservative recall-constrained selection

V4.1 studies a single decision threshold over a frozen binary KNN. R0 is the V3 core predictor. R1 is the original V4 G3 predictor. R2 applies conservative threshold selection to the exact same V4 gate, scaler, training examples, fold, sampling policy, k and feature channels. The tissue KNN and candidate mask are frozen. The gate can only replace a tissue prediction with Other.

## Archived selection and no test feedback

The replay loads the original V4 inner subjects, each candidate's metrics and disabled baseline. It recalculates the subject means and reproduces the original global selection, including full group, sampling, k and threshold. Any mismatch stops the run. An already disabled fold stays disabled. For enabled folds, threshold candidates are the original 0.15, 0.25, 0.35 and 0.50 plus Disabled.

R2 is chosen before loading outer predictions or outcome scores. Select by the highest strictly positive mean corrected Macro-F1 gain over Disabled after both protections:

- Mean recall loss on the same inner subjects is at most 0.01 for each of CSF, GM, WM and overall tissue detection.
- No inner subject may lose more than 0.05 in any of those four recalls.
- If any subject lacks the ground-truth denominator for a protected recall, the affected loss is recorded as undefined. A candidate with any undefined protected measure is ineligible. The original validation-label presence is checked using the native verified labels. This only establishes denominators. It does not recalculate inner predictions, add training samples or inform outer decisions.
- If no threshold qualifies, keep Disabled. Exact objective ties prefer the smaller effective rejection boundary.

The gate score is the uncalibrated fraction of KNN neighbors voting Tissue. Rejection is strictly below the threshold. Equivalence is derived from attainable counts 0 through k and also checked against archived per-subject validation results. A threshold at an effective boundary already represented by an equivalent threshold is evaluated once. If the original threshold is equivalent, its spelling is kept for that option.

## Formal scoring and uncertainty

All three groups use the same archival subject-level folds, 4×4 full-volume confusion matrix, definition of corrected three-tissue Macro-F1 and seeded 0%, 3% and 5% noise. Always reuse R0 and R1. An unchanged or disabled R2 also reuses the corresponding archive. A changed enabled R2 re-runs neighbor queries using the saved V4 model, without fitting. For those cases, its reconstructed old threshold must reproduce R1 voxel for voxel before applying the new threshold. The runner verifies archive hashes and rescoring against the stored matrices. Artifacts are checkpointed per subject and noise level. Newly inferred prediction arrays stay local.

Paired summaries use the subject as the resampling unit. The original inner loss, worst inner subject loss and observed outer loss are separated in the guardrail analysis. The V4 proxy and final models were fitted on different training populations. Guardrail transfer also depends on variation across validation and test subjects. A comparison of stage outcomes identifies neither factor as the sole cause. This cohort was used to design V4.1 after seeing V4 results. Mean and worst-case losses on these 20 subjects are descriptive, with no independent generalization or safety guarantee.

## COMP4043 mapping

| Lecture concept | Kept in V4.1 | Research extension |
|---|---|---|
| Lecture 03: sampling, normalization and feature creation | Frozen V4 sampling, scaler and constructed features | None of the preprocessing changes |
| Lecture 04: KNN, Euclidean distance and uniform voting | Frozen nearest neighbors and vote fractions | Select one rejection threshold with paired mean and worst-subject recall limits |
| Lecture 04: decisions and evaluation | Fixed predictions and a full-volume confusion matrix | Evaluate whether abstention preserves recall at the cost of higher Other false positives |

The recall-constrained threshold rule is an application of the taught concepts.

## Reproduction

Run from the V4.1 branch with the original authorized data project and the local V3/V4 predictions and V4 model binaries retained in the checkout. Published tables can be audited without those arrays. The local artifacts are needed to run inference and voxelwise validation.

```powershell
$project = "C:\path\to\MRI_Brain_Tissue_Segmentation2.0"
$python = Join-Path $project ".venv\Scripts\python.exe"
& $python -B -m v4_1.run --data-project $project --mode replay
& $python -B -m v4_1.run --data-project $project --mode smoke
& $python -B -m v4_1.run --data-project $project --mode full
$run = (Get-Content results/v4_1/LATEST_FULL.txt -Raw).Trim()
& $python -B -m v4_1.report $run
```
