# V4 methodology

## Research question

Can a supervised binary KNN distinguish tissue from Other inside the existing MRI mask while preserving tissue recall and improving corrected three-tissue Macro-F1?

The original candidate mask covers 98.03% of the released tissue. V3 predicted tissue for every in-mask voxel, including unannotated or non-target structures in Other. The diagnosis found 30.15% mean mask contamination, and approximately 55% of Other false positives lay more than 5 mm from the mask exterior. The truth-assisted 0.7396 Other-only counterfactual and 0.9943 mask oracle are diagnostic quantities.

## Frozen outer reference and three comparisons

All outer test predictions start from the original V3 saved core prediction. The same mask and the same full MRI evaluation volume apply to all groups. G0 is the original prediction. G1 uses gray, physical local mean and Std. G2 adds the original V3 relative XYZ with fixed post-standardization scale 1. G3 chooses G0, G1 or G2 only on inner validation. An enabled gate can replace a prediction with Other. It cannot change one tissue prediction into another.

The feature bank is reused from V3, including the reflected physical neighborhood and fixed clean-MRI mask. Both gate groups adopt the same Z-score intensity transformation computed from the observed image within that mask, then their own training-fitted StandardScaler. Candidate small KNNs use uniform voting and Euclidean distance. For exact zero-distance matches each neighbor counts equally, as in any other uniform vote. The sorted nearest 21 labels provide consistent prefixes for k=5, 11, 21, including ties handled by the fitted KD-tree. The tissue vote fraction is an uncalibrated score. Reject below the threshold, accept equality. Tested thresholds are 0.15, 0.25, 0.35 and 0.50. The code handles an empty query mask as zero votes and fails clearly if a training class is absent.

For every matching policy and fold, both feature groups receive the exact same training voxel positions. Candidate policies are natural random sampling and nearly balanced binary class strata without replacement, each with up to 2,000 in-mask voxels per training subject. Balanced sampling reallocates a shortage to the available class. A locked seed and subject ID determine samples. Each candidate uses the same supervised budget, while the independently selected final G1 and G2 can have different class mixtures and k or thresholds.

## Three-stage subject isolation

1. Keep the archived outer five folds. Inside the 16 outer-training subjects, hold out four for gate validation. Fit neither component on these four subjects.
2. Inside the remaining 12, hold out three for training-only tissue recipe selection using the existing V3 core candidate rule, with a predeclared Z-score spatial anchor in place of the fold's archived V2-derived anchor. This avoids carrying a previously selected recipe into evaluation on the same subjects. Refit the resulting tissue proxy on those 12, and fit all candidate binary gates on the same 12. The proxy retains V3 features, sample rules and k but may select a different recipe because it is trained on fewer subjects. Smoke uses a fixed proxy in its tiny split.
3. Select gate settings using only the four gate-validation subjects. Use subject mean corrected Macro-F1 and exact-class CSF, GM, WM recall plus overall tissue detection recall. A trial must improve mean Macro-F1 strictly and cannot lose more than 0.02 in any of the four mean recalls relative to that fold's proxy. The group ablation uses the best eligible trial if available, otherwise the best active trial is measured descriptively. The G3 choice defaults to disabled if neither group qualifies. Ties keep the first prespecified candidate. Every rejected trial has recorded reasons.
4. Refit binary gates on all outer training subjects. Reuse the already fitted V3 outer model through its unchanged predictions. Both five-fold aggregate means and subject-level changes are reported. Inner recall limits are selection conditions and cannot guarantee individual test recall.

The V3 scientific fingerprint is checked against original authorized data before running. Archive hashes cover V3 folds, predictions and model binaries. Local checkpoints write atomically after compatible predictions are saved. Acceptance verifies G0 identity, fits and partitions, inner decision replay, budget comparability and full-volume recomputation of saved predictions.

## Metrics and reproducibility

Corrected Macro-F1 uses the V3 4×4 definition. Tissue-specific recall requires the correct tissue. Overall tissue detection recall counts any nonzero prediction on true tissue. In-mask gate recalls report tissue retention and correctly rejected Other separately. Noisy G3 uses the same fitted gate and decision as clean. The observed noisy feature transforms use the original V3 noise definition, mask and reference. Statistic intervals are descriptive paired subject bootstrap intervals on the reused cohort.

From the branch root, with the verified original data project and the machine's existing V3 artifacts available:

```powershell
$project = "C:\path\to\MRI_Brain_Tissue_Segmentation2.0"
$python = Join-Path $project ".venv\Scripts\python.exe"
& $python -B -m v4.run --data-project $project --mode smoke --jobs 2
& $python -B -m v4.run --data-project $project --mode full --jobs 5
$run = (Get-Content results/v4/LATEST_FULL.txt -Raw).Trim()
& $python -B -m v4.report $run --data-project $project
```

The data source stays local. V3 smoke and full archive predictions must be retained in the Git checkout to run the experiment. Formal V4 requires a passing same-protocol smoke test. No full V3 outer refits are performed. Published result evidence can be reviewed without IBSR images and model binaries.

