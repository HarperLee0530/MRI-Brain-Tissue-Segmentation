# V4 research recommendations

These are proposed tests, with no V4 model fitted during this diagnosis.

## 1. Binary tissue gate with CSF safeguards

Perfect Other-only correction adds +0.1267 Macro-F1. A gate is supervised KNN (Lecture 04 P32–34) with a task-specific two-stage decision rule. Use original mask, frozen tissue model, whole-volume evaluation and matched sample/query budgets. Fit one compact binary KNN per fold from separately sampled tissue and Other on the training subjects. Compare appearance alone and appearance plus relative XYZ at a single prespecified scale, with the gate disabled as control. Make no outer choices. Keep tissue/CSF recall as an inner guardrail because low precision gains can be offset by tissue omissions. This requires one extra lightweight fit per candidate and KNN neighbor queries, not a new MRI pipeline.

## 2. Conditional spatial contribution

Spatial λ2 gives +0.1205 over λ0 on the fixed V3 feature sets; strict Mean+Std tests also expose harmful voxels. If the first experiment clarifies the frequent Other errors, use the disagreement analysis to design a small rule based on training-only observable signals such as relative neighbor agreement. Compare fixed λ0, fixed λ2, and one prespecified rule with the same samples, preprocessing and split. Two frozen indices per fold are enough for a first evaluation. Defer any learned gate if the small rule is unstable. An adaptive rule extends attribute axis scaling in Lecture 04 P32–34.

For both experiments, lock candidate lists before evaluation, preserve a baseline, and disclose reuse of the IBSR 20. The identified worst subjects are for auditing only. Evaluate generalization on another cohort when possible.

## Reproduce this diagnostic

From the diagnosis branch with the original authorized data project and locally retained V2/V3 outputs:

```powershell
$project = "C:\path\to\MRI_Brain_Tissue_Segmentation2.0"
$python = Join-Path $project ".venv\Scripts\python.exe"
& $python -B -m pytest -q -p no:cacheprovider tests/test_bottleneck.py
& $python -B -m diagnostics.bottleneck --data-project $project --jobs 5
& $python -B -m diagnostics.report --data-project $project
```

Retain the original V3 selected joblib/NPZ files in the V3 checkout and original V2 selected NPY files in the original data project. Diagnostic spatial checkpoint JSON files support a resumed run. For a fresh reproduction use an empty diagnostic output directory. No IBSR image, label array or model binary is included in publication.
