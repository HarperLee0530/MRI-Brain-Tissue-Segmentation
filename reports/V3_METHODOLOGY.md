# V3 course-aligned protocol

**Research question.** How do training sampling, feature construction and distance scaling affect segmentation and robustness in traditional MRI classifiers?

## Frozen evidence and separation

The V3 branch starts from tag v2.0. The V1/V2 code, configurations, historical manifests and result tables retain their original bytes. V3 code and its JSON configuration live in v3/ because the V2 fingerprint covers Python files under src and YAML under configs. Results are written only beneath results/v3. V3 loads the original local data and checks the V2 scientific fingerprint. It uses the exact archived five outer splits on the 20 IBSR subjects. For each outer fold, the inner train and validation sets are recomputed using the V2 seed and subject split. The fold's F0 recipe comes from the archived V2 inner selection. All five legacy selected KNNs used k=11 and uniform voting. Tests and formal matrix checks confirm that lambda=1 leaves V2 distances and scores intact.

For train and validation, image-derived foreground masks come from the same fixed MRI-only candidate pipeline as V2. Labels inside the mask are used for sampling only on fitting subjects. Goodness on validation and outer tests is calculated from the whole volume, including outside-mask tissue misses and true Other within or outside the mask. The StandardScaler and KNN are fitted on the chosen training subjects. Every fold records its exact train, validation and test IDs and training class counts.

## Controlled hypotheses

- **Sampling.** Original uses the same nominal 3,000 candidates per training subject as V2, then discards Other. Every CSF-aware condition keeps that subject's resulting actual count. It targets 2.5%, 5%, 10% or 15% CSF without replacement. Non-CSF allocation preserves the original GM-to-WM ratio where possible. If the target exceeds available tissue, the feasible quota is used and the rest is reallocated. Original samples are retained where the quota permits, and realized counts are saved by subject and fold. A fixed seed controls sampling.
- **Spatial distance.** The training scaler standardizes feature channels. Multiplying all standardized XYZ channels by lambda in {0, 0.25, 0.5, 1, 2} changes their contribution to squared Euclidean distance by lambda squared. Lambda 0 removes spatial distance while retaining the columns and lambda 1 is the original. Expected channel contribution is estimated as two times the variance of that standardized and scaled training channel, for independent draws from the training distribution. This is a dispersion diagnostic, not an estimate of which channels determined each nearest neighbor.
- **Fusion.** F0 is the fold-specific V2 selected model. F1 uses gray and relative XYZ. F2 adds physical local mean, F3 adds physical local Std, F4 adds both, and F5 applies subject Z-score before computing the F4 intensities and local features. Channels use the same order at fit and inference. The symmetric odd box uses 1.5 mm nominal radius per axis rounded upward to voxels and reflection at array boundaries. XYZ uses each MRI mask's bounding box and physical spacing; subject coordinates imply no anatomical registration.
- **Background rejection.** After core selection, evaluate Disabled, 0.5, 0.6, 0.7 and 0.8 on that selected method's inner predictions. Vote agreement strictly below threshold is Other. At k=11 with uniform voting, the active thresholds require at least 6, 7, 8 and 9 agreeing neighbors respectively. A vote tie resolves to the smallest tissue label. The unit-tested inverse-distance implementation gives zero-distance neighbors exclusive votes when present, but V3's formal comparison uses uniform voting. Rejection is reported separately so its effect is distinguishable from the three course methods.
- **Dummy reference.** Select the majority of the original training tissue samples for each fold, predict it inside the same MRI mask and output Other outside. Archived K-Means remains the unsupervised reference and A/B/C/D retains its V2 definitions.

## Selection, robustness and outputs

Tune each family independently with F0 eligible. Choose one winner per family by mean corrected validation Macro-F1. Consider at most one joint proposal that combines the winning CSF and spatial settings on the winning feature recipe. Choose among F0, the family winners and that proposal, with ties favoring F0 or the earliest predefined candidate. Refit on all outer training subjects. After this decision, evaluate all preregistered individual conditions for descriptive ablation. No outer score determines the selection.

The corrected full-volume metric reuses the V2 4×4 implementation. Precision, recall, F1, missed tissue rate and Other false-positive rate complement the three-tissue Macro-F1. The 0%, 3% and 5% tests share the seeded field and the clean-image mask/reference range with V2. Any intensity normalization uses the observed image of that noise condition. The full acceptance stage checks every expected record and rescoring of saved final predictions against original truth. It also requires exact F0 confusion-matrix agreement with all 60 archived V2 cases.

Timings and byte counts distinguish feature-bank preparation, active feature buffers, fitted sample matrices and prediction. The bank shares preparation across conditions, so times are resource observations under the actual run and not independent speed benchmarks. The fixed comparison slice uses the first subject in sorted order. Subject-level paired bootstrap intervals describe this 20-person cohort. V3 design was informed by earlier V2 scores on the same cohort, so the results require independent validation before external generalization.

## Reproduction

Run the following from the V3 branch with the original local project available. Reuse its authorized data, source V2 predictions for the local figure, and its virtual environment.

```powershell
$project = "C:\path\to\MRI_Brain_Tissue_Segmentation2.0"
$python = Join-Path $project ".venv\Scripts\python.exe"
& $python -B -m v3.run --data-project $project --mode smoke --jobs 2
& $python -B -m v3.run --data-project $project --mode full --jobs 5
$run = "results/v3/full/<printed-run-id>"
& $python -B -m v3.report $run --data-project $project
```

A full run requires a passing smoke run of the same fingerprint. The same commands recover saved stages. Review GitHub artifacts using the published tables without controlled images, binary models or full predictions.
