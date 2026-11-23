# V2 methodology — corrections before enhancements

## Frozen V1 and primary result
V1 source/configuration is archived in reports/v2_checkpoint_20261123; no original predictions or result tables were overwritten. Original run: db7ef88cac23, original fingerprint recorded in audit.json. Baseline tests: 16 passed. Intermediate suites reached 23 and 28 tests; final suite: 30 passed.

The V1 primary reported score omitted ground-truth Other. Reusing all 480 stored full-volume predictions, corrected raw-baseline Macro-F1 is KMeans 0.384091 (historical 0.469652) and KNN 0.462496 (historical 0.602016). This is rescoring, not retraining or an improvement experiment.

## Evaluation definition
src/v2/metrics.py uses a full 4x4 confusion matrix over every published MRI voxel. Tissue FP includes row Other; tissue FN includes column Other. Primary Macro-F1 averages the three tissue F1 values. Historical tissue-only Macro-F1 is a separately named secondary metric, reproduced against all historical checkpoint values. Background FPR denominator is true Other volume; predicted tissue contamination denominator is all predicted tissue. Four-class voxel accuracy is secondary, never a selection objective.

V1 source functions remain legacy behavior for backwards compatibility. All V2 tuning/scoring imports src.v2.metrics, not the V1 evaluator. V1 inner validation also used tissue-only scoring; corrected selection therefore requires fresh V2 fits rather than merely relabeling old selected parameters.

## Independent experimental variables
| Change | Original problem and principle | Controlled variable | Expected hypothesis, not conclusion | Limitations and evidence |
|---|---|---|---|---|
| MRI-only mask variant | Other contamination; test conservative removal | V1 mask vs additional physical 1mm erosion | May reduce FP | May omit GM; footprint quantization can give no change; audit and inner validation only |
| Other KNN | Three classes force Other into tissues | Three-class vs controlled four-class sampling | May reduce background FP | Different supervised formulation, disclosed; KMeans remains K=3 |
| Sampling | Rare CSF | Original MRI sampling, proportional strata, balanced tissue strata | May improve CSF recall | Class scarcity can reduce realized budget; nominal budget fixed and counts logged |
| Subject normalization A1 | Cross-subject gray-scale variation | None, Z-score, robust percentile range | May make distances transferable | Statistics use MRI-only region of observed image, including noisy observations; not clean-intensity oracle |
| Weighting A2 | Uniform votes | Uniform vs standard inverse-distance voting | May improve local decisions | Zero-distance samples exclusively vote; k selected on corrected validation |
| Coordinates A3 | No spatial information | Intensity vs intensity plus relative physical XYZ | May encode broad structure | Consistent LAS axis codes verified, but no guaranteed anatomical registration; no absolute Analyze origin used |
| Local features A4 | Overlapping intensities | Mean, gradient, voxel SD, physical SD, specified feature-block variants | May help particular tissues | More dimensions change distance composition; training feature variances logged |
| Physical SD | Anisotropic 3x3x3 window | Original voxel window vs radius 1.5/3mm | May improve relevant scale | Odd box size 2*ceil(radius/spacing)+1, actual support is quantized and differs by subject |

Local mean uses the same physical box definition; gradient uses derivatives divided by physical spacing. Original A/B/C/D definitions are retained as explicit layer conditions; Gaussian sigma remains physical mm. All feature scalers use training samples only. Every V2 run logs realized sampling counts and scaled per-feature variance; equal unit variances do not mean equal influence of a three-coordinate block.

## Selection protocol and computational scope
Original full outer fold IDs and seed 4043 are copied from the V1 manifest. Inner subject split is training-only; full mode uses all four held-out inner subjects. All validation volumes use the corrected full-volume metric; no tissue-only scoring subset is used. k candidates remain 3/5/11. B/D sigma candidates remain 0.7/1.2/1.8mm.

V2 controlled ablations use a common nominal budget of 3000 candidate samples per training subject to limit CPU cost. This differs from V1's 12000 budget: comparisons with rescored V1 are descriptive, while improvement claims must use the freshly fitted V2 baseline at the same budget. Smoke uses four subjects/two folds and 600 samples, but still scores full valid volumes; it is not full evidence.

First finish independent hypotheses. Only then, per outer fold, rank permissible factors by training-only inner-validation delta over baseline. Test at most two compatible factors together, revalidate that candidate, and choose among baseline, strongest singles, and the limited combination using the same inner validation only. Outer scores cannot enter this choice. Two-factor combinations are not automatically preferred. Report selection variability and exploratory bias of small inner validation.

## Noise and reproducibility
Preserve V1's controlled fixed clean-image mask and reference range for shared noise generation. This has a known clean-mask oracle limitation for real noisy deployment. Subject normalization is computed from the observed noisy intensity, not saved clean-image normalization statistics. Same subject seed/noise field is shared across methods; only clean training is used. Store mode, metric version, config, source fingerprint, per-model selection evidence and checkpoints in results/v2/experiments. V1 rescoring has a separate directory and prediction checksums.

## Statistical and visual reporting
Use subject-level paired differences and deterministic descriptive bootstrap 95% intervals, never voxel-level inference. Intervals for exploratory methods are not multiplicity-adjusted significance claims. Exact palette: Other #000000, CSF #4FC3F7, GM #F5B7B1, WM #F7DC6F, nearest-neighbor label rendering. Main sample is first lexical subject; median/best/worst baseline QC cases have transparent criteria saved separately. No prediction is altered for display.

## Current evidence
V1 rescoring and all 20-subject audits completed. Current fingerprint 36f4c55febf9 has 204 accepted full-volume smoke records and 1020 accepted formal records: 420 independent ablations, 480 A/B/C/D noise records, 120 nested-selected records. All 30 unit tests pass. The measured results, negative findings and fold-specific selections are in V2_RESULTS.md. They were reported in the order: corrected V1, independent formal ablations, then limited inner-selected combinations.

## 单命令复现
`.\run_v2.ps1 -Mode smoke` 顺序执行测试、V1重评分、审计、单因素/原三层/内层选择的冒烟及验收。
`.\run_v2.ps1 -Mode full` 先通过完整冒烟，再顺序运行正式单因素、A/B/C/D噪声、内层选择与验收。脚本不依据外层成绩选择方法，不更改V1结果；同指纹时从检查点恢复。当前正式消融由三组不重复方法并行运行，每组2线程，数学定义不变。最终报告只能在对应阶段验收通过后写入实测结论。


## Final evidence and diagnostics

KMeans measured independent means (versus baseline 0.3856): normalization 0.4390 (+0.0534), std_large 0.2878 (-0.0979), std_small 0.2889 (-0.0968), std_voxel 0.2891 (-0.0965).\n\nKNN measured independent means (versus baseline 0.4519): balanced 0.4143 (-0.0376), gradient 0.4501 (-0.0018), local_mean 0.4555 (+0.0036), mask_variant 0.4579 (+0.0059), mean_std 0.5016 (+0.0497), mean_std_gradient 0.4992 (+0.0472), normalization 0.4317 (-0.0203), other_class 0.4031 (-0.0488), robust_normalization 0.4268 (-0.0252), spatial 0.5369 (+0.0850), std_large 0.4856 (+0.0337), std_small 0.4766 (+0.0247), std_voxel 0.4590 (+0.0071), stratified 0.4545 (+0.0026), weighted 0.4545 (+0.0026).\n\nThese outer-test comparisons describe effects and do not choose the final method. The eligible pool was predefined in src/v2/experiment.py: normalization, weighted, spatial, local_mean, gradient, std_small, std_large, balanced, other_class. Robust normalization, mask_variant and composed mean/std feature blocks remain exploratory. At most two compatible factors are combined. KMeans retains a smaller pool, K=3 and label-based mapping.

Feature training variances and trace-based expected squared-distance shares are exported. Equal channel variances prevent numeric gray/SD magnitude domination on the training sample, but a three-coordinate block can contribute roughly three times a single standardized channel; this is not causal importance. Physical support CSV records nominal radius, voxel box and actual center-to-edge extent for every subject. Cluster centers and mapping counts are saved in kmeans_cluster_mapping.csv. Original CSF error diagnostics compare one-voxel erosion boundary and interior (not a uniform physical shell), and distinguish pooled-count rates from subject-average F1.

Runtime files include tuning, refit, feature preparation and prediction costs. Jobs shared CPU resources; measured wall times are not isolated speed benchmarks. Identical V2 A/baseline and C/std_voxel models and clean predictions were explicitly audited and reused under the same scientific fingerprint; equivalent_artifact_reuse.json records this. No V1 model or prediction was repurposed as a freshly trained V2 output.
