# V5.1 decoupled morphological mask refinement

V5.1 asks whether closing and two-dimensional filling can be varied independently to reduce non-target voxel contamination while preserving tissue coverage. All candidates retain the V5 MRI-only Otsu threshold, 4 mm erosion, largest component and 4 mm dilation. Closing is 4 mm, 2 mm or disabled, crossed with slice filling on or off. Three-dimensional filling always runs. Closing and all other morphology use native per-axis spacing. The six configurations are frozen in [the experiment configuration](../configs/v5_1/experiment.json).

The original 20 IBSR subjects and V5 outer and inner splits are fixed. All descriptive mask means weight subjects equally. The frozen eligibility screen uses only each fold's inner validation subjects. Mean loss for overall tissue and each class is limited to 1 percentage point, with a 5-point worst-subject per-class cap and strict precision gain. Selection maximizes inner precision, then Dice. The final tie order is M5, M6, M7, M8, M9. The candidates changing one operation precede those changing two. An empty eligible set returns M0.

The lowest numbered fold with a non-M0 choice is the runtime benchmark. Its selected mask drives fresh feature calculation, sampling and scaler fits on outer training subjects only. B and D share the tissue prediction. D applies the frozen V4 gate structure, sampling and threshold to the new fit. A and C use archived full-volume confusion matrices after checking V3/V4 baseline agreement, metric version and reference class totals. Reported full-volume tissue-detection recall differs from candidate mask coverage because the classifier or gate can reject covered tissue.

The design was motivated by diagnostics from the same IBSR cohort. The outer folds avoid directly using their labels to select that fold's mask, but repeated study design on this cohort leaves selection bias. The benchmark's outer-test metrics do not inform the selection or any parameter changes. Complete new-mask inference requires the researcher's explicit approval.

Run from the repository using the project Python environment. The parent directory in the example contains the existing IBSR dataset and alignment metadata.

```powershell
python -m pytest -q
python -m src.v5_1.run audit --data-root ..
python -m src.v5_1.run benchmark --data-root ..
# Full evaluation was run after approval:
python -m src.v5_1.run full --data-root ..
python -m reports.v5_1_downstream results/v5_1/d3a8fd14d3d9
python -m reports.v5_1_figures results/v5_1/d3a8fd14d3d9
# Optional local-only MRI comparison:
python -m reports.v5_1_figures results/v5_1/d3a8fd14d3d9 --local-data-root ..
```

Use the Run ID printed by the runner when the checkout, inputs or line endings differ.
Per-subject checkpoints and masks allow restart. The run fingerprint records input digests,
including exact MRI/label content, historical recipes, mask configuration and metric code.
Raw MRI, masks and voxel predictions remain local. The IBSR provider and image publishing
restrictions are recorded in the [V5 mask audit](V5_MASK_AUDIT.md).
