# V5.1 full-volume segmentation diagnosis

The selected masks improved mean outer-subject mask precision by 1.57
percentage points and Dice by 0.0114. Overall coverage fell by 0.32
points, including 0.98 points for CSF and 0.49 for GM. The change in
candidate quality translated to +0.0173 Macro-F1 with tissue KNN alone
(B−A), and +0.0033 with the frozen gate (D−C).

| Error counts summed across all 20 subjects | B−A | D−C |
|---|---:|---:|
| True tissue excluded by the mask | +20,853 | +20,853 |
| True tissue rejected inside the mask | 0 | −19,725 |
| Tissue predicted as the wrong tissue | −21,671 | −18,977 |
| Other predicted as tissue | −389,050 | −115,002 |

The total true-tissue detections lost to Other increased by 1,128 in D
relative to C. Mask exclusions were the main added source of missed
tissue; fewer gate rejections offset most of that increase. The gate
rejected 136 more CSF voxels, 17,887 fewer GM voxels and 1,974 fewer WM
voxels. Tissue-to-tissue errors fell overall. These pooled counts
describe the source of change and are kept separate from the
subject-weighted mean scores. See the [C-to-D paired data](../results/v5_1/d3a8fd14d3d9/D_minus_C.csv).

## Fold 2: M8 and CSF

The values below compare the same four outer-test subjects for V4 (C) and
V5.1 (D). M0 had 100% CSF mask coverage for all four. See the [fold 2 CSV](../results/v5_1/d3a8fd14d3d9/fold2_csf_per_subject.csv) for all four arms and the counts of masked-out, rejected and misclassified CSF voxels.

| Subject | M8 CSF coverage | CSF Recall C → D | CSF Precision C → D | CSF F1 C → D | Macro-F1 C → D |
|---|---:|---:|---:|---:|---:|
| 13_3 | 100.00% | 26.44% → 34.56% | 67.48% → 70.58% | 0.3800 → 0.4640 | 0.6534 → 0.6933 |
| 16_3 | 100.00% | 44.26% → 33.91% | 71.16% → 72.75% | 0.5457 → 0.4626 | 0.6081 → 0.5952 |
| 2_4 | 100.00% | 46.40% → 49.31% | 73.87% → 78.71% | 0.5699 → 0.6064 | 0.6669 → 0.6774 |
| 7_8 | 87.20% | 57.04% → 49.24% | 44.33% → 49.47% | 0.4989 → 0.4935 | 0.6280 → 0.6365 |

These data distinguish candidate mask coverage from downstream class recall.
For example, 16_3 retained complete CSF coverage yet lost 10.34 percentage
points of CSF recall. It had 413 more CSF voxels classified as GM/WM
and 39 more rejected by the gate. In 7_8, the mask excluded 579 CSF
voxels, gate rejection stayed at 6, and CSF-to-GM/WM confusion fell by
226 voxels. The reduced mask coverage explains its loss of CSF recall.
