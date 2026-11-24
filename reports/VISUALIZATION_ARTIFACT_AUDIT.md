# Visualization artifact audit

Final model **V4 G3** (formal run `938375f4829c`). The suite uses the
verified release `b8ce70f98d4251c44696a484c00e2524cc88c7e8`.
The original development project and the desktop release checkout were
left in place. The visualization branch lives in the separate audit checkout.

| Source | Local evidence and use |
|---|---|
| IBSR | T1 Analyze volumes, official labels, native alignment evidence and per-axis spacing are loaded from the validated data project. |
| V1, `db7ef88cac23` | Original A-configuration K-Means and KNN arrays from the historical prediction folder. Checked full volume against corrected archival matrix and recorded SHA-256. |
| V2, `36f4c55febf9` | Original nested-selected KNN arrays. Checked full volume against the formal per-subject matrix. |
| V3, `667641b258c8` | Original full-volume arrays and fitted objects were absent in the inspected roots. V3 selected recipes reconstructed the G0 tissue prediction. |
| V4, `938375f4829c` | Historical policy, training metadata and confusion matrices survive. Fit frozen tissue and gate recipes using formal outer training IDs and budgets; reuse votes from the refit. |
| V4.1, `f605e4f4f142` | Reused the reconstructed frozen V4 gate, varying the decision only as specified by the archived R2 threshold or disabling the gate when recorded. |
| V5 / V5.1 | Supplementary study archives preserved. Their voxel arrays do not substitute for V4 predictions. |

Default subject 110_3 is the archived V4 case closest to median Macro-F1.
The retrospective atlas also uses 16_3 (largest gain), 4_8 (largest decline
and a specified recall diagnostic case), and 8_4 (the other specified recall
case). Duplicate roles are represented by the same row. Full-volume refits
covered six subject/noise combinations in three outer folds, with no new
selection. Twelve clean and six noisy V3/V4/V4.1 arrays matched their archived
matrices. Eighteen historical V1/V2 arrays were re-used and validated. No
original V3/V4/V4.1 array was recovered, so voxel-wise identity to the original
experiments is unknown.

On subject 110_3, V4 correctly rejected 22,219 Other voxels, rejected 10,736
previously correct tissue voxels and 2,135 previously misclassified tissue
voxels, and left 28,622 Other false positives. The error overlay's aggregate
rejection and Other FP counts were checked against the formal rows.

Full paths, hashes, confusion deltas, spacing, slice coordinates and crops
are recorded in the ignored output tree. The paper and presentation
derivatives of the MRI, labels, predictions and surfaces remain local.

Both figure themes were opened for contact-sheet review. All 44 PNGs
passed the 300 DPI file check and have per-figure JSON metadata.
All 30 requested PDF exports were present. The test suite passed 62 tests
(59 existing and three new). The 3D dependency was installed into a
separate ignored directory. It did not modify the training environment.
