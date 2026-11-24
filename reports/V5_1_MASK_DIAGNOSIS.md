# V5.1 mask diagnostics

The historical V5 operation CSV reproduces the submitted M0 counts across 20 subjects. Tissue is the sum of CSF, GM and WM.

| Operation | Added tissue | Added Other | Removed tissue | Removed Other |
|---|---:|---:|---:|---:|
| Erosion | 0 | 0 | 1,816,293 | 7,145,361 |
| Largest component | 0 | 0 | 702 | 871,501 |
| Dilation | 1,732,469 | 2,179,007 | 0 | 0 |
| Closing | 99,730 | 392,382 | 3,902 | 20,350 |
| Slice fill | 26,960 | 295,397 | 0 | 0 |
| Volume fill | 0 | 0 | 0 | 0 |

Other accounted for 79.7% of closing additions and 91.6% of slice-fill additions under M0. These sequential counts describe the baseline pipeline and cannot predict the exact effect of removing an operation.

- M5 reduced mean Other false positives by 16,013 per subject. The mean GM loss was 0.45 percentage points and mean CSF loss 0.34 points. The largest CSF losses were 3.01 points for 15_3 and 2.49 for 8_4.
- M7 removed 14,227 mean Other false positives with a 0.05-point overall coverage loss. Its 3D fill restored 34,459 of the 322,357 voxels filled by M0's 2D step. M8 and M9 added 45,095 and 41,326 voxels in 3D, of which 12,942 and 5,113 overlapped the original slice-fill additions.
- M8 and M9 reduced contamination further at substantial CSF cost. M8's mean CSF loss was 13.02 points, including 75.73 points for 15_3 and 75.51 for 6_10. M9 lost 26.49 points on average. M6 also lost 3.59 points of CSF on average.
- M5's interior Other false positives fell by 27,651 per subject and its boundary count rose by 11,638. Distances are recomputed against each mask, so some previously interior voxels can move into the boundary category after refinement. The counts do not track direct voxel transitions between categories.

See the [run tables](../results/v5_1/d3a8fd14d3d9/) for voxel counts by class, individual paired deltas and volume-fill overlap.
