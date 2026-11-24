# V5 data and mask audit

The IBSR Analyze distribution pairs the native 8-bit T1 arrays (`20Normals_T1_8bit`) with `20Normals_T1_seg`. The bundled IBSR README distinguishes the 8-bit T1 input from the separate brain-only distribution. The loader checks paired shapes and uses the verified native array correspondence and physical axis spacing in `data/metadata/alignment_verified.json`. The documented buchar slice offsets apply to the original distribution. Labels are Other, CSF, GM and WM. Other is a label complement and cannot be identified as specific anatomy from these labels.

The legacy mask thresholds the entire MRI with Otsu, erodes with a 4 mm ellipsoid, keeps the largest connected component, dilates with the same ellipsoid, closes with it, fills holes by native axis-1 slice and then fills 3D holes. Closing includes internal dilation and erosion. Dilation and filling can admit zero-intensity voxels. The separate brain-only dataset is excluded because its label independence and alignment have not been established.

V3 and V4 freeze subject splits, feature recipes and thresholds in their tracked selection records. Voxel predictions and fitted models are excluded from the Git checkout. V5 can reuse historical full-volume confusion matrices after checking V3 and V4 baseline agreement and live ground truth class totals. Prediction replay is available by refitting the frozen recipes.

The 20 normal MR brain data sets and their manual segmentations were provided by the Center for Morphometric Analysis at Massachusetts General Hospital and are available at http://www.cma.mgh.harvard.edu/ibsr/. The bundled usage terms require permission to publish images or segmentation data. MRI and prediction panels are local outputs pending permission.
