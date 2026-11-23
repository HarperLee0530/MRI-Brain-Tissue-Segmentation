# V4 COMP4043 alignment

| Lecture | Topic | Application | Extension |
|---|---|---|---|
| Lecture 03 P24–25 | Normalization and feature construction | Per-image Z-score and training-fitted StandardScaler | MRI gray, local mean and Std in a physical neighborhood |
| Lecture 03 P36–38 | Feature creation and selection | Appearance-only vs appearance plus coordinates | Coordinate features are relative to the MRI mask and have no implied anatomical registration |
| Lecture 03 P56–57 | Random sampling and stratification | Same budget without replacement; natural and binary balanced allocations | Balance inside an MRI-only candidate mask rather than altering test class priors |
| Lecture 04 P32–34 | Euclidean KNN, majority votes, attribute scaling | Uniform neighbor vote fractions and a fixed coordinate scale in G2 | A gate that may reject an existing tissue prediction is a project decision rule |
| Lecture 05 | Centroids, distance and clustering objective | Archived K-Means remains the unsupervised comparison | No K-Means gate was introduced |

The two-stage gate is an application of existing classification concepts. The empirical ablations and the failure or retention of the gate are reported separately in [V4_RESULTS.md](V4_RESULTS.md).

