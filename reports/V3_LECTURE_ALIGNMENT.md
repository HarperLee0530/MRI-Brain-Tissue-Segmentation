# COMP4043 lecture alignment

The slide mapping follows the course references supplied with the project brief. The MRI feature definitions, sampling targets and decision rules are project designs.

| Method | Lecture | Slide | Course Concept | Extension |
|---|---|---|---|---|
| Random and stratified sampling | Lecture 03 — Data Preprocessing | P56–57 | Sampling without replacement, strata and skewed data | Reallocate a fixed realized supervision budget to moderately increase CSF. This changes the class proportions, whereas proportional stratification preserves them. |
| Smoothing and normalization | Lecture 03 — Data Preprocessing | P24–25 | Smoothing, feature construction, min–max and Z-score normalization | Preserve Gaussian smoothing in A/B/C/D. Apply observed-image Z-score where defined and fit the feature StandardScaler on training samples. No new min–max experiment is claimed. |
| Spatial and local feature fusion | Lecture 03 — Data Preprocessing | P36–38 | Feature creation and selection, relevant features and dimensionality | Relative physical coordinates and local MRI mean and standard deviation are application-specific features. Use a small fixed set of channel combinations. |
| Spatial axis scaling | Lecture 04 — Classification: Advanced Methods | P32–34 | Instance-based learning, Euclidean distance, majority vote, axis stretching | Multiply standardized X/Y/Z by a shared lambda. This changes which observations are nearest. |
| Distance-weighted voting | Lecture 04 — Classification: Advanced Methods | P32–34 | Distance-weighted KNN | Preserve V2's separate inverse-distance ablation. The V3 core holds majority voting fixed so axis scaling is isolated. |
| K-Means | Lecture 05 — Clustering Basics | P22–23 | Centroids, distance and within-cluster objective | Preserve the V2 K=3 clustering comparator with training-label cluster mapping. KNN-specific V3 settings do not alter the archived comparison. |
| Background rejection | Auxiliary KNN rule | Project extension | Uses the existing neighbor vote | Reject cases below a validation-selected vote fraction. The fraction is an uncalibrated agreement measure. |
