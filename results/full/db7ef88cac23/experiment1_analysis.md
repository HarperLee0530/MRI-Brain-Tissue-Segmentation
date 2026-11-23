# Experiment 1 - full



Completed subject-condition rows: 40.
Scoring excludes background truth. Missed tissue predictions count as false negatives; see missed_tissue in CSV.
Runtime: train_seconds is the fitted model cost repeated for each test subject; do not sum it across subject rows.
KMeans uses training labels only for permutation mapping; KNN uses them for fitting. This compares different supervision regimes.

                           mean       std
algorithm group noise                    
KMeans    A     0.0    0.469652  0.224306
KNN       A     0.0    0.602016  0.118356

Lowest mean tissue F1: CSF_f1
KMeans: GM->WM=969348 / total annotated GM=4766188.
KNN: GM->WM=844465 / total annotated GM=4766188.