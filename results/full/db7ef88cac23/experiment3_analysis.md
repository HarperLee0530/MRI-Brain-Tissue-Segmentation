# Experiment 3 - full



Completed subject-condition rows: 480.
Scoring excludes background truth. Missed tissue predictions count as false negatives; see missed_tissue in CSV.
Runtime: train_seconds is the fitted model cost repeated for each test subject; do not sum it across subject rows.
KMeans uses training labels only for permutation mapping; KNN uses them for fitting. This compares different supervision regimes.

                           mean       std
algorithm group noise                    
KMeans    A     0.00   0.469652  0.224306
                0.03   0.466373  0.219562
                0.05   0.458761  0.211019
          B     0.00   0.465358  0.223153
                0.03   0.464477  0.222206
                0.05   0.462983  0.220477
          C     0.00   0.342358  0.073806
                0.03   0.343504  0.072037
                0.05   0.345235  0.068608
          D     0.00   0.338015  0.072721
                0.03   0.338089  0.072409
                0.05   0.338277  0.071617
KNN       A     0.00   0.602016  0.118356
                0.03   0.498140  0.054792
                0.05   0.492540  0.053995
          B     0.00   0.525008  0.055312
                0.03   0.523692  0.054889
                0.05   0.521821  0.054725
          C     0.00   0.584805  0.054448
                0.03   0.571873  0.048055
                0.05   0.553855  0.051523
          D     0.00   0.564823  0.059263
                0.03   0.560799  0.057068
                0.05   0.555498  0.052443
KMeans, noise=0%: highest absolute mean F1 configuration=A; descriptive result only.
KMeans, noise=3%: highest absolute mean F1 configuration=A; descriptive result only.
KMeans, noise=5%: highest absolute mean F1 configuration=B; descriptive result only.
KNN, noise=0%: highest absolute mean F1 configuration=A; descriptive result only.
KNN, noise=3%: highest absolute mean F1 configuration=C; descriptive result only.
KNN, noise=5%: highest absolute mean F1 configuration=D; descriptive result only.
KMeans: highest-noise mean Macro-F1 drop=0.002532; most affected tissue=CSF_f1_drop
KNN: highest-noise mean Macro-F1 drop=0.038234; most affected tissue=WM_f1_drop