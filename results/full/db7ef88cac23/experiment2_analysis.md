# Experiment 2 - full



Completed subject-condition rows: 160.
Scoring excludes background truth. Missed tissue predictions count as false negatives; see missed_tissue in CSV.
Runtime: train_seconds is the fitted model cost repeated for each test subject; do not sum it across subject rows.
KMeans uses training labels only for permutation mapping; KNN uses them for fitting. This compares different supervision regimes.

                           mean       std
algorithm group noise                    
KMeans    A     0.0    0.469652  0.224306
          B     0.0    0.465358  0.223153
          C     0.0    0.342358  0.073806
          D     0.0    0.338015  0.072721
KNN       A     0.0    0.602016  0.118356
          B     0.0    0.525008  0.055312
          C     0.0    0.584805  0.054448
          D     0.0    0.564823  0.059263
Descriptive interaction (D-B-C+A), KMeans: mean=-0.000049, SD=0.005658; no causal/significance claim.
Descriptive interaction (D-B-C+A), KNN: mean=0.057026, SD=0.094861; no causal/significance claim.
B-A paired subject mean change: {'KMeans': -0.004294199470092526, 'KNN': -0.07700770421254824}
C-A paired subject mean change: {'KMeans': -0.1272942294081137, 'KNN': -0.017211364471147364}
D-B paired subject mean change: {'KMeans': -0.12734291672843936, 'KNN': 0.03981477269999846}
D-C paired subject mean change: {'KMeans': -0.004342886790418202, 'KNN': -0.019981567041402415}