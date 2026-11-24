# V5 clean mask ablation

Run ID: `abe5cdc0a3b7`. The existing subject-level five-fold IBSR protocol was
used with four inner validation subjects per fold. Candidate construction only
used MRI. Validation labels screened candidates before downstream evaluation.

| Mask | Tissue coverage | Mask precision | Other contamination |
|---|---:|---:|---:|
| M0 | 98.03% | 69.85% | 30.15% |
| M1 | 99.23% | 40.07% | 59.93% |
| M2 | 99.02% | 42.94% | 57.06% |
| M3 | 76.85% | 81.35% | 18.65% |

Values are equally weighted subject means. M1/M2 failed the precision
criterion. M3 failed the coverage protection. M0 was retained in all five
folds, so B equals A (0.6128) and D equals C (0.6605) in full-volume Macro-F1.
No new KNN inference was required for the formal comparison. The archived V3
and V4 baseline confusion matrices agreed, and matrix row totals were checked
against the local reference volumes. Archived voxel predictions are absent
from the checkout. The study covers this dataset and these candidates.
V5 noise experiments were not run.

With the IBSR data available at the parent project root and its Python
environment activated, run from this checkout:

```powershell
python -m src.v5.run audit --data-root ..
python -m src.v5.run benchmark --data-root ..
python -m src.v5.run full --data-root ..
```

[Run records](../results/v5/abe5cdc0a3b7/) include the manifest, subject-level
metrics, paired deltas, mask operations, selection decisions and acceptance
record. Generated mask caches remain local in the run's `cache/` directory.
