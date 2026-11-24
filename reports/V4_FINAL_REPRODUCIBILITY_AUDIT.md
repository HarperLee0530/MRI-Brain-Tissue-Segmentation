# Final V4 reproducibility audit

## Source and compatibility

The real formal entry point is `v4/run.py`. It imports the original
`v4/gate.py`, `v3/run.py` and `v3/methods.py`, then calls the shared IBSR
loader, mask, feature, sampling, noise and full-volume metric implementations.
V3 uses fold-selected normalization, intensity, physical XYZ and optional
local mean/SD. The gate uses appearance or appearance plus spatial features.
StandardScalers are fitted on training samples. See the [source manifest](V4_SOURCE_MANIFEST.csv)
for exact local and GitHub blob identities. The 134 audited tracked files
match the V5.1 GitHub base; historically present files in this scope match
the V4 tree as well. `v4_reproduce.py` is a separate entry point and leaves the
V4 protocol fingerprint and all formal data untouched.

The formal manifest and selection records preserve the fixed five outer
folds, inner subjects, seed 4043, selected V3 recipes, nominal tissue
budget 3,000, binary budget 2,000, k values and original 0.02 recall
tolerance. G3 policies across folds 0–4 are G2 natural (5, 0.15), disabled,
G2 natural (5, 0.25), G2 natural (21, 0.50), G2 natural (21, 0.35).
Noise settings 0%, 3% and 5% and evidence of actual sampling are archived.
G0 is frozen V3; G1 and G2 are standalone ablations.

## Clean checkout and evidence

A separate tracked-only checkout reused the local IBSR dataset through
explicit paths or junctions. Windows Python 3.14.6 passed pip's dependency
check and all 59 tests. The compatibility smoke fitted the tissue KNN and
gate at reduced budgets, wrote two prediction arrays, then recomputed their
full-volume confusion matrices. This was an execution check only.

Archived verification recomputed the tracked G0–G3 metrics at all archived
noise levels from 160 confusion matrices, checked all 20 local label-count
vectors and reproduced the recorded mean and sample SD. G3 yielded 0.660512
Macro-F1, +0.047669 over G0, with 11 improved, 4 tied and 5 declined.

## Artifacts and remaining limitations

The existing development roots contain the IBSR data and 480 V1 prediction
files under `results/full/db7ef88cac23/`. No original V3/V4 formal prediction
volumes or fitted model blobs were found under the inspected result roots.
Tracked model metadata, selection records and aggregate figures survive.
An original-result voxel-by-voxel check therefore remains open. A full
frozen replay entails 20 held-out subjects at each of three noise levels,
including the binary gate for the four enabled folds. No formal fresh
inference or full five-fold training was performed. MRI panels were not
regenerated. The [reproduction guide](V4_REPRODUCTION_GUIDE.md) distinguishes
historical rerunning, frozen refitting, smoke and result verification.
