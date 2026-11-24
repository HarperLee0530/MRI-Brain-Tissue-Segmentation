# V4 G3 reproduction guide

Clone `release/final-v4` and run commands from the repository root. Reuse an
environment matching the audited Windows Python 3.14.6 and
`requirements.lock.txt`. Activate your existing Conda environment by its
actual name or point PowerShell and VS Code to its Python interpreter.

```powershell
git clone --branch release/final-v4 https://github.com/HarperLee0530/MRI-Brain-Tissue-Segmentation.git
Set-Location MRI-Brain-Tissue-Segmentation
python -m pip install -r requirements.lock.txt
python -m pip check
```

Follow [IBSR acquisition and alignment](../README_RUN.md) if data is absent.
To reuse a validated data project, set `$data` to its root, containing both
`data/raw/20Normals_T1_analyze` and `data/metadata/alignment_verified.json`.
The metadata must match the tracked alignment evidence. The historical
alignment test also needs the official Updated README and original label
TGZ in the checkout's expected paths, or Windows junctions to an existing
installation.

```powershell
$data = (Resolve-Path .).Path
python -m pytest -q -p no:cacheprovider
python v4_reproduce.py verify --data-root $data --output release_local/verify
python v4_reproduce.py smoke --data-root $data --output release_local/smoke
# Optional frozen refit for fold 0 only:
python v4_reproduce.py replay --fold 0 --data-root $data --output release_local/fold0
# Full five-fold frozen refit, only when explicitly intended:
python v4_reproduce.py replay --data-root $data --output release_local/five-fold
```

Use a new output directory each time. `verify` rescans local label totals and
recomputes metrics from archived confusion matrices. Smoke uses four training
subjects and one held-out subject at 0% noise. It exercises both V3 and the V4
gate with reduced budgets. Replay refits the frozen recipes and scores G0/G3
for all three noise levels, recording whether each resulting confusion
matrix matches the archive. Replay does not recover original fitted objects
or re-select the gate, and exact historical agreement remains unverified.

The original protocol runner is `python -m v4.run --data-project $data
--mode full --jobs 1`. It requires digest-verifiable V3 formal prediction
and fitted-model archives, and a same-protocol smoke created by the legacy
runner. The compatibility smoke does not supply those prerequisites.
The original visualization command is `python -m v4.report <run-directory>
--data-project $data`. It requires historical predictions and writes report
and figure artifacts. Use a disposable checkout with the required archives.
Historic aggregate figures are already available in
`results/v4/full/938375f4829c/figures/`. Local MRI panels require real
predictions. Frozen replay produces the needed voxel arrays for future
local visualization, subject to comparing its output with the archive.

The 20 normal MR brain data sets and their manual segmentations were provided
by the Center for Morphometric Analysis at Massachusetts General Hospital
and are available at http://www.cma.mgh.harvard.edu/ibsr/.
