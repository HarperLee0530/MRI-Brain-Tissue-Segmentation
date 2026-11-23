# Reproduction guide

Use Python 3.14 and PowerShell from the repository root. Create the environment and install the recorded package versions.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
```

Obtain access through the [official IBSR listing](https://www.nitrc.org/frs/?group_id=48). Select **20 Normal Subjects, T1-Weighted Scans with Segmentations**. Save `20Normals_T1_analyze.zip` and `20Normals_T1_seg.tgz` to `data/downloads/`. Extract the Analyze ZIP beneath `data/raw/` so that `data/raw/20Normals_T1_analyze/` contains `20Normals_T1_8bit/` and `20Normals_T1_seg/`. Keep the separate original segmentation TGZ in downloads for the alignment check. From the release named **Updated README**, download the official 20Normals.README.txt and save it under data/metadata/20Normals.README.txt. The alignment verifier uses the updated subject spacing and slice offsets from this file. Follow the official release terms and acknowledgments.

```powershell
.\.venv\Scripts\python.exe main.py validate
.\.venv\Scripts\python.exe -m pytest -q
```

The validation command checks the official archives, tissue labels and native array alignment. Some tests require the authorized dataset.

### V1 and the original predictions

With `v1.0` checked out and the data validated, run:

```powershell
.\.venv\Scripts\python.exe main.py all --mode full
```

For historical V1 rescoring in V2, restore the full V1 output at `results/full/db7ef88cac23/`, including the original predictions and checkpoints, while retaining the published manifest and table files. This public repository carries the evidence tables but omits image data and predictions. The original artifacts can be restored locally from the existing project or generated from the V1 snapshot on matching inputs. Confirm the fingerprint and output ID before rerunning rescore.

### V2 and report generation

After restoring the original V1 output, return to `main`. Preserve previously downloaded data. For a smoke check or full reproduction, run:

```powershell
.\run_v2.ps1 -Mode smoke
.\run_v2.ps1 -Mode full
```

The full runner includes tests, V1 rescoring, audits, V2 fitting and validation, and reporting. For explicit formal report generation from a completed local run with checkpoints, predictions and acceptance files:

```powershell
$run = (Get-Content results/v2/LATEST_FULL.txt -Raw).Trim()
.\.venv\Scripts\python.exe reports/v2_reporting.py $run
.\.venv\Scripts\python.exe reports/v2_diagnostics.py $run
.\.venv\Scripts\python.exe reports/write_v2_results.py $run --final
```

Run IDs incorporate scientific inputs. Keep configuration, source and data consistent to reproduce a historical ID. Published result CSVs and aggregate plots can be reviewed without model artifacts.
