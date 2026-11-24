# Reproduce the static visualization suite

On the original Windows layout, open `v4_release_work` as the VS Code
folder. Run **Tasks: Run Task → MRI: Run visualization** and choose a mode,
or run `./run_visualization.ps1 -Mode qualitative` in PowerShell. The task
uses the parent project's `.venv`, even if plain `python` resolves to a
different interpreter. It automatically loads the isolated packages for
`reconstruction` and `full`.

**Run Python File** on `visualization/run.py` also works and defaults to
the qualitative figures. In the original Windows layout it detects the
validated data and archived predictions in the parent project.

If VS Code previously selected another interpreter, use
**Python: Select Interpreter → Enter interpreter path** and choose the
parent project's `.venv/Scripts/python.exe`.

Use the visualization checkout root. Python 3.14.6 and the existing project
environment suffice for aggregate and 2D figures. Set the data and artifact
roots to the validated original project. Run the following in PowerShell
from the visualization checkout when it is a sibling inside that project.

```powershell
$root = (Resolve-Path ..).Path
$py = Join-Path $root '.venv/Scripts/python.exe'
& $py -m visualization.run --mode audit --data-root $root --artifact-root $root
& $py -m visualization.run --mode aggregate
& $py -m visualization.run --mode qualitative --data-root $root --artifact-root $root
```

Install the optional 3D libraries in an isolated directory. The existing
NumPy, SciPy and Matplotlib versions are reused. The shell opened for the
following command must be able to read the optional packages on Windows.

```powershell
& $py -m pip install --only-binary=:all: --no-deps --target release_local/viz_deps -r requirements-visualization.txt
$env:PYTHONPATH = (Resolve-Path release_local/viz_deps).Path
& $py -m visualization.run --mode reconstruction --data-root $root --artifact-root $root
# Or run all figure families:
& $py -m visualization.run --mode full --data-root $root --artifact-root $root
```

`--subject 110_3`, `--theme paper`, `--models V3 'V4 G3'` and
`--output <directory>` control target and presentation. A custom MRI output
inside the checkout must be Git ignored. Cached frozen refits are verified
against archived confusion matrices before display. Unsupported or mismatched
predictions are withheld from comparative panels and identified in provenance.
Default slices use the middle or fixed quantiles of native-axis-1 mask
support. The contour ROI is centered on the median CSF reference coordinate
on the shared slice. All array panels use nearest neighbor display.

Surfaces use native millimeter spacing and matched camera settings.
Marching Cubes samples the label boundaries at step size two as a display
optimization. This does not change the arrays, model evaluations or 2D views.
The view labels remain native because the paired arrays are authoritative
and exported Analyze origins are inconsistent. MRI and voxel-level
derivatives must not be published without the appropriate IBSR permissions.
