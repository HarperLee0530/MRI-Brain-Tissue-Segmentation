[CmdletBinding()]
param(
    [ValidateSet('audit', 'aggregate', 'qualitative', 'reconstruction', 'full')]
    [string]$Mode = 'qualitative',
    [ValidateSet('paper', 'presentation', 'both')]
    [string]$Theme = 'both',
    [string]$Subject,
    [string]$Output
)

$ErrorActionPreference = 'Stop'
$dataRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $dataRoot '.venv\Scripts\python.exe'
$packages = Join-Path $PSScriptRoot 'release_local\viz_deps'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Project Python not found: $python. See reports/VISUALIZATION_GUIDE.md."
}

$previousPath = $env:PYTHONPATH
Push-Location -LiteralPath $PSScriptRoot
try {
    & $python -c 'import numpy, scipy, pandas, matplotlib, nibabel'
    if ($LASTEXITCODE -ne 0) {
        throw 'The project .venv is missing core packages. See reports/VISUALIZATION_GUIDE.md.'
    }
    if ($Mode -in @('reconstruction', 'full')) {
        $env:PYTHONPATH = if ($previousPath) { "$packages;$previousPath" } else { $packages }
        & $python -c 'from skimage.measure import marching_cubes'
        if ($LASTEXITCODE -ne 0) {
            throw "Cannot import the isolated 3D dependencies at $packages. See reports/VISUALIZATION_GUIDE.md."
        }
    }
    $command = @('-m', 'visualization.run', '--mode', $Mode, '--theme', $Theme,
                 '--data-root', $dataRoot, '--artifact-root', $dataRoot)
    if ($Subject) { $command += @('--subject', $Subject) }
    if ($Output) { $command += @('--output', $Output) }
    & $python @command
    if ($LASTEXITCODE -ne 0) { throw "Visualization exited with code $LASTEXITCODE." }
}
finally {
    Pop-Location
    $env:PYTHONPATH = $previousPath
}
