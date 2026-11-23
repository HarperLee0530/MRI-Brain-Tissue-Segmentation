param([ValidateSet('smoke','full')][string]$Mode='smoke')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$python=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
function Invoke-Checked([string[]]$StepArgs) {
    & $python @StepArgs
    if ($LASTEXITCODE -ne 0) { throw ('Failed: '+($StepArgs -join ' ')) }
}
Invoke-Checked -StepArgs @('-m','pytest','-q')
Invoke-Checked -StepArgs @('main_v2.py','rescore')
Invoke-Checked -StepArgs @('main_v2.py','audit')
foreach ($phase in 'singles','layers','selected') {
    Invoke-Checked -StepArgs @('main_v2.py',$phase,'--mode','smoke')
}
$smoke=Get-Content -LiteralPath 'results/v2/LATEST_SMOKE.txt' -Raw
foreach ($phase in 'singles','layers','selected') { Invoke-Checked -StepArgs @('reports/verify_v2.py',$smoke.Trim(),'--phase',$phase) }
if ($Mode -eq 'full') {
    foreach ($phase in 'singles','layers','selected') { Invoke-Checked -StepArgs @('main_v2.py',$phase,'--mode','full') }
    $target=Get-Content -LiteralPath 'results/v2/LATEST_FULL.txt' -Raw
} else { $target=$smoke }
foreach ($phase in 'singles','layers','selected') { Invoke-Checked -StepArgs @('reports/verify_v2.py',$target.Trim(),'--phase',$phase) }
$rescore=Get-Content -LiteralPath 'results/v2/LATEST_RESCORE.txt' -Raw
Invoke-Checked -StepArgs @('reports/v2_reporting.py',$rescore.Trim())
Invoke-Checked -StepArgs @('reports/v2_reporting.py',$smoke.Trim())
if ($Mode -eq 'full') {
    Invoke-Checked -StepArgs @('reports/v2_reporting.py',$target.Trim())
    Invoke-Checked -StepArgs @('reports/v2_diagnostics.py',$target.Trim())
    Invoke-Checked -StepArgs @('reports/write_v2_results.py',$target.Trim(),'--final')
    Invoke-Checked -StepArgs @('reports/finalize_v2_docs.py',$target.Trim())
}
Write-Output ('V2 completed and verified: '+$target.Trim())
