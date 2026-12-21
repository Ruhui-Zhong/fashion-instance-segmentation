$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
& $Python (Join-Path $Root 'error_analysis.py') `
    --evaluation-dir (Join-Path $Root 'runs\v21_augmented\test') `
    --output-dir (Join-Path $Root 'reports_error_analysis') `
    --annotations (Join-Path $Root 'data\raw\modanet\modanet2018_instances_train.json') `
    --manifest (Join-Path $Root 'data\processed\manifest.json')
if ($LASTEXITCODE -ne 0) { throw "Error analysis failed: $LASTEXITCODE" }
