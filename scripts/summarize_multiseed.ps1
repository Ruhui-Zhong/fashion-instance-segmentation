$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Runs = Join-Path $Root 'runs'
& $Python (Join-Path $Root 'summarize_multiseed.py') `
    --run "ab16_base:42=$(Join-Path $Runs 'ab16_base')" `
    --run "ab16_base:43=$(Join-Path $Runs 'ab16_base_seed43')" `
    --run "ab16_base:44=$(Join-Path $Runs 'ab16_base_seed44')" `
    --run "v21_augmented:42=$(Join-Path $Runs 'v21_augmented')" `
    --run "v21_augmented:43=$(Join-Path $Runs 'v21_augmented_seed43')" `
    --run "v21_augmented:44=$(Join-Path $Runs 'v21_augmented_seed44')" `
    --output-dir (Join-Path $Root 'reports_multiseed')
if ($LASTEXITCODE -ne 0) { throw "Multi-seed summary failed: $LASTEXITCODE" }
