$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
& $Python (Join-Path $Root 'summarize_dataset.py') `
  --images (Join-Path $Root 'data\processed\images') `
  --annotations (Join-Path $Root 'data\raw\modanet\modanet2018_instances_train.json') `
  --manifest (Join-Path $Root 'data\processed\manifest.json') `
  --output-dir (Join-Path $Root 'outputs\verified_data') --verify-hashes
if ($LASTEXITCODE -ne 0) { throw "Data verification failed: $LASTEXITCODE" }
