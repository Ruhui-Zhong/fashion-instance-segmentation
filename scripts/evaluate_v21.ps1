$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
& $Python (Join-Path $Root 'evaluate.py') `
  --checkpoint (Join-Path $Root 'weights\v21_best.pt') `
  --images (Join-Path $Root 'data\processed\images') `
  --annotations (Join-Path $Root 'data\raw\modanet\modanet2018_instances_train.json') `
  --manifest (Join-Path $Root 'data\processed\manifest.json') `
  --split test --output-dir (Join-Path $Root 'outputs\reproduced_test')
if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $LASTEXITCODE" }
