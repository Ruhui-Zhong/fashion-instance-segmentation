$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
& $Python (Join-Path $Root 'predict.py') `
  --checkpoint (Join-Path $Root 'weights\v21_best.pt') `
  --input (Join-Path $Root 'examples\input') `
  --output-dir (Join-Path $Root 'outputs\pexels_v21') `
  --score-threshold 0.5 --device auto
if ($LASTEXITCODE -ne 0) { throw "Prediction failed: $LASTEXITCODE" }
