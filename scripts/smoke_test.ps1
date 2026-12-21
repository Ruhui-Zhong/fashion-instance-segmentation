$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Data = Join-Path $Root 'data\processed'
$Annotations = Join-Path $Root 'data\raw\modanet\modanet2018_instances_train.json'
$Images = Join-Path $Data 'images'
$Manifest = Join-Path $Data 'manifest.json'
$Run = Join-Path $Root 'runs\smoke'
& $Python (Join-Path $Root 'train.py') `
    --images $Images --annotations $Annotations --manifest $Manifest `
    --output-dir $Run --epochs 1 --batch-size 1 --accumulation-steps 1 `
    --workers 0 --limit-train 2 --limit-val 2 --min-size 256 --max-size 384 `
    --freeze heads --device auto
& $Python (Join-Path $Root 'evaluate.py') `
    --checkpoint (Join-Path $Run 'best.pt') --images $Images `
    --annotations $Annotations --manifest $Manifest --split test `
    --limit 2 --workers 0 --output-dir (Join-Path $Run 'smoke_test_metrics')
Write-Host 'Smoke test is only a software check. Do NOT report its metrics as the course experiment.'
