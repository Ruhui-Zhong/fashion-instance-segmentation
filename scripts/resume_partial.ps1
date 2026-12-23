param([int]$Epochs = 8)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Images = Join-Path $Root 'data\processed\images'
$Annotations = Join-Path $Root 'data\raw\modanet\modanet2018_instances_train.json'
$Manifest = Join-Path $Root 'data\processed\manifest.json'
$Run = Join-Path $Root 'runs\partial'
$Resume = Join-Path $Run 'last.pt'

function Assert-NativeSuccess([string]$Stage) {
    if ($LASTEXITCODE -ne 0) {
        throw "$Stage failed with exit code $LASTEXITCODE"
    }
}

if (-not (Test-Path -LiteralPath $Resume)) {
    throw 'Missing runs\partial\last.pt; cannot resume.'
}
$History = Join-Path $Run 'history.jsonl'
$Completed = 0
if (Test-Path -LiteralPath $History) {
    $Completed = @(Get-Content -LiteralPath $History | Where-Object { $_.Trim().Length -gt 0 }).Count
}
if ($Completed -lt $Epochs) {
    & $Python (Join-Path $Root 'train.py') `
        --images $Images --annotations $Annotations --manifest $Manifest `
        --output-dir $Run --epochs $Epochs --batch-size 1 --accumulation-steps 2 `
        --workers 2 --lr 0.0025 --freeze partial --seed 42 --device auto `
        --resume $Resume
    Assert-NativeSuccess 'partial resume training'
}

$TestDir = Join-Path $Run 'test'
& $Python (Join-Path $Root 'evaluate.py') `
    --checkpoint (Join-Path $Run 'best.pt') --images $Images `
    --annotations $Annotations --manifest $Manifest --split test --output-dir $TestDir
Assert-NativeSuccess 'partial test evaluation'
& $Python (Join-Path $Root 'visualize_results.py') `
    --checkpoint (Join-Path $Run 'best.pt') --images $Images `
    --annotations $Annotations --manifest $Manifest --split test `
    --per-image-csv (Join-Path $TestDir 'per_image_metrics.csv') `
    --selection worst --top-k 6 --output-dir (Join-Path $TestDir 'worst_cases')
Assert-NativeSuccess 'partial worst-case visualization'
& $Python (Join-Path $Root 'visualize_results.py') `
    --checkpoint (Join-Path $Run 'best.pt') --images $Images `
    --annotations $Annotations --manifest $Manifest --split test `
    --per-image-csv (Join-Path $TestDir 'per_image_metrics.csv') `
    --selection best --top-k 3 --output-dir (Join-Path $TestDir 'best_cases')
Assert-NativeSuccess 'partial best-case visualization'
& $Python (Join-Path $Root 'plot_history.py') `
    --run "heads=$(Join-Path $Root 'runs\heads')" `
    --run "partial=$(Join-Path $Root 'runs\partial')" `
    --output-dir (Join-Path $Root 'reports')
Assert-NativeSuccess 'training curve generation'
& $Python (Join-Path $Root 'compare_experiments.py') `
    --experiment "heads=$(Join-Path $Root 'runs\heads\test')" `
    --experiment "partial=$(Join-Path $Root 'runs\partial\test')" `
    --output-dir (Join-Path $Root 'reports')
Assert-NativeSuccess 'experiment comparison'
Write-Output 'All formal experiments and reports completed.'
