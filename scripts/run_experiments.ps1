param([int]$Epochs = 8)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Data = Join-Path $Root 'data\processed'
$Annotations = Join-Path $Root 'data\raw\modanet\modanet2018_instances_train.json'
$Images = Join-Path $Data 'images'
$Manifest = Join-Path $Data 'manifest.json'
if (-not (Test-Path -LiteralPath $Manifest)) {
    throw 'Missing data\processed\manifest.json. Run scripts\prepare_dataset.ps1 first.'
}

foreach ($Freeze in @('heads', 'partial')) {
    $Run = Join-Path $Root "runs\$Freeze"
    & $Python (Join-Path $Root 'train.py') `
        --images $Images --annotations $Annotations --manifest $Manifest `
        --output-dir $Run --epochs $Epochs --batch-size 1 --accumulation-steps 2 `
        --workers 2 --lr 0.0025 --freeze $Freeze --seed 42 --device auto
    $TestDir = Join-Path $Run 'test'
    & $Python (Join-Path $Root 'evaluate.py') `
        --checkpoint (Join-Path $Run 'best.pt') --images $Images `
        --annotations $Annotations --manifest $Manifest --split test --output-dir $TestDir
    & $Python (Join-Path $Root 'visualize_results.py') `
        --checkpoint (Join-Path $Run 'best.pt') --images $Images `
        --annotations $Annotations --manifest $Manifest --split test `
        --per-image-csv (Join-Path $TestDir 'per_image_metrics.csv') `
        --selection worst --top-k 6 --output-dir (Join-Path $TestDir 'worst_cases')
    & $Python (Join-Path $Root 'visualize_results.py') `
        --checkpoint (Join-Path $Run 'best.pt') --images $Images `
        --annotations $Annotations --manifest $Manifest --split test `
        --per-image-csv (Join-Path $TestDir 'per_image_metrics.csv') `
        --selection best --top-k 3 --output-dir (Join-Path $TestDir 'best_cases')
}
& $Python (Join-Path $Root 'plot_history.py') `
    --run "heads=$(Join-Path $Root 'runs\heads')" `
    --run "partial=$(Join-Path $Root 'runs\partial')" `
    --output-dir (Join-Path $Root 'reports')
& $Python (Join-Path $Root 'compare_experiments.py') `
    --experiment "heads=$(Join-Path $Root 'runs\heads\test')" `
    --experiment "partial=$(Join-Path $Root 'runs\partial\test')" `
    --output-dir (Join-Path $Root 'reports')
