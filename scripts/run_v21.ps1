param([int]$Epochs = 16, [switch]$Resume)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Images = Join-Path $Root 'data\processed\images'
$Annotations = Join-Path $Root 'data\raw\modanet\modanet2018_instances_train.json'
$Manifest = Join-Path $Root 'data\processed\manifest.json'
$Run = Join-Path $Root 'runs\v21_augmented'
$Reports = Join-Path $Root 'reports_v21'

function Assert-NativeSuccess([string]$Stage) {
    if ($LASTEXITCODE -ne 0) {
        throw "$Stage failed with exit code $LASTEXITCODE"
    }
}

$TrainArgs = @(
    (Join-Path $Root 'train.py'),
    '--images', $Images, '--annotations', $Annotations, '--manifest', $Manifest,
    '--output-dir', $Run, '--epochs', "$Epochs", '--batch-size', '1',
    '--accumulation-steps', '2', '--workers', '2', '--lr', '0.0025',
    '--freeze', 'partial', '--min-size', '512', '--max-size', '768',
    '--train-min-sizes', '480', '512', '576', '--photometric',
    '--lr-milestones', '10', '14', '--lr-gamma', '0.1',
    '--seed', '42', '--device', 'auto'
)
if ($Resume) {
    $ResumePath = Join-Path $Run 'last.pt'
    if (-not (Test-Path -LiteralPath $ResumePath)) {
        throw 'Resume requested but runs\v21_augmented\last.pt is missing.'
    }
    $TrainArgs += @('--resume', $ResumePath)
}
& $Python @TrainArgs
Assert-NativeSuccess 'V2.1 training'

$TestDir = Join-Path $Run 'test'
& $Python (Join-Path $Root 'evaluate.py') `
    --checkpoint (Join-Path $Run 'best.pt') --images $Images `
    --annotations $Annotations --manifest $Manifest --split test --output-dir $TestDir
Assert-NativeSuccess 'V2.1 test evaluation'
& $Python (Join-Path $Root 'visualize_results.py') `
    --checkpoint (Join-Path $Run 'best.pt') --images $Images `
    --annotations $Annotations --manifest $Manifest --split test `
    --per-image-csv (Join-Path $TestDir 'per_image_metrics.csv') `
    --selection worst --top-k 6 --output-dir (Join-Path $TestDir 'worst_cases')
Assert-NativeSuccess 'V2.1 worst-case visualization'
& $Python (Join-Path $Root 'visualize_results.py') `
    --checkpoint (Join-Path $Run 'best.pt') --images $Images `
    --annotations $Annotations --manifest $Manifest --split test `
    --per-image-csv (Join-Path $TestDir 'per_image_metrics.csv') `
    --selection best --top-k 3 --output-dir (Join-Path $TestDir 'best_cases')
Assert-NativeSuccess 'V2.1 best-case visualization'
& $Python (Join-Path $Root 'plot_history.py') `
    --run "heads=$(Join-Path $Root 'runs\heads')" `
    --run "partial=$(Join-Path $Root 'runs\partial')" `
    --run "v21_augmented=$Run" --output-dir $Reports
Assert-NativeSuccess 'V2.1 training curves'
& $Python (Join-Path $Root 'compare_experiments.py') `
    --experiment "heads=$(Join-Path $Root 'runs\heads\test')" `
    --experiment "partial=$(Join-Path $Root 'runs\partial\test')" `
    --experiment "v21_augmented=$TestDir" --output-dir $Reports
Assert-NativeSuccess 'V2.1 experiment comparison'
Write-Output 'V2.1 training, independent evaluation and reports completed.'
