param([switch]$Resume)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Images = Join-Path $Root 'data\processed\images'
$Annotations = Join-Path $Root 'data\raw\modanet\modanet2018_instances_train.json'
$Manifest = Join-Path $Root 'data\processed\manifest.json'
$Reports = Join-Path $Root 'reports_ablation'

function Assert-NativeSuccess([string]$Stage) {
    if ($LASTEXITCODE -ne 0) {
        throw "$Stage failed with exit code $LASTEXITCODE"
    }
}

$Specifications = @(
    @{ Name = 'ab8_base'; Extra = @() },
    @{ Name = 'ab8_scale'; Extra = @('--train-min-sizes', '480', '512', '576') },
    @{ Name = 'ab8_color'; Extra = @('--photometric') },
    @{ Name = 'ab8_both'; Extra = @('--train-min-sizes', '480', '512', '576', '--photometric') }
)
foreach ($Specification in $Specifications) {
    $Name = $Specification.Name
    $Run = Join-Path $Root "runs\$Name"
    $History = Join-Path $Run 'history.jsonl'
    $Completed = 0
    if (Test-Path -LiteralPath $History) {
        $Completed = @(Get-Content -LiteralPath $History | Where-Object { $_.Trim().Length -gt 0 }).Count
    }
    if ($Completed -lt 8) {
        $TrainArgs = @(
            (Join-Path $Root 'train.py'),
            '--images', $Images, '--annotations', $Annotations, '--manifest', $Manifest,
            '--output-dir', $Run, '--epochs', '8', '--batch-size', '1',
            '--accumulation-steps', '2', '--workers', '2', '--lr', '0.0025',
            '--freeze', 'partial', '--min-size', '512', '--max-size', '768',
            '--seed', '42', '--device', 'auto'
        ) + $Specification.Extra
        if ($Completed -gt 0) {
            if (-not $Resume) {
                throw "$Name has $Completed saved epochs; rerun with -Resume to continue."
            }
            $TrainArgs += @('--resume', (Join-Path $Run 'last.pt'))
        }
        & $Python @TrainArgs
        Assert-NativeSuccess "$Name training"
    }
    $TestDir = Join-Path $Run 'test'
    if (-not (Test-Path -LiteralPath (Join-Path $TestDir 'metrics.json'))) {
        & $Python (Join-Path $Root 'evaluate.py') `
            --checkpoint (Join-Path $Run 'best.pt') --images $Images `
            --annotations $Annotations --manifest $Manifest --split test --output-dir $TestDir
        Assert-NativeSuccess "$Name test evaluation"
    }
}

& $Python (Join-Path $Root 'plot_history.py') `
    --run "ab8_base=$(Join-Path $Root 'runs\ab8_base')" `
    --run "ab8_scale=$(Join-Path $Root 'runs\ab8_scale')" `
    --run "ab8_color=$(Join-Path $Root 'runs\ab8_color')" `
    --run "ab8_both=$(Join-Path $Root 'runs\ab8_both')" --output-dir $Reports
Assert-NativeSuccess 'Ablation training curves'
& $Python (Join-Path $Root 'compare_experiments.py') `
    --experiment "ab8_base=$(Join-Path $Root 'runs\ab8_base\test')" `
    --experiment "ab8_scale=$(Join-Path $Root 'runs\ab8_scale\test')" `
    --experiment "ab8_color=$(Join-Path $Root 'runs\ab8_color\test')" `
    --experiment "ab8_both=$(Join-Path $Root 'runs\ab8_both\test')" --output-dir $Reports
Assert-NativeSuccess 'Ablation experiment comparison'
& $Python (Join-Path $Root 'analyze_ablation.py')
Assert-NativeSuccess 'Factorial effect analysis'
Write-Output 'All 2x2 ablation experiments and analyses completed.'
