param([switch]$Resume)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Images = Join-Path $Root 'data\processed\images'
$Annotations = Join-Path $Root 'data\raw\modanet\modanet2018_instances_train.json'
$Manifest = Join-Path $Root 'data\processed\manifest.json'
$Run = Join-Path $Root 'runs\ab16_base'
$Reports = Join-Path $Root 'reports_long_control'
function Assert-NativeSuccess([string]$Stage) {
    if ($LASTEXITCODE -ne 0) { throw "$Stage failed with exit code $LASTEXITCODE" }
}
$History = Join-Path $Run 'history.jsonl'
$Completed = 0
if (Test-Path -LiteralPath $History) {
    $Completed = @(Get-Content -LiteralPath $History | Where-Object { $_.Trim().Length -gt 0 }).Count
}
if ($Completed -lt 16) {
    $TrainArgs = @(
        (Join-Path $Root 'train.py'), '--images', $Images, '--annotations', $Annotations,
        '--manifest', $Manifest, '--output-dir', $Run, '--epochs', '16',
        '--batch-size', '1', '--accumulation-steps', '2', '--workers', '2',
        '--lr', '0.0025', '--freeze', 'partial', '--min-size', '512', '--max-size', '768',
        '--lr-milestones', '10', '14', '--lr-gamma', '0.1', '--seed', '42', '--device', 'auto'
    )
    if ($Completed -gt 0) {
        if (-not $Resume) { throw "ab16_base has $Completed epochs; use -Resume." }
        $TrainArgs += @('--resume', (Join-Path $Run 'last.pt'))
    }
    & $Python @TrainArgs
    Assert-NativeSuccess 'ab16_base training'
}
$TestDir = Join-Path $Run 'test'
if (-not (Test-Path -LiteralPath (Join-Path $TestDir 'metrics.json'))) {
    & $Python (Join-Path $Root 'evaluate.py') `
        --checkpoint (Join-Path $Run 'best.pt') --images $Images --annotations $Annotations `
        --manifest $Manifest --split test --output-dir $TestDir
    Assert-NativeSuccess 'ab16_base test evaluation'
}
& $Python (Join-Path $Root 'plot_history.py') `
    --run "ab8_base=$(Join-Path $Root 'runs\ab8_base')" `
    --run "ab16_base=$Run" `
    --run "v21_augmented=$(Join-Path $Root 'runs\v21_augmented')" --output-dir $Reports
Assert-NativeSuccess 'Long-control training curves'
& $Python (Join-Path $Root 'compare_experiments.py') `
    --experiment "ab8_base=$(Join-Path $Root 'runs\ab8_base\test')" `
    --experiment "ab16_base=$TestDir" `
    --experiment "v21_augmented=$(Join-Path $Root 'runs\v21_augmented\test')" --output-dir $Reports
Assert-NativeSuccess 'Long-control comparison'
Write-Output 'Sixteen-epoch no-augmentation control completed.'
