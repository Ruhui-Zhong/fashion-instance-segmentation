param([switch]$Resume, [string]$Only = '')
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Images = Join-Path $Root 'data\processed\images'
$Annotations = Join-Path $Root 'data\raw\modanet\modanet2018_instances_train.json'
$Manifest = Join-Path $Root 'data\processed\manifest.json'

$Experiments = @(
    @{ Name = 'ab16_base_seed43'; Seed = 43; Augmented = $false },
    @{ Name = 'ab16_base_seed44'; Seed = 44; Augmented = $false },
    @{ Name = 'v21_augmented_seed43'; Seed = 43; Augmented = $true },
    @{ Name = 'v21_augmented_seed44'; Seed = 44; Augmented = $true }
)

function Assert-NativeSuccess([string]$Stage) {
    if ($LASTEXITCODE -ne 0) { throw "$Stage failed with exit code $LASTEXITCODE" }
}

foreach ($Experiment in $Experiments) {
    $Name = [string]$Experiment.Name
    if ($Only -and $Only -ne $Name) { continue }
    $Run = Join-Path $Root "runs\$Name"
    $History = Join-Path $Run 'history.jsonl'
    $Completed = 0
    if (Test-Path -LiteralPath $History) {
        $Completed = @(Get-Content -LiteralPath $History | Where-Object { $_.Trim().Length -gt 0 }).Count
    }
    Write-Output "=== $Name : $Completed/16 epochs already present ==="
    if ($Completed -lt 16) {
        $TrainArgs = @(
            (Join-Path $Root 'train.py'), '--images', $Images, '--annotations', $Annotations,
            '--manifest', $Manifest, '--output-dir', $Run, '--epochs', '16',
            '--batch-size', '1', '--accumulation-steps', '2', '--workers', '2',
            '--lr', '0.0025', '--freeze', 'partial', '--min-size', '512', '--max-size', '768',
            '--lr-milestones', '10', '14', '--lr-gamma', '0.1',
            '--seed', [string]$Experiment.Seed, '--device', 'auto'
        )
        if ($Experiment.Augmented) {
            $TrainArgs += @('--train-min-sizes', '480', '512', '576', '--photometric')
        }
        if ($Completed -gt 0) {
            if (-not $Resume) { throw "$Name has $Completed epochs; rerun with -Resume." }
            $TrainArgs += @('--resume', (Join-Path $Run 'last.pt'))
        }
        & $Python @TrainArgs 2>&1 | Tee-Object -FilePath (Join-Path $Root "runs\${Name}_console.log") -Append
        Assert-NativeSuccess "$Name training"
    }
    $TestDir = Join-Path $Run 'test'
    if (-not (Test-Path -LiteralPath (Join-Path $TestDir 'metrics.json'))) {
        & $Python (Join-Path $Root 'evaluate.py') `
            --checkpoint (Join-Path $Run 'best.pt') --images $Images --annotations $Annotations `
            --manifest $Manifest --split test --output-dir $TestDir 2>&1 |
            Tee-Object -FilePath (Join-Path $Root "runs\${Name}_test_console.log") -Append
        Assert-NativeSuccess "$Name test evaluation"
    }
    Write-Output "=== $Name completed ==="
}
Write-Output 'All requested multi-seed experiments are complete.'
