$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path -LiteralPath (Join-Path $Root 'runs\v21_augmented\test\metrics.json'))) {
    $History = Join-Path $Root 'runs\v21_augmented\history.jsonl'
    $Completed = if (Test-Path -LiteralPath $History) { @(Get-Content -LiteralPath $History | Where-Object { $_.Trim() }).Count } else { 0 }
    if ($Completed -gt 0) { & (Join-Path $Root 'scripts\run_v21.ps1') -Resume }
    else { & (Join-Path $Root 'scripts\run_v21.ps1') }
}
if (-not (Test-Path -LiteralPath (Join-Path $Root 'runs\ab16_base\test\metrics.json'))) {
    $History = Join-Path $Root 'runs\ab16_base\history.jsonl'
    $Completed = if (Test-Path -LiteralPath $History) { @(Get-Content -LiteralPath $History | Where-Object { $_.Trim() }).Count } else { 0 }
    if ($Completed -gt 0) { & (Join-Path $Root 'scripts\run_long_control.ps1') -Resume }
    else { & (Join-Path $Root 'scripts\run_long_control.ps1') }
}
& (Join-Path $Root 'scripts\run_error_analysis.ps1')
& (Join-Path $Root 'scripts\run_multiseed.ps1') -Resume
& (Join-Path $Root 'scripts\summarize_multiseed.ps1')
Write-Output 'V2.2 error analysis and paired multi-seed workflow completed.'
