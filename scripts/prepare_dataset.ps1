param(
    [string]$DataRoot = 'D:\fashion-instance-data\modanet',
    [int]$Train = 1000,
    [int]$Val = 200,
    [int]$Test = 200,
    [int]$Seed = 42
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Raw = Join-Path $Root 'data\raw\modanet'
New-Item -ItemType Directory -Force -Path $Raw, $DataRoot | Out-Null

$TrainJson = Join-Path $Raw 'modanet2018_instances_train.json'
$ValJson = Join-Path $Raw 'modanet2018_instances_val.json'
$ImageZip = Join-Path $DataRoot 'images.zip'
$SubsetZip = Join-Path $DataRoot 'modanet-course-subset.zip'
$Processed = Join-Path $Root 'data\processed'
$Manifest = Join-Path $Processed 'manifest.json'
if (-not (Test-Path -LiteralPath $TrainJson)) {
    curl.exe -L --fail --ssl-no-revoke --retry 15 --retry-all-errors -C - `
        -o $TrainJson 'https://media.githubusercontent.com/media/eBay/modanet/master/annotations/modanet2018_instances_train.json'
}
if (-not (Test-Path -LiteralPath $ValJson)) {
    curl.exe -L --fail --ssl-no-revoke --retry 15 --retry-all-errors -C - `
        -o $ValJson 'https://media.githubusercontent.com/media/eBay/modanet/master/annotations/modanet2018_instances_val.json'
}
if (-not (Test-Path -LiteralPath $Manifest)) {
    if ((Test-Path -LiteralPath $SubsetZip) -and $Train -eq 1000 -and $Val -eq 200 -and $Test -eq 200 -and $Seed -eq 42) {
        Expand-Archive -LiteralPath $SubsetZip -DestinationPath $Processed -Force
    } else {
        if (-not (Test-Path -LiteralPath $ImageZip)) {
            curl.exe -L --fail --ssl-no-revoke --retry 15 --retry-all-errors -C - `
                -o $ImageZip 'https://github.com/cad0p/maskrcnn-modanet/releases/download/v0.9/images.zip'
        }
        & $Python (Join-Path $Root 'prepare_from_archive.py') `
            --annotations $TrainJson --image-archive $ImageZip `
            --output-dir $Processed --train $Train --val $Val --test $Test --seed $Seed
    }
}
& $Python (Join-Path $Root 'summarize_dataset.py') `
    --images (Join-Path $Root 'data\processed\images') --annotations $TrainJson `
    --manifest (Join-Path $Root 'data\processed\manifest.json') `
    --output-dir (Join-Path $Root 'data\processed\audit') --verify-hashes
