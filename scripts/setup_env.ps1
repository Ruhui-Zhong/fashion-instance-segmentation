$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $Python)) {
    py -3.11 -m venv (Join-Path $Root '.venv')
}
& $Python -m pip install --upgrade pip
& $Python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
& $Python -m pip install -r (Join-Path $Root 'requirements.txt')
& $Python (Join-Path $Root 'scripts\check_setup.py')
