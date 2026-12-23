param(
    [string]$Output = 'D:\fashion-instance-data\modanet\images.zip',
    [long]$TotalBytes = 2115906618,
    [int]$ChunkMiB = 8,
    [int]$Workers = 24
)
$ErrorActionPreference = 'Stop'
$Urls = @(
    'https://gh-proxy.com/https://github.com/cad0p/maskrcnn-modanet/releases/download/v0.9/images.zip',
    'https://ghproxy.net/https://github.com/cad0p/maskrcnn-modanet/releases/download/v0.9/images.zip'
)
$Parent = Split-Path -Parent $Output
$Parts = Join-Path $Parent 'images-parts'
New-Item -ItemType Directory -Force -Path $Parent, $Parts | Out-Null
$Chunk = $ChunkMiB * 1MB
$Jobs = [System.Collections.Generic.List[object]]::new()
for ($Start = 0L; $Start -lt $TotalBytes; $Start += $Chunk) {
    $End = [Math]::Min($Start + $Chunk - 1, $TotalBytes - 1)
    $Index = [int]($Start / $Chunk)
    $Jobs.Add([pscustomobject]@{
        Index = $Index; Start = $Start; End = $End; Expected = $End - $Start + 1
        Path = Join-Path $Parts ('part_{0:D4}' -f $Index)
        Url = $Urls[$Index % $Urls.Count]
    })
}
$Pending = $Jobs | Where-Object { -not (Test-Path -LiteralPath $_.Path) -or (Get-Item -LiteralPath $_.Path).Length -ne $_.Expected }
Write-Output "chunks=$($Jobs.Count) pending=$($Pending.Count) workers=$Workers"
$Pending | ForEach-Object -Parallel {
    $Job = $_
    $Range = "bytes=$($Job.Start)-$($Job.End)"
    & curl.exe -L --fail --ssl-no-revoke --silent --show-error `
        --connect-timeout 20 --max-time 360 --retry 8 --retry-delay 2 --retry-all-errors `
        -H "Range: $Range" -o $Job.Path $Job.Url
    if ($LASTEXITCODE -ne 0) { throw "curl failed for part $($Job.Index)" }
    $Actual = (Get-Item -LiteralPath $Job.Path).Length
    if ($Actual -ne $Job.Expected) { throw "part $($Job.Index) length $Actual != $($Job.Expected)" }
    Write-Output "completed part $($Job.Index) bytes=$Actual"
} -ThrottleLimit $Workers

$Temporary = "$Output.joining"
$Destination = [System.IO.File]::Open($Temporary, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write)
try {
    foreach ($Job in $Jobs) {
        $Bytes = [System.IO.File]::ReadAllBytes($Job.Path)
        if ($Bytes.LongLength -ne $Job.Expected) { throw "bad part length at join: $($Job.Index)" }
        $Destination.Write($Bytes, 0, $Bytes.Length)
    }
} finally {
    $Destination.Dispose()
}
if ((Get-Item -LiteralPath $Temporary).Length -ne $TotalBytes) { throw 'joined file length mismatch' }
Move-Item -LiteralPath $Temporary -Destination $Output -Force
$Hash = Get-FileHash -LiteralPath $Output -Algorithm SHA256
$Hash | Format-List
Write-Output "download complete: $Output"
