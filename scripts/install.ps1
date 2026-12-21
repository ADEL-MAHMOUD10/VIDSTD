$ErrorActionPreference = "Stop"

$ArchiveUrl = if ($env:VIDSTD_ARCHIVE_URL) {
    $env:VIDSTD_ARCHIVE_URL
} else {
    "https://github.com/ADEL-MAHMOUD10/VIDSTD/archive/refs/heads/main.zip"
}
$InstallFull = ($env:VIDSTD_FULL -eq "1" -or $env:VIDSTD_FULL -eq "true")
$PkgSpec = if ($InstallFull) { "imgstd[full] @ $ArchiveUrl" } else { $ArchiveUrl }

Write-Host "[*] Installing IMGSTD / VIDSTD..." -ForegroundColor Cyan

# Ensure uv is installed (uv bootstraps Python automatically with zero prerequisites, no git/Python needed)
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[*] 'uv' not found — installing uv (handles Python & isolated CLI automatically)..." -ForegroundColor Cyan
    Invoke-RestMethod "https://astral.sh/uv/install.ps1" | Invoke-Expression
    $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "Failed to locate 'uv' after installation. Please restart PowerShell or install Python 3.10+ from https://www.python.org/downloads/."
}

uv tool install --force --python 3.12 $PkgSpec
uv tool update-shell 2>$null | Out-Null

$LocalBin = Join-Path $env:USERPROFILE ".local\bin"
if (Test-Path $LocalBin) {
    $env:Path = "$LocalBin;$env:Path"
}

$VidstdCmd = Get-Command vidstd -ErrorAction SilentlyContinue
$VidstdBin = if ($VidstdCmd) { $VidstdCmd.Source } else { Join-Path $LocalBin "vidstd.exe" }

if (-not (Test-Path $VidstdBin)) {
    throw "vidstd executable not found at $VidstdBin after installation."
}

Write-Host "[*] Running initial model setup & environment doctor..." -ForegroundColor Cyan
& $VidstdBin setup
& $VidstdBin doctor

Write-Host "[+] Done! Open a new terminal (or run '$VidstdBin --help') to get started." -ForegroundColor Green
