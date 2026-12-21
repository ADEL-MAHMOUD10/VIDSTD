param(
    [switch]$Full,
    [string]$RepoUrl = "https://github.com/ADEL-MAHMOUD10/VIDSTD.git"
)

$ErrorActionPreference = "Stop"
$PkgSpec = if ($Full) { "imgstd[full] @ git+$RepoUrl" } else { "git+$RepoUrl" }

Write-Host "[*] Installing IMGSTD / VIDSTD..." -ForegroundColor Cyan

if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv tool install --force $PkgSpec
    $VidstdBin = (Get-Command vidstd -ErrorAction SilentlyContinue).Source
    if (-not $VidstdBin) { $VidstdBin = "vidstd" }
} else {
    $InstallHome = Join-Path $env:USERPROFILE ".imgstd"
    $VenvDir = Join-Path $InstallHome "venv"
    $PythonBin = if (Get-Command py -ErrorAction SilentlyContinue) { "py" } else { "python" }

    & $PythonBin -m venv $VenvDir
    $VenvPy = Join-Path $VenvDir "Scripts\python.exe"
    $VidstdBin = Join-Path $VenvDir "Scripts\vidstd.exe"

    & $VenvPy -m pip install --upgrade pip
    & $VenvPy -m pip install $PkgSpec

    Write-Host "[i] Installed into $VenvDir\Scripts (add it to PATH to run 'vidstd' globally)." -ForegroundColor Yellow
}

Write-Host "[*] Running initial model setup & environment doctor..." -ForegroundColor Cyan
& $VidstdBin setup
& $VidstdBin doctor

Write-Host "[+] Done! Run 'vidstd --help' to get started." -ForegroundColor Green
