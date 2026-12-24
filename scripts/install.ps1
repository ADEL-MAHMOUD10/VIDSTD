$ErrorActionPreference = "Stop"

$VidstdVersion = if ($env:VIDSTD_VERSION) { $env:VIDSTD_VERSION.Trim() } else { "v1.2.1" }
$ArchiveUrl = if ($env:VIDSTD_ARCHIVE_URL) {
    $env:VIDSTD_ARCHIVE_URL
} elseif ($VidstdVersion -eq "main") {
    "https://github.com/ADEL-MAHMOUD10/VIDSTD/archive/refs/heads/main.zip"
} elseif ($VidstdVersion -match "^[0-9a-fA-F]{7,40}$") {
    "https://github.com/ADEL-MAHMOUD10/VIDSTD/archive/$VidstdVersion.zip"
} else {
    "https://github.com/ADEL-MAHMOUD10/VIDSTD/archive/refs/tags/$VidstdVersion.zip"
}
$InstallFull = ($env:VIDSTD_FULL -eq "1" -or $env:VIDSTD_FULL -eq "true")
$PkgSpec = if ($InstallFull) { "imgstd[full] @ $ArchiveUrl" } else { $ArchiveUrl }

Write-Host "[*] Installing IMGSTD / VIDSTD ($VidstdVersion)..." -ForegroundColor Cyan

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[*] 'uv' not found - installing uv (handles Python and isolated CLI automatically)..." -ForegroundColor Cyan
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "Failed to locate 'uv' after installation. Please restart PowerShell and re-run."
}

# Ensure ffmpeg is installed (full Gyan.FFmpeg build supports GPU NVDEC / D3D11VA decode)
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    $WingetCmd = Get-Command winget -ErrorAction SilentlyContinue
    if ($WingetCmd) {
        Write-Host "[*] 'ffmpeg' not found - installing Gyan.FFmpeg via winget..." -ForegroundColor Cyan
        $ErrorActionPreference = "Continue"
        & winget install -e --id Gyan.FFmpeg --accept-source-agreements --accept-package-agreements
        $WgLinks = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links"
        if (Test-Path $WgLinks) {
            $env:Path = "$WgLinks;$env:Path"
        }
    } else {
        Write-Host "[*] 'ffmpeg' not found and winget unavailable - 'vidstd setup' will install bundled imageio-ffmpeg fallback." -ForegroundColor Yellow
    }
}

# In PowerShell 5.1, native tools writing progress/info to stderr trigger NativeCommandError under 'Stop'
$ErrorActionPreference = "Continue"
& uv tool install --force --python 3.12 $PkgSpec
if ($LASTEXITCODE -ne 0) {
    throw "uv tool install failed with exit code $LASTEXITCODE."
}
& uv tool update-shell *>$null

$LocalBin = Join-Path $env:USERPROFILE ".local\bin"
if (Test-Path $LocalBin) {
    $env:Path = "$LocalBin;$env:Path"
}

$VidstdCmd = Get-Command vidstd -ErrorAction SilentlyContinue
$VidstdBin = if ($VidstdCmd) { $VidstdCmd.Source } else { Join-Path $LocalBin "vidstd.exe" }

if (-not (Test-Path $VidstdBin)) {
    throw "vidstd executable not found at $VidstdBin after installation."
}

# GPU ORT detection/install (CUDA or DirectML fallback) is handled once inside `vidstd setup`
Write-Host "[*] Running initial model setup, GPU check, and environment doctor..." -ForegroundColor Cyan
$SetupArgs = @("setup")
if ($env:IMGSTD_ORT_CPU_ONLY -eq "1") {
    $SetupArgs += "--cpu-only"
}
& $VidstdBin @SetupArgs
if ($LASTEXITCODE -ne 0) {
    throw "vidstd setup failed with exit code $LASTEXITCODE."
}
& $VidstdBin doctor
if ($LASTEXITCODE -ne 0) {
    throw "vidstd doctor failed with exit code $LASTEXITCODE."
}

Write-Host "[+] Done! Open a new terminal (or run '$VidstdBin --help') to get started." -ForegroundColor Green
