$ErrorActionPreference = "Stop"

$ArchiveUrl = if ($env:VIDSTD_ARCHIVE_URL) {
    $env:VIDSTD_ARCHIVE_URL
} else {
    "https://github.com/ADEL-MAHMOUD10/VIDSTD/archive/refs/heads/main.zip"
}
$InstallFull = ($env:VIDSTD_FULL -eq "1" -or $env:VIDSTD_FULL -eq "true")
$PkgSpec = if ($InstallFull) { "imgstd[full] @ $ArchiveUrl" } else { $ArchiveUrl }

Write-Host "[*] Installing IMGSTD / VIDSTD..." -ForegroundColor Cyan

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[*] 'uv' not found - installing uv (handles Python and isolated CLI automatically)..." -ForegroundColor Cyan
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "Failed to locate 'uv' after installation. Please restart PowerShell and re-run."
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

if ($env:IMGSTD_ORT_CPU_ONLY -ne "1") {
    $ToolDir = (uv tool dir 2>$null | Select-Object -First 1)
    if ($ToolDir) {
        $ToolPy = Join-Path $ToolDir "imgstd\Scripts\python.exe"
        if (Test-Path $ToolPy) {
            $HasNvidia = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
            $GpuNames = ((Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name) -join ";")
            if ($HasNvidia -or ($GpuNames -match "NVIDIA")) {
                Write-Host "[*] NVIDIA GPU detected - enabling onnxruntime-gpu..." -ForegroundColor Cyan
                & uv pip uninstall --python $ToolPy onnxruntime *>$null
                & uv pip install --python $ToolPy --upgrade "onnxruntime-gpu>=1.18.0"
            } elseif ($GpuNames -match "AMD|Radeon") {
                Write-Host "[*] AMD GPU detected - enabling onnxruntime-directml..." -ForegroundColor Cyan
                & uv pip uninstall --python $ToolPy onnxruntime *>$null
                & uv pip install --python $ToolPy --upgrade "onnxruntime-directml>=1.18.0"
            }
        }
    }
}

Write-Host "[*] Running initial model setup and environment doctor..." -ForegroundColor Cyan
& $VidstdBin setup
if ($LASTEXITCODE -ne 0) {
    throw "vidstd setup failed with exit code $LASTEXITCODE."
}
& $VidstdBin doctor
if ($LASTEXITCODE -ne 0) {
    throw "vidstd doctor failed with exit code $LASTEXITCODE."
}

Write-Host "[+] Done! Open a new terminal (or run '$VidstdBin --help') to get started." -ForegroundColor Green
