param(
    [switch]$SkipInstaller,
    [switch]$Lite
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== CleanFrame-AI Windows Build ===" -ForegroundColor Cyan

# 1. Stage FFmpeg binaries into vendor\bin
$vendorBin = Join-Path $PSScriptRoot "vendor\bin"
New-Item -ItemType Directory -Force -Path $vendorBin | Out-Null

$ffmpegCmd = Get-Command ffmpeg -ErrorAction SilentlyContinue
$ffprobeCmd = Get-Command ffprobe -ErrorAction SilentlyContinue
if ($ffmpegCmd) {
    Copy-Item -Force $ffmpegCmd.Source (Join-Path $vendorBin "ffmpeg.exe")
    Write-Host "[OK] Staged ffmpeg.exe" -ForegroundColor Green
} else {
    Write-Warning "ffmpeg.exe not found on PATH; users will need FFmpeg installed separately."
}
if ($ffprobeCmd) {
    Copy-Item -Force $ffprobeCmd.Source (Join-Path $vendorBin "ffprobe.exe")
    Write-Host "[OK] Staged ffprobe.exe" -ForegroundColor Green
}

# 2. Configure BUNDLE_LAMA (use -Lite to build smaller exe that downloads model on first use)
if ($Lite) {
    $env:BUNDLE_LAMA = "0"
    Write-Host "[INFO] Lite build: LaMa ONNX model will download on first run." -ForegroundColor Yellow
} else {
    $env:BUNDLE_LAMA = "1"
    if (Test-Path (Join-Path $PSScriptRoot "models\lama_fp32.onnx")) {
        Write-Host "[OK] Full offline build: bundling models\lama_fp32.onnx" -ForegroundColor Green
    } else {
        Write-Warning "models\lama_fp32.onnx not found; building without bundled model."
    }
}

# 3. Clean previous dist\CleanFrame-AI & build with PyInstaller
if (Test-Path "dist\CleanFrame-AI") { Remove-Item -Recurse -Force "dist\CleanFrame-AI" }
if (Test-Path "build\CleanFrame-AI") { Remove-Item -Recurse -Force "build\CleanFrame-AI" }

$pyinstallerExe = Join-Path $PSScriptRoot ".venv\Scripts\pyinstaller.exe"
if (-not (Test-Path $pyinstallerExe)) {
    $cmd = Get-Command pyinstaller -ErrorAction SilentlyContinue
    if ($cmd) { $pyinstallerExe = $cmd.Source } else { throw "pyinstaller not found." }
}
& $pyinstallerExe --noconfirm "CleanFrame-AI.spec"
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed with exit code $LASTEXITCODE"
}
Write-Host "[OK] Built dist\CleanFrame-AI\CleanFrame-AI.exe" -ForegroundColor Green

# 4. Build Windows Installer using Inno Setup 6 (if installed)
if (-not $SkipInstaller) {
    $isccCandidates = @(
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe",
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
    )
    $iscc = $isccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $iscc) {
        $cmd = Get-Command iscc -ErrorAction SilentlyContinue
        if ($cmd) { $iscc = $cmd.Source }
    }

    if ($iscc) {
        New-Item -ItemType Directory -Force -Path "dist\installer" | Out-Null
        & $iscc "installer.iss"
        if ($LASTEXITCODE -ne 0) {
            throw "Inno Setup failed with exit code $LASTEXITCODE"
        }
        Write-Host "[OK] Windows Installer ready in dist\installer\" -ForegroundColor Green
    } else {
        Write-Warning "Inno Setup 6 (ISCC.exe) not found. Skipping installer step."
    }
}
