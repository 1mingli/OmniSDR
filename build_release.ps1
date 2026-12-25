# OmniSDR Windows Portable Release Builder (PyInstaller --onedir + librtlsdr DLLs -> ZIP)
param(
    [string]$Version = "",
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

# 1. Locate Python interpreter (override -> CONDA_PREFIX -> radioconda -> .venv -> PATH)
if (-not $PythonExe) {
    $rawCandidates = @()
    if ($env:OMNISDR_PYTHON) { $rawCandidates += $env:OMNISDR_PYTHON }
    if ($env:CONDA_PREFIX) { $rawCandidates += (Join-Path $env:CONDA_PREFIX "python.exe") }
    $rawCandidates += @(
        (Join-Path $env:USERPROFILE "radioconda\python.exe"),
        (Join-Path $env:LOCALAPPDATA "radioconda\python.exe"),
        (Join-Path $env:PROGRAMDATA "radioconda\python.exe"),
        (Join-Path $Root ".venv\Scripts\python.exe")
    )
    $candidates = @($rawCandidates | Where-Object { $_ -and (Test-Path $_) })
    if ($candidates.Count -gt 0) {
        $PythonExe = $candidates[0]
    } else {
        $PythonExe = (Get-Command python).Source
    }
}
Write-Host "[1/5] Python: $PythonExe" -ForegroundColor Cyan
$PyDir = Split-Path -Parent $PythonExe
$PyLibBin = Join-Path $PyDir "Library\bin"
if (Test-Path $PyLibBin) {
    $env:PATH = "$PyDir;$PyLibBin;$env:PATH"
}

# Ensure icon exists
$IconPath = Join-Path $Root "assets\omnisdr.ico"
if (-not (Test-Path $IconPath)) {
    & $PythonExe (Join-Path $Root "packaging\make_icon.py")
}

# 2. Verify PyInstaller
& $PythonExe -c "import PyInstaller" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller 未安装，请先运行: `"$PythonExe`" -m pip install pyinstaller"
}

# 3. Clean old build/dist and run PyInstaller
Write-Host "[2/5] Building OmniSDR.exe via PyInstaller..." -ForegroundColor Cyan
$BuildDir = Join-Path $Root "build"
$DistDir = Join-Path $Root "dist"
$AppOut = Join-Path $DistDir "OmniSDR"
if (Test-Path $BuildDir) { Remove-Item -Recurse -Force $BuildDir }
if (Test-Path $AppOut) { Remove-Item -Recurse -Force $AppOut }

& $PythonExe -m PyInstaller --noconfirm --clean (Join-Path $Root "packaging\omnisdr.spec")
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed (exit $LASTEXITCODE)"
}

# 4. Bundle rtlsdr.dll + libusb-1.0.dll into dist/OmniSDR/bin/
Write-Host "[3/5] Bundling librtlsdr runtime DLLs..." -ForegroundColor Cyan
$PyDir = Split-Path -Parent $PythonExe
$rawDllDirs = @()
if ($env:RTLSDR_DLL_DIR) { $rawDllDirs += $env:RTLSDR_DLL_DIR }
$rawDllDirs += @(
    (Join-Path $PyDir "Library\bin"),
    (Join-Path $Root "bin"),
    (Join-Path $env:USERPROFILE "radioconda\Library\bin")
)
$DllSearchDirs = @($rawDllDirs | Where-Object { $_ -and (Test-Path $_) })

$BinOut = Join-Path $AppOut "bin"
New-Item -ItemType Directory -Force -Path $BinOut | Out-Null
$FoundRtl = $false
foreach ($d in $DllSearchDirs) {
    $rtl = Join-Path $d "rtlsdr.dll"
    if (Test-Path $rtl) {
        Copy-Item -Force $rtl (Join-Path $BinOut "rtlsdr.dll")
        $FoundRtl = $true
        $libusb = Join-Path $d "libusb-1.0.dll"
        if (Test-Path $libusb) {
            Copy-Item -Force $libusb (Join-Path $BinOut "libusb-1.0.dll")
        }
        Write-Host "  Copied rtlsdr.dll & libusb-1.0.dll from $d" -ForegroundColor Green
        break
    }
}
if (-not $FoundRtl) {
    Write-Warning "rtlsdr.dll not found automatically; place rtlsdr.dll and libusb-1.0.dll in dist\OmniSDR\bin\ before distributing."
}

# Copy documentation files into portable folder
foreach ($doc in @("README.md", "LICENSE")) {
    $src = Join-Path $Root $doc
    if (Test-Path $src) { Copy-Item -Force $src (Join-Path $AppOut $doc) }
}

# 5. Create portable ZIP archive for GitHub Releases
Write-Host "[4/5] Compressing portable ZIP..." -ForegroundColor Cyan
$ZipName = if ($Version) { "OmniSDR-$Version-win64-portable.zip" } else { "OmniSDR-win64-portable.zip" }
$ZipPath = Join-Path $DistDir $ZipName
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
Compress-Archive -Path $AppOut -DestinationPath $ZipPath -CompressionLevel Optimal

$ZipMB = [math]::Round((Get-Item $ZipPath).Length / 1MB, 2)
$DirMB = [math]::Round(((Get-ChildItem -Recurse -File $AppOut | Measure-Object -Property Length -Sum).Sum / 1MB), 2)
Write-Host "[5/5] Done!" -ForegroundColor Green
Write-Host "  Folder : $AppOut ($DirMB MB)"
Write-Host "  ZIP    : $ZipPath ($ZipMB MB)"
