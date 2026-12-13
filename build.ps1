# Builds release\OpticalCompass-Setup-<version>.exe
# Build folders and the Python environment live outside Yandex.Disk so they are not synced.
$ErrorActionPreference = "Stop"
$root   = $PSScriptRoot
$devDir = Join-Path $env:LOCALAPPDATA "OpticalCompassDev"
$venv   = Join-Path $devDir "venv"
$py     = Join-Path $venv "Scripts\python.exe"
$build  = Join-Path $devDir "build"
$iscc   = Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"
$version = (Select-String -Path "$root\app\main.py" -Pattern 'APP_VERSION = "(.+)"').Matches[0].Groups[1].Value

if (-not (Test-Path $py)) {
    py -3.12 -m venv $venv
    & $py -m pip install --upgrade pip
}
& $py -m pip install -r "$root\requirements.txt"
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

& $py "$root\app\make_icon.py"
if ($LASTEXITCODE -ne 0) { throw "icon generation failed" }

& $py -m PyInstaller --noconfirm --clean --windowed --name OpticalCompass `
    --icon "$root\app\icon.ico" --add-data "$root\app\icon.ico;." `
    --paths "$root\app" `
    --exclude-module tkinter --exclude-module matplotlib `
    --distpath "$build\dist" --workpath "$build\work" --specpath "$build" `
    "$root\app\main.py"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

& $iscc "/DAppVersion=$version" "/DDistDir=$build\dist\OpticalCompass" "/DOutDir=$root\release" "$root\installer.iss"
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
Write-Host "Done: $root\release\OpticalCompass-Setup-$version.exe"
