# Creates / updates the development Python environment outside Yandex.Disk.
$ErrorActionPreference = "Stop"
$venv = Join-Path $env:LOCALAPPDATA "OpticalCompassDev\venv"
$py   = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $py)) {
    py -3.12 -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw "Python 3.12 is required (winget install Python.Python.3.12)" }
    & $py -m pip install --upgrade pip
}
& $py -m pip install -r (Join-Path $PSScriptRoot "requirements-dev.txt")
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
Write-Host "Development environment ready: $venv"
