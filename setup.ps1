# One-time setup: creates .venv and installs everything.
# If PowerShell blocks scripts, run once in this window:  Set-ExecutionPolicy -Scope Process Bypass
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python was not found. Install Python 3.11 or 3.12 from python.org and tick 'Add to PATH'."
}
if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment..." -ForegroundColor Cyan
    python -m venv .venv
}
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt -r requirements-dev.txt
Write-Host "`nSetup complete. Next: .\test.ps1  then  .\run.ps1" -ForegroundColor Green
