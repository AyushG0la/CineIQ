# Runs the automated tests.
Set-Location $PSScriptRoot
& .\.venv\Scripts\python.exe -m pytest -q @args
