# Run this ONCE after updating to the version with Ask CineIQ / Browse / Where to watch.
# It fills in language and vote counts for movies you imported earlier (needed for "Bollywood", "Hindi", etc.).
# Safe to stop with Ctrl+C and run again.
param([string]$ApiKey = $env:TMDB_API_KEY)
Set-Location $PSScriptRoot
if (-not $ApiKey) {
    $ApiKey = Read-Host "Paste your TMDB API key"
}
$env:TMDB_API_KEY = $ApiKey.Trim()
& .\.venv\Scripts\python.exe scripts\ingest_tmdb.py --refresh
