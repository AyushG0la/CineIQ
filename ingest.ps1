# Fills the catalog with Hollywood (English) and Bollywood (Hindi) movies, with posters, from TMDB.
#   .\ingest.ps1                          -> about 800 Hollywood + 500 Bollywood (a few minutes)
#   .\ingest.ps1 -Hollywood 250 -Bollywood 100   -> up to 5000 + 2000 (much longer)
# Safe to stop with Ctrl+C and run again: movies already saved are skipped.
param(
    [int]$Hollywood = 40,
    [int]$Bollywood = 25,
    [string]$ApiKey = $env:TMDB_API_KEY
)
Set-Location $PSScriptRoot
if (-not $ApiKey) {
    $ApiKey = Read-Host "Paste your TMDB API key (v3 'API Key' or the long 'Read Access Token')"
}
$env:TMDB_API_KEY = $ApiKey.Trim()
& .\.venv\Scripts\python.exe scripts\ingest_tmdb.py --hollywood $Hollywood --bollywood $Bollywood
