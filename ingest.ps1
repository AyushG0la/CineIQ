# Fills the catalog with movies AND TV series, with posters, from TMDB.
#   .\ingest.ps1                          -> about 800 Hollywood + 500 Bollywood movies (a few minutes)
#   .\ingest.ps1 -Hollywood 0 -Bollywood 0 -Series 10   -> only series: up to 200 per language
#                                         (English, Hindi, Tamil, Telugu, Malayalam, Korean, anime, Spanish, Turkish, German, French)
#   .\ingest.ps1 -Hollywood 250 -Bollywood 100   -> up to 5000 + 2000 movies (much longer)
#   .\ingest.ps1 -Hollywood 0 -Bollywood 0 -FromYear 2020 -ToYear 2026   -> the most-voted movies and series of 2020-2026
#                                         (-YearMovies / -YearSeries = pages of 20 per year, default 25 and 10)
# Safe to stop with Ctrl+C and run again: movies already saved are skipped.
param(
    [int]$Hollywood = 40,
    [int]$Bollywood = 25,
    [int]$Series = 0,
    [int]$FromYear = 0,
    [int]$ToYear = 0,
    [int]$YearMovies = 25,
    [int]$YearSeries = 10,
    [string]$ApiKey = $env:TMDB_API_KEY
)
Set-Location $PSScriptRoot
if (-not $ApiKey) {
    $ApiKey = Read-Host "Paste your TMDB API key (v3 'API Key' or the long 'Read Access Token')"
}
$env:TMDB_API_KEY = $ApiKey.Trim()
& .\.venv\Scripts\python.exe scripts\ingest_tmdb.py --hollywood $Hollywood --bollywood $Bollywood --series $Series --from-year $FromYear --to-year $ToYear --year-movie-pages $YearMovies --year-series-pages $YearSeries
