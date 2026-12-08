# Starts the app at http://localhost:8501
# Optional first:  $env:ADMIN_PASSWORD = "secret";  $env:TMDB_API_KEY = "your-key"
Set-Location $PSScriptRoot
& .\.venv\Scripts\python.exe -m streamlit run app.py
