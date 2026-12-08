# Starts the ADMIN dashboard (separate from the public site) at http://localhost:8502
# It only listens on this computer (127.0.0.1), so nobody else on your network can open it.
# First time: run .\set-admin-password.ps1 to create the password.
Set-Location $PSScriptRoot
Write-Host "Admin dashboard: http://localhost:8502   (Ctrl+C to stop)" -ForegroundColor Cyan
& .\.venv\Scripts\python.exe -m streamlit run admin_app.py --server.port 8502 --server.address 127.0.0.1
