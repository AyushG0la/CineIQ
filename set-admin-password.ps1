# Creates the admin password and saves it in .streamlit\secrets.toml (git-ignored, never published).
#   .\set-admin-password.ps1                 -> generates a strong random password and shows it once
#   .\set-admin-password.ps1 -Password "..." -> uses a password you choose (12+ characters)
# Other lines already in secrets.toml (like your TMDB key) are kept.
param([string]$Password)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$generated = $false
if (-not $Password) {
    $bytes = New-Object byte[] 18
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
    $rng.GetBytes($bytes)
    $Password = [Convert]::ToBase64String($bytes)   # 24 random characters (letters, digits, + / =)
    $generated = $true
}
if ($Password.Length -lt 12) { throw "Use at least 12 characters." }
if ($Password -match '["\\]') { throw 'The password must not contain " or \ characters.' }

New-Item -ItemType Directory -Force -Path ".streamlit" | Out-Null
$file = Join-Path $PSScriptRoot ".streamlit\secrets.toml"
$lines = @()
if (Test-Path $file) {
    $lines = @(Get-Content $file | Where-Object { $_ -notmatch '^\s*ADMIN_PASSWORD\s*=' })
}
$lines += ('ADMIN_PASSWORD = "' + $Password + '"')
# Write as UTF-8 WITHOUT a BOM: Windows PowerShell's Set-Content would add one and break the TOML reader.
[System.IO.File]::WriteAllLines($file, [string[]]$lines, (New-Object System.Text.UTF8Encoding $false))

Write-Host "Saved to $file" -ForegroundColor Green
if ($generated) {
    Write-Host "`nYour admin password (copy it into a password manager now; it is not shown again):" -ForegroundColor Yellow
    Write-Host $Password -ForegroundColor White
}
Write-Host "`nNext: .\admin.ps1"
