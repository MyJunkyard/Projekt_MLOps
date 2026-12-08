# scripts/probe_store_fetch.ps1 — one run of the ENTSO-E availability probe.
#
# Fetches the last two days of ENTSO-E actuals into the information store
# (serving.forecast.store_dir of configs/production.yaml). Run every 15 minutes
# around the decision time; scripts/availability_report.py then turns the
# store's first-seen times into publication-lag statistics.
#
# The API key is read by the pipeline from secrets/entsoe_api_token.txt
# (ENTSOE_API_TOKEN_FILE); ENTSOE_API_KEY is cleared so exactly one source is
# set. Output is appended to logs/store_probe.log.
#
# Register (Windows Task Scheduler, every 15 min from 09:30 for 3 h 15 min):
#   schtasks /Create /TN "energy-forecast-store-probe" /SC DAILY /ST 09:30 /RI 15 /DU 03:15 `
#     /TR "powershell -NoProfile -ExecutionPolicy Bypass -File <repo>\scripts\probe_store_fetch.ps1"
# Remove:
#   schtasks /Delete /TN "energy-forecast-store-probe" /F

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$env:ENTSOE_API_TOKEN_FILE = Join-Path $repo "secrets\entsoe_api_token.txt"
Remove-Item Env:ENTSOE_API_KEY -ErrorAction SilentlyContinue
$env:MLFLOW_DISABLE_AGENT_HINT = "1"

$log = Join-Path $repo "logs\store_probe.log"
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
$stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Add-Content -Path $log -Value "=== probe run $stamp" -Encoding utf8

$python = Join-Path $repo ".venv\Scripts\python.exe"
# Through cmd: Windows PowerShell 5.1 turns a native command's stderr (the
# pipeline logs there) into errors, which "Stop" would make fatal.
cmd /c "`"$python`" -m src --config configs/production.yaml store fetch --actuals --days 2 >> `"$log`" 2>&1"
$code = $LASTEXITCODE
Add-Content -Path $log -Value "=== exit $code" -Encoding utf8
exit $code
