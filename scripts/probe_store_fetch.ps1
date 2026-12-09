# scripts/probe_store_fetch.ps1 — one scheduled store fetch (probe or collection).
#
# Runs `python -m src store fetch` into the information store
# (serving.forecast.store_dir of configs/production.yaml). Two scheduled uses:
#
# - The availability probe (defaults): the last two days of ENTSO-E actuals plus
#   the ENTSO-E day-ahead forecasts, every 15 minutes around the decision time;
#   scripts/availability_report.py turns the store's first-seen times into
#   publication-lag statistics. Log: logs/store_probe.log.
# - The evening forecast collection (-Mode forecasts): the ENTSO-E day-ahead
#   forecasts once at 19:00, after the wind/solar forecast of the next day is
#   published (due by 18:00). Log: logs/store_forecasts.log.
#
# The API key is read by the pipeline from secrets/entsoe_api_token.txt
# (ENTSOE_API_TOKEN_FILE); ENTSOE_API_KEY is cleared so exactly one source is
# set.
#
# Register (Windows Task Scheduler):
#   schtasks /Create /TN "energy-forecast-store-probe" /SC DAILY /ST 09:30 /RI 15 /DU 03:15 `
#     /TR "powershell -NoProfile -ExecutionPolicy Bypass -File <repo>\scripts\probe_store_fetch.ps1"
#   schtasks /Create /TN "energy-forecast-store-forecasts" /SC DAILY /ST 19:00 `
#     /TR "powershell -NoProfile -ExecutionPolicy Bypass -File <repo>\scripts\probe_store_fetch.ps1 -Mode forecasts"
# Remove:
#   schtasks /Delete /TN "energy-forecast-store-probe" /F
#   schtasks /Delete /TN "energy-forecast-store-forecasts" /F

param(
    [ValidateSet("probe", "forecasts")]
    [string]$Mode = "probe"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$env:ENTSOE_API_TOKEN_FILE = Join-Path $repo "secrets\entsoe_api_token.txt"
Remove-Item Env:ENTSOE_API_KEY -ErrorAction SilentlyContinue
$env:MLFLOW_DISABLE_AGENT_HINT = "1"

if ($Mode -eq "forecasts") {
    $fetchArgs = "--forecasts"
    $log = Join-Path $repo "logs\store_forecasts.log"
} else {
    $fetchArgs = "--actuals --forecasts --days 2"
    $log = Join-Path $repo "logs\store_probe.log"
}
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
$stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Add-Content -Path $log -Value "=== $Mode run $stamp" -Encoding utf8

$python = Join-Path $repo ".venv\Scripts\python.exe"
# Through cmd: Windows PowerShell 5.1 turns a native command's stderr (the
# pipeline logs there) into errors, which "Stop" would make fatal.
cmd /c "`"$python`" -m src --config configs/production.yaml store fetch $fetchArgs >> `"$log`" 2>&1"
$code = $LASTEXITCODE
Add-Content -Path $log -Value "=== exit $code" -Encoding utf8
exit $code
