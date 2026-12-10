# scripts/run_forecast.ps1 — the day-ahead forecast before the 12:00 gate closure.
#
# Runs `python -m src forecast` (tomorrow, live inputs, the champion of
# serving.default_model_type, configs/production.yaml): store fetch, input
# snapshot, coverage, forecast, log under data/serving/. Exit code 3 means the
# inputs are not complete yet (e.g. the load forecast is not published): the
# run is retried every -RetryMinutes up to -Attempts times, so the last try
# still ends before the gate closure. Any other failure stops at once.
#
# The local stand-in for the daily DAG (WS6). The API key is read from
# secrets/entsoe_api_token.txt (ENTSOE_API_TOKEN_FILE); ENTSOE_API_KEY is
# cleared so exactly one source is set. Output: logs/forecast_live.log.
#
# Register (Windows Task Scheduler), e.g. once:
#   $a = New-ScheduledTaskAction -Execute powershell -Argument "-NoProfile -ExecutionPolicy Bypass -File <repo>\scripts\run_forecast.ps1"
#   Register-ScheduledTask -TaskName energy-forecast-live -Action $a -Trigger (New-ScheduledTaskTrigger -Once -At "2026-12-10 10:30")
# Remove:
#   schtasks /Delete /TN "energy-forecast-live" /F

param(
    [int]$Attempts = 3,
    [int]$RetryMinutes = 15
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$env:ENTSOE_API_TOKEN_FILE = Join-Path $repo "secrets\entsoe_api_token.txt"
Remove-Item Env:ENTSOE_API_KEY -ErrorAction SilentlyContinue
$env:MLFLOW_DISABLE_AGENT_HINT = "1"

$log = Join-Path $repo "logs\forecast_live.log"
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
$python = Join-Path $repo ".venv\Scripts\python.exe"

$code = 1
for ($attempt = 1; $attempt -le $Attempts; $attempt++) {
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -Path $log -Value "=== forecast attempt $attempt/$Attempts $stamp" -Encoding utf8
    # Through cmd: Windows PowerShell 5.1 turns a native command's stderr (the
    # pipeline logs there) into errors, which "Stop" would make fatal.
    cmd /c "`"$python`" -m src --config configs/production.yaml forecast >> `"$log`" 2>&1"
    $code = $LASTEXITCODE
    Add-Content -Path $log -Value "=== exit $code" -Encoding utf8
    if ($code -ne 3 -or $attempt -eq $Attempts) { break }
    Start-Sleep -Seconds (60 * $RetryMinutes)
}
exit $code
