param([switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
$clients = @(Get-Process -Name 'TFTClient-Win64-Shipping' -ErrorAction SilentlyContinue |
    Where-Object { $_.MainWindowHandle -ne 0 -and $_.MainWindowTitle.Trim() -eq 'TFT' })
if ($clients.Count -ne 1) { throw 'Open one standalone TFT window before starting.' }
$handle = $clients[0].MainWindowHandle.ToInt64()
$python = (Get-Command python.exe -CommandType Application | Select-Object -First 1).Source
$processes = @(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'")
$agents = @($processes | Where-Object { $_.CommandLine -match 'pc_tft_fly_v3_yolo\.py\b' })
$displays = @($processes | Where-Object { $_.CommandLine -match 'tft_flylock_ui\.py\b' })
if ($CheckOnly) {
    [pscustomobject]@{ Window = $handle; Python = $python; Agents = $agents.Count; Dashboards = $displays.Count }
    return
}
if ($agents.Count) { throw 'A TFT agent is already running.' }
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
function Start-TftWorker([string]$ScriptFile,[string]$Options) {
    $log = Join-Path $PSScriptRoot "$ScriptFile.$stamp"
    Start-Process -FilePath $python -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru -ArgumentList "-X utf8 -u $ScriptFile.py --device cuda $Options" -RedirectStandardOutput "$log.log" -RedirectStandardError "$log.err.log"
}
if (-not $displays.Count) { Start-TftWorker 'tft_flylock_ui' '' }
Start-TftWorker 'pc_tft_fly_v3_yolo' "--normal-session $handle"
Write-Output 'Keep TFT in the foreground. F6 stops control. F9 exits. Dashboard http://127.0.0.1:8765/'
