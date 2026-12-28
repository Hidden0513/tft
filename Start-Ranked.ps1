param([switch]$CheckOnly, [string]$Python, [switch]$Guided)
$ErrorActionPreference = 'Stop'
$clients = @(Get-Process -Name 'TFTClient-Win64-Shipping' -ErrorAction SilentlyContinue |
    Where-Object { $_.MainWindowHandle -ne 0 -and $_.MainWindowTitle.Trim() -eq 'TFT' })
if ($clients.Count -ne 1 -and -not $CheckOnly) { throw 'Open one standalone TFT window before starting.' }
$handle = if ($clients.Count -eq 1) { $clients[0].MainWindowHandle.ToInt64() } else { $null }

# Interpreter selection: -Python / $env:TFT_PYTHON first, then py launcher (3.12 preferred because the
# embedded .cuda/.onnx_gpu/.deps are cp312 builds), then PATH python.exe excluding the WindowsApps stub.
# Each candidate must pass `tft_runtime.py` probe (torch+CUDA, cv2, ultralytics, mss, OCR ...).
function Get-PythonCandidates {
    $list = New-Object System.Collections.Generic.List[string]
    foreach ($item in @($Python, $env:TFT_PYTHON)) { if ($item) { $list.Add($item) } }
    $launcher = Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($launcher) {
        $found = @()
        foreach ($line in @(& $launcher.Source -0p 2>$null)) {
            if ("$line" -match '^\s*-(?:V:)?(\d+)\.(\d+)\S*\s+\*?\s*(.+?\.exe)\s*$') {
                $found += [pscustomobject]@{ Major = [int]$Matches[1]; Minor = [int]$Matches[2]; Path = $Matches[3] }
            }
        }
        $found | Sort-Object @{ Expression = { -not ($_.Major -eq 3 -and $_.Minor -eq 12) } },
            @{ Expression = { $_.Major * 100 + $_.Minor }; Descending = $true } |
            ForEach-Object { $list.Add($_.Path) }
    }
    Get-Command python.exe -CommandType Application -All -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -notmatch '\\WindowsApps\\' } | ForEach-Object { $list.Add($_.Source) }
    $list | Where-Object { $_ -and (Test-Path $_) } | Select-Object -Unique
}

function Test-TftPython([string]$Exe) {
    $ErrorActionPreference = 'Continue'
    Push-Location $PSScriptRoot
    try { $text = @(& $Exe -X utf8 tft_runtime.py cuda 2>&1 | ForEach-Object { "$_" }) -join "`n"; $code = $LASTEXITCODE }
    finally { Pop-Location }
    [pscustomobject]@{ Path = $Exe; Ok = ($code -eq 0); Report = $text.Trim() }
}

$checked = @()
$selected = $null
foreach ($candidate in Get-PythonCandidates) {
    $result = Test-TftPython $candidate
    $checked += $result
    if ($result.Ok) { $selected = $result; break }
}
$python = if ($selected) { $selected.Path } else { $null }

$processes = @(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'")
$agents = @($processes | Where-Object { $_.CommandLine -match 'pc_tft_fly_v3_yolo\.py\b' })
$displays = @($processes | Where-Object { $_.CommandLine -match 'tft_flylock_ui\.py\b' })
if ($CheckOnly) {
    foreach ($result in $checked) { Write-Output ("[{0}] {1}`n{2}" -f $(if ($result.Ok) { 'OK' } else { 'NG' }), $result.Path, $result.Report) }
    [pscustomobject]@{ Window = $handle; Python = $python; Agents = $agents.Count; Dashboards = $displays.Count }
    return
}
if (-not $python) {
    $detail = ($checked | ForEach-Object { "$($_.Path)`n$($_.Report)" }) -join "`n"
    throw "No usable Python found (needs torch CUDA, ultralytics, mss, OCR). Install Python 3.12 or pass -Python <path>.`n$detail"
}
if ($agents.Count) { throw 'A TFT agent is already running.' }
Write-Output "Python: $python`n$($selected.Report)"
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
function Start-TftWorker([string]$ScriptFile,[string]$Options) {
    $log = Join-Path $PSScriptRoot "$ScriptFile.$stamp"
    Start-Process -FilePath $python -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru -ArgumentList "-X utf8 -u $ScriptFile.py --device cuda $Options" -RedirectStandardOutput "$log.log" -RedirectStandardError "$log.err.log"
}
if (-not $displays.Count) { Start-TftWorker 'tft_flylock_ui' '--no-yolo' }
$brain = if ($Guided) { '--brain ppo' } else { '--brain ppo --autonomous' }
Start-TftWorker 'pc_tft_fly_v3_yolo' "--ranked --normal-session $handle $brain"
Write-Output 'Keep TFT in the foreground. F6 stops control. F9 exits. Dashboard http://127.0.0.1:8765/'
