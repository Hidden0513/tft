@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if not exist "reports\auto_exp" mkdir "reports\auto_exp"

if defined ANTIGRAVITY_LS_ADDRESS if defined ANTIGRAVITY_CSRF_TOKEN (
    > "reports\auto_exp\session.env" (
        echo ANTIGRAVITY_LS_ADDRESS=%ANTIGRAVITY_LS_ADDRESS%
        echo ANTIGRAVITY_CSRF_TOKEN=%ANTIGRAVITY_CSRF_TOKEN%
    )
    echo [Start-FullAuto] Refreshed reports\auto_exp\session.env
) else if exist "reports\auto_exp\session.env" (
    echo [Start-FullAuto] Using existing reports\auto_exp\session.env
) else (
    echo [Start-FullAuto] WARNING: reports\auto_exp\session.env not found; agentapi work-orders require Antigravity env vars.
)

powershell.exe -NoProfile -Command "if (Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
if "%ERRORLEVEL%" neq "0" (
    echo [Start-FullAuto] Starting FLYLOCK dashboard on http://127.0.0.1:8765/ ...
    start "TFT-FLYLOCK Dashboard" /min python -X utf8 -u tft_flylock_ui.py --no-yolo
    timeout /t 2 /nobreak >nul
) else (
    echo [Start-FullAuto] Dashboard already listening on port 8765.
)

start "" "http://127.0.0.1:8765/"
echo [Start-FullAuto] Opened http://127.0.0.1:8765/ - Click [啟動全自動實戰循環] to begin.
