@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if not defined ANTIGRAVITY_LS_ADDRESS if exist "reports\auto_exp\session.env" (
    for /f "usebackq tokens=1,* delims==" %%A in ("reports\auto_exp\session.env") do (
        if not "%%A"=="" set "%%A=%%B"
    )
)

echo [Start-AutoRelay] Working dir: %CD%
echo [Start-AutoRelay] Log file: reports\auto_exp\orchestrator.log
python -u scripts\auto_orchestrator.py --mode relay --max-rounds 15 --sleep-sec 15 %*
set "RC=%ERRORLEVEL%"
echo [Start-AutoRelay] Exited with code %RC%
if "%RC%" neq "0" echo Check reports\auto_exp\orchestrator.log for details.
pause
