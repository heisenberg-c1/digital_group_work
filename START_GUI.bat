@echo off
cd /d "%~dp0"

if exist ".venv-gui\Scripts\pythonw.exe" goto run

echo.
echo   [ERROR] .venv-gui not found.
echo   Please run SETUP_GUI.bat first.
echo.
pause
exit /b 1

:run
start "" ".venv-gui\Scripts\pythonw.exe" "run_docscan.py"
exit /b 0
