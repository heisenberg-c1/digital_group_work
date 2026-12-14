@echo off
cd /d "%~dp0"

if exist ".venv-gui\Scripts\python.exe" goto run

echo.
echo   [ERROR] .venv-gui not found.
echo   Please run SETUP_GUI.bat first.
echo.
pause
exit /b 1

:run
".venv-gui\Scripts\python.exe" "run_docscan.py"
echo.
echo   ==== GUI exited, code = %errorlevel% ====
echo   If there is an error above, copy the whole block and send it back.
echo.
pause
