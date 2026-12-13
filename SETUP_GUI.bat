@echo off
cd /d "%~dp0"

echo ==========================================================
echo   Prepare the GUI runtime (one time, about 2-4 minutes)
echo ==========================================================
echo.

where py >nul 2>nul
if errorlevel 1 goto nopy

if exist ".venv-gui\Scripts\python.exe" goto deps

echo   [1/3] Creating .venv-gui with Python 3.12 ...
py -3.12 -m venv .venv-gui
if errorlevel 1 goto fail

:deps
echo   [2/3] Upgrading pip ...
".venv-gui\Scripts\python.exe" -m pip install -q -U pip

echo   [3/3] Installing project dependencies (downloads from mirror) ...
".venv-gui\Scripts\python.exe" -m pip install -e ".[dnd]" -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 goto fail

echo.
echo   Verifying ...
".venv-gui\Scripts\python.exe" -c "import tkinter,cv2,sv_ttk,docscan;print('OK: GUI runtime ready')"
if errorlevel 1 goto fail

echo.
echo ==========================================================
echo   Done. Now double-click START_GUI.bat
echo ==========================================================
pause
exit /b 0

:nopy
echo.
echo   [ERROR] The "py" launcher was not found.
echo   Install official Python 3.12 first.
echo.
pause
exit /b 1

:fail
echo.
echo   [ERROR] A step above failed. Send the red text back.
echo.
pause
exit /b 1
