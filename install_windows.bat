@echo off
cd /d "%~dp0"
where py >nul 2>&1
if %errorlevel%==0 (
    set "PY=py -3"
) else (
    set "PY=python"
)
echo Installing PhotoRect dependencies...
%PY% -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Installation failed. Ensure Python 3.10+ is installed and Internet is available.
    pause
    exit /b 1
)
echo.
echo Installation completed. Launch with start_windows.bat.
pause
