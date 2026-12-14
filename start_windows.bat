@echo off
cd /d "%~dp0"
where py >nul 2>&1
if %errorlevel%==0 (
    set "PY=py -3"
) else (
    set "PY=python"
)
%PY% -c "import cv2, numpy, PIL, tkinterdnd2, imagecodecs" >nul 2>&1
if errorlevel 1 (
    echo First launch: installing required libraries...
    %PY% -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo Cannot install libraries. Install Python 3.10+ and check Internet access.
        pause
        exit /b 1
    )
)
%PY% photo_cleaner.py
if errorlevel 1 (
    echo.
    echo PhotoRect could not start. Check the error above.
    pause
)
