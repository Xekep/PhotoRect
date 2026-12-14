@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>&1
if %errorlevel%==0 (
    set "PY=py -3"
) else (
    set "PY=python"
)
%PY% -c "import sys,subprocess; from pathlib import Path; folder=Path('.retouch')/sys.implementation.cache_tag.replace('cpython-', 'cp'); sys.exit(subprocess.call([sys.executable,'-m','pip','install','--only-binary=:all:','--no-compile','--target',str(folder),'--upgrade','scikit-image>=0.24']))"
if errorlevel 1 (
    echo Cannot install optional scikit-image. PhotoRect can still use OpenCV.
    pause
    exit /b 1
)
%PY% -c "import retouch; from skimage.restoration import inpaint_biharmonic"
if errorlevel 1 (
    echo Retouch module verification failed. Check your Python installation.
    pause
    exit /b 1
)
echo Optional retouch module ready. Restart PhotoRect.
pause