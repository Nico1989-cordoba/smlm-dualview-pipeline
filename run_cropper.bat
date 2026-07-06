@echo off
echo ============================================================
echo TIFF Cropper Tool Setup
echo ============================================================

cd /d "%~dp0"

echo.
echo Checking/Installing required packages...
python -m pip install -q tifffile matplotlib numpy scikit-image imagecodecs

if %errorlevel% neq 0 (
    echo ERROR: Failed to install packages
    pause
    exit /b 1
)

echo.
echo ============================================================
echo Launching TIFF Cropper...
echo ============================================================
echo.
python crop_tiff_tool.py

if %errorlevel% neq 0 (
    echo ERROR: Script failed
    pause
    exit /b 1
)

echo.
echo Done!
pause
