@echo off
echo ============================================================
echo Match Calibration TIFF to Target Camera ROI
echo ============================================================

cd /d "%~dp0"

echo.
echo Checking/Installing required packages...
python -m pip install -q tifffile numpy

if %errorlevel% neq 0 (
    echo ERROR: Failed to install packages
    pause
    exit /b 1
)

echo.
echo ============================================================
echo Launching...
echo ============================================================
echo.
python match_calibration_roi.py

if %errorlevel% neq 0 (
    echo ERROR: Script failed
    pause
    exit /b 1
)

pause
