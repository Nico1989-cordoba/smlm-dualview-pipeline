@echo off
echo ============================================================
echo Apply Affine Calibration to TIFF Files
echo ============================================================

cd /d "%~dp0"

echo.
echo Checking/Installing required packages...
python -m pip install -q tifffile numpy scipy

if %errorlevel% neq 0 (
    echo ERROR: Failed to install packages
    pause
    exit /b 1
)

echo.
echo ============================================================
echo Launching Calibration Applier...
echo ============================================================
echo.
python apply_affine_calibration.py

if %errorlevel% neq 0 (
    echo ERROR: Script failed
    pause
    exit /b 1
)

pause
