@echo off
echo ============================================================
echo Real Bead Affine Calibrator
echo ============================================================

cd /d "%~dp0"

echo.
echo Checking/Installing required packages...
python -m pip install -q tifffile matplotlib numpy scipy scikit-image

if %errorlevel% neq 0 (
    echo ERROR: Failed to install packages
    pause
    exit /b 1
)

echo.
echo ============================================================
echo Launching Calibrator...
echo ============================================================
echo.
python affine_calibrator.py

if %errorlevel% neq 0 (
    echo ERROR: Script failed
    pause
    exit /b 1
)

pause
