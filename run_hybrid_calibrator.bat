@echo off
echo ============================================================
echo Hybrid Affine Calibrator
echo   Detection: interactive GUI (this project)
echo   Estimation: smlm-affine-calibrator (RANSAC + KD-tree + TRE)
echo ============================================================

cd /d "%~dp0"

echo.
echo Checking/Installing required packages...
python -m pip install -q tifffile matplotlib numpy scipy scikit-image h5py pyyaml

if %errorlevel% neq 0 (
    echo ERROR: Failed to install packages
    pause
    exit /b 1
)

echo.
echo Checking/Installing smlm-affine-calibrator (editable, from local repo)...
python -m pip install -q -e "C:\Users\nicol\OneDrive\Doctorado\Codigo\smlm-affine-calibrator"

if %errorlevel% neq 0 (
    echo ERROR: Failed to install smlm-affine-calibrator
    echo Check that the repo still exists at that path.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo Launching Hybrid Calibrator...
echo ============================================================
echo.
python hybrid_calibrator.py

if %errorlevel% neq 0 (
    echo ERROR: Script failed
    pause
    exit /b 1
)

pause
