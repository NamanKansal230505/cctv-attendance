@echo off
setlocal
cd /d "%~dp0"

echo === Sentinel CCTV Attendance: Setup ===
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python is not on PATH. Install Python 3.10 - 3.12 from python.org and re-run.
  pause & exit /b 1
)

if not exist ".venv" (
  echo Creating virtual environment...
  python -m venv .venv || (echo Failed to create venv & pause & exit /b 1)
)

call ".venv\Scripts\activate.bat"

echo Upgrading pip...
python -m pip install --upgrade pip wheel setuptools

echo Installing requirements (this may take several minutes)...
pip install -r backend\requirements.txt
if errorlevel 1 (
  echo [ERROR] pip install failed. Check the messages above.
  pause & exit /b 1
)

echo.
echo === Setup complete. Launch with: run.bat ===
pause
