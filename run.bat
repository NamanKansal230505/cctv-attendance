@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python is not on PATH. Install Python 3.10 - 3.12 from python.org and re-run.
  pause
  exit /b 1
)

REM ---- Kill any existing process listening on port 8000 ----
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Write-Host ('[run] stopping previous instance PID ' + $_.OwningProcess); Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"

REM ---- First-time setup ----
if not exist ".venv\Scripts\activate.bat" (
  echo [setup] Creating virtual environment...
  python -m venv .venv
  if errorlevel 1 ( echo Failed to create venv & pause & exit /b 1 )
  call ".venv\Scripts\activate.bat"
  echo [setup] Upgrading pip...
  python -m pip install --upgrade pip wheel setuptools
  echo [setup] Installing requirements ^(first run takes a few minutes^)...
  pip install -r backend\requirements.txt
  if errorlevel 1 ( echo pip install failed & pause & exit /b 1 )
) else (
  call ".venv\Scripts\activate.bat"
)

set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1

echo.
echo Starting Sentinel on http://localhost:8000
echo (first run downloads the SCRFD + ArcFace ONNX models, ~275 MB)
echo.

REM ---- Open browser once the server answers /health ----
start "sentinel-browser" /MIN powershell -NoProfile -WindowStyle Hidden -Command "do { Start-Sleep -Milliseconds 800; try { $s = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 http://localhost:8000/health).StatusCode } catch { $s = 0 } } while ($s -ne 200); Start-Process 'http://localhost:8000'"

cd backend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
