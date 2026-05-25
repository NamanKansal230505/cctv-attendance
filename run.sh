#!/usr/bin/env bash
# Sentinel — one-command launcher for macOS / Linux.
set -e
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] python3 is not installed. Install Python 3.10 - 3.12 and re-run." >&2
  exit 1
fi

# Kill anything already on port 8000
if command -v lsof >/dev/null 2>&1; then
  pids=$(lsof -ti tcp:8000 || true)
  if [ -n "$pids" ]; then
    echo "[run] stopping previous instance PID(s) $pids"
    kill -9 $pids 2>/dev/null || true
  fi
fi

# First-time setup
if [ ! -f ".venv/bin/activate" ]; then
  echo "[setup] Creating virtual environment..."
  python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  echo "[setup] Upgrading pip..."
  python -m pip install --upgrade pip wheel setuptools
  echo "[setup] Installing requirements (first run takes a few minutes)..."
  pip install -r backend/requirements.txt
else
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

export PYTHONIOENCODING=utf-8
export PYTHONUNBUFFERED=1

echo ""
echo "Starting Sentinel on http://localhost:8000"
echo "(first run downloads the SCRFD + ArcFace ONNX models, ~275 MB)"
echo ""

# Open browser as soon as /health responds
(
  while true; do
    sleep 1
    if curl -sf -o /dev/null --max-time 1 http://localhost:8000/health; then
      if command -v open >/dev/null 2>&1; then
        open http://localhost:8000
      elif command -v xdg-open >/dev/null 2>&1; then
        xdg-open http://localhost:8000
      fi
      break
    fi
  done
) &

cd backend
exec python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
