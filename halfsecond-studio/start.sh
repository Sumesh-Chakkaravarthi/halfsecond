#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

# Prefer interpreter with PyTorch + FastAPI + Uvicorn installed
if /opt/anaconda3/bin/python3 -c "import fastapi, uvicorn, numpy" >/dev/null 2>&1; then
  PY="/opt/anaconda3/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  echo "Error: Python 3.11/3.12 not found." >&2
  exit 1
fi

echo "Launching HalfSecond Studio with $PY..."
exec "$PY" backend/run_server.py --host "${HS_HOST:-127.0.0.1}" --port "${HS_PORT:-8000}" "$@"
