#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
MOBILE_DIR="$ROOT_DIR/mobile"

BACKEND_PID=""

cleanup() {
  echo ""
  echo "Stopping Mimo..."
  if [[ -n "$BACKEND_PID" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# Optional --restart flag to force-restart an already-running Mimo backend
if [[ "${1:-}" == "--restart" ]] && lsof -i :8000 -sTCP:LISTEN >/dev/null 2>&1; then
  if curl -sf http://127.0.0.1:8000/health | grep -q "Memory Palace"; then
    echo "Restarting existing Mimo backend on port 8000..."
    kill $(lsof -ti :8000 -sTCP:LISTEN) 2>/dev/null || true
    sleep 1
  fi
fi

# Check if another unrelated server is squatting on port 8000
if lsof -i :8000 -sTCP:LISTEN >/dev/null 2>&1; then
  if ! curl -sf http://127.0.0.1:8000/health | grep -q "Memory Palace"; then
    echo "Port 8000 is currently in use by another process:"
    lsof -i :8000 -sTCP:LISTEN
    echo "Stop that process first (e.g. kill <PID>) and re-run ./start-mimo.sh."
    exit 1
  fi
  echo "Mimo backend is already running on port 8000."
else
  # Start Ollama if installed and not already running
  if command -v ollama >/dev/null 2>&1; then
    if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
      echo "Starting Ollama..."
      ollama serve >/tmp/mimo-ollama.log 2>&1 &
      sleep 1
    fi
  fi

  echo "Starting Mimo backend on http://127.0.0.1:8000 ..."
  (cd "$BACKEND_DIR" && .venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000) >/tmp/mimo-backend.log 2>&1 &
  BACKEND_PID=$!

  for _ in {1..20}; do
    if curl -sf http://127.0.0.1:8000/health | grep -q "Memory Palace"; then
      break
    fi
    sleep 0.5
  done
fi

echo "Starting Mimo UI..."
cd "$MOBILE_DIR"
npx expo start --web
