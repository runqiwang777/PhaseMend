#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
PYTHON="${PHASEMEND_PYTHON:-$PROJECT_ROOT/.runtime/.venv_sim/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "Simulation Python not found: run tools/setup_python.py sim first." >&2
  exit 2
fi
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON" -m takeover "$@"
