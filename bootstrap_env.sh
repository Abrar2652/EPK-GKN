#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

BASE_PY="${PYTHON_BIN:-python3}"
if ! command -v "$BASE_PY" >/dev/null 2>&1; then
  echo "ERROR: python3 not found. Load your cluster Python module and rerun." >&2; exit 2
fi

if [ ! -d .venv ]; then
  echo "[bootstrap] creating .venv (reuses cluster site packages when available)"
  "$BASE_PY" -m venv --system-site-packages .venv
fi
PY="$ROOT/.venv/bin/python"
PIP="$ROOT/.venv/bin/pip"
"$PIP" install --upgrade pip setuptools wheel

if ! "$PY" -c 'import torch' >/dev/null 2>&1; then
  echo "[bootstrap] PyTorch not visible; installing PyTorch from pip."
  echo "[bootstrap] For a site-specific CUDA build, set PYTHON_BIN to a Python with torch already installed."
  "$PIP" install torch
fi

"$PIP" install -e '.[graph]'
"$PY" scripts/smoke_test.py
"$PY" - <<'PY'
import torch
print('Python/PyTorch ready:', torch.__version__, 'CUDA available=', torch.cuda.is_available(), 'CUDA=', torch.version.cuda)
try:
 import torch_geometric; print('PyG:',torch_geometric.__version__)
except Exception as e: print('PyG ERROR',e)
PY
