#!/usr/bin/env bash
# One-command campaign for a single multi-GPU node WITHOUT Slurm (e.g. 2 GPUs, 32 cores).
# Same stages as run_cluster.sh, executed locally and restart-safe:
#   manifests -> data staging -> parallel CPU precompute -> theory/scaling extras -> multi-GPU training -> aggregation
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"; cd "$ROOT"
PROFILE="${PROFILE:-reviewer_full}"
PY="$ROOT/.venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
GPUS="${GPUS:-0,1}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-4}"
PRECOMPUTE_WORKERS="${PRECOMPUTE_WORKERS:-24}"
mkdir -p logs results cache data manifests paper_outputs
[ -x "$PY" ] || { echo "ERROR: run ./bootstrap_env.sh first"; exit 2; }

echo "[1/6] manifests ($PROFILE)"
"$PY" scripts/build_manifest.py --root "$ROOT" --profile "$PROFILE" >/dev/null
"$PY" scripts/build_precompute_manifest.py --root "$ROOT"
echo "[2/6] data staging"
"$PY" scripts/prefetch_data.py --root "$ROOT" 2>&1 | grep '^\[prefetch\]' || true
echo "[3/6] shared CPU precompute ($PRECOMPUTE_WORKERS workers)"
"$PY" scripts/run_precompute_local.py --root "$ROOT" --workers "$PRECOMPUTE_WORKERS"
echo "[4/6] theory / scaling extras"
"$PY" scripts/find_placement_witness.py --root "$ROOT" --n 6 >/dev/null
"$PY" scripts/invariance_check.py --root "$ROOT"
"$PY" scripts/expressivity_atlas.py --root "$ROOT" >/dev/null
"$PY" scripts/benchmark_scaling.py --root "$ROOT" --max-n "${SCALING_MAX_N:-800}" >/dev/null
echo "[5/6] GPU training arrays (gpus=$GPUS x $WORKERS_PER_GPU workers), then isolated efficiency suite"
"$PY" scripts/run_local_multigpu.py --root "$ROOT" --gpus "$GPUS" --workers-per-gpu "$WORKERS_PER_GPU"
echo "[6/6] done: see paper_outputs/ and paper_outputs/failed_runs.csv"
