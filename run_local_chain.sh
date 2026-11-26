#!/usr/bin/env bash
# Detached continuation (no Slurm): wait for the already-running precompute pool,
# then run extras and the multi-GPU training campaign.  Restart-safe: rerunning skips finished work.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"; cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
PY="$ROOT/.venv/bin/python"
WAIT_PID="${1:-}"
if [ -n "$WAIT_PID" ]; then
  echo "[chain] $(date) waiting for precompute pid $WAIT_PID"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
echo "[chain] $(date) precompute pool finished; sweeping stragglers"
"$PY" scripts/run_precompute_local.py --root "$ROOT" --workers "${PRECOMPUTE_WORKERS:-26}" || echo "[chain] WARNING: some precompute rows failed (tasks will build their own caches)"
echo "[chain] $(date) extras"
"$PY" scripts/find_placement_witness.py --root "$ROOT" --n 6 > logs/placement_witness.log 2>&1
"$PY" scripts/invariance_check.py --root "$ROOT" > logs/invariance_check.log 2>&1
"$PY" scripts/expressivity_atlas.py --root "$ROOT" > logs/expressivity_atlas.log 2>&1
"$PY" scripts/benchmark_scaling.py --root "$ROOT" --max-n "${SCALING_MAX_N:-800}" > logs/benchmark_scaling.log 2>&1
echo "[chain] $(date) training campaign: gpus=${GPUS:-0,1} workers/gpu=${WORKERS_PER_GPU:-5}"
"$PY" scripts/run_local_multigpu.py --root "$ROOT" --gpus "${GPUS:-0,1}" --workers-per-gpu "${WORKERS_PER_GPU:-5}"
echo "[chain] $(date) campaign finished rc=$?  -> paper_outputs/ ; check paper_outputs/failed_runs.csv"
