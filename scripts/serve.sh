#!/usr/bin/env bash
set -euo pipefail

# Start the AlphaBrain2.0 V2 websocket policy server for RoboCasa365.
#
# Usage:
#   bash scripts/serve.sh \
#     --ckpt ./weights/AlphaBrain2_0_RoboCasa365/exports/step_00080000 \
#     --host 127.0.0.1 \
#     --port 45000 \
#     --gpu 0

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT_PATH="${CKPT_PATH:-$REPO_ROOT/weights/AlphaBrain2_0_RoboCasa365/exports/step_00080000}"
CONFIG_PATH="${CONFIG_PATH:-$REPO_ROOT/eval_configs/config.inference.json}"
BUILD_REPORT="${BUILD_REPORT:-$REPO_ROOT/eval_configs/build_report.inference.json}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-45000}"
GPU="${GPU:-0}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-16}"
MAX_WAIT_MS="${MAX_WAIT_MS:-5.0}"
PYTHON_BIN="${INFERENCE_PYTHON:-python3}"
MEM_LOG="${EVAL_MEMORY_LOG:-/tmp/alphabrain_server_${PORT}.mem.log}"
READY_FILE="${READY_FILE:-/tmp/alphabrain_server_${PORT}.ready.json}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ckpt|--ckpt_path) CKPT_PATH="$2"; shift 2 ;;
    --config) CONFIG_PATH="$2"; shift 2 ;;
    --build-report) BUILD_REPORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --max-batch-size) MAX_BATCH_SIZE="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --ready-file) READY_FILE="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

# Resolve user-supplied relative paths before changing directory to REPO_ROOT
CKPT_PATH="$(realpath -m "$CKPT_PATH")"
CONFIG_PATH="$(realpath -m "$CONFIG_PATH")"
BUILD_REPORT="$(realpath -m "$BUILD_REPORT")"
READY_FILE="$(realpath -m "$READY_FILE")"
MEM_LOG="$(realpath -m "$MEM_LOG")"

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONDONTWRITEBYTECODE=1
export EVAL_MEMORY_LOG="$MEM_LOG"
export PYTHONPATH="$REPO_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"

rm -f "$READY_FILE"
cd "$REPO_ROOT"

exec "$PYTHON_BIN" -B -u "$REPO_ROOT/code/serve_release.py" \
  --policy_backend v2 \
  --benchmark robocasa \
  --ckpt_path "$CKPT_PATH" \
  --config "$CONFIG_PATH" \
  --build-report "$BUILD_REPORT" \
  --host "$HOST" \
  --port "$PORT" \
  --max_batch_size "$MAX_BATCH_SIZE" \
  --max_wait_ms "$MAX_WAIT_MS" \
  --ready_file "$READY_FILE"
