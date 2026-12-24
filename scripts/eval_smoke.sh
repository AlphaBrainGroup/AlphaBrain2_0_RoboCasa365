#!/usr/bin/env bash
set -euo pipefail

# Single-task, single-trial smoke test against a running AlphaBrain2.0 policy server.
#
# Usage:
#   bash scripts/eval_smoke.sh \
#     --server 127.0.0.1:45000 \
#     --render-gpu 0 \
#     --output ./eval_outputs/smoke

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER="${SERVER:-127.0.0.1:45000}"
RENDER_GPU="${RENDER_GPU:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/eval_outputs/smoke}"
TASK_NAME="${TASK_NAME:-CloseToasterOvenDoor}"
SIM_PYTHON="${SIM_PYTHON:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --server) SERVER="$2"; shift 2 ;;
    --render-gpu) RENDER_GPU="$2"; shift 2 ;;
    --output) OUTPUT_DIR="$2"; shift 2 ;;
    --task) TASK_NAME="$2"; shift 2 ;;
    --sim-python) SIM_PYTHON="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUTPUT_DIR"
SMOKE_CFG="$OUTPUT_DIR/smoke_rollout_config.json"

"$SIM_PYTHON" -B - "$REPO_ROOT/eval_configs/rollout_config.json" "$SMOKE_CFG" "$TASK_NAME" <<'PY'
import json, sys
from pathlib import Path

base = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
task_name = sys.argv[3]
matches = [s for s in base["scenes"] if s["task"] == task_name]
if not matches:
    raise SystemExit(f"Task not found in scenes: {task_name}")
base["scenes"] = [matches[0]]
Path(sys.argv[2]).write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")
print(f"Prepared 1-episode smoke config: {matches[0]['episode_id']} (task={task_name}, horizon={matches[0]['horizon']})")
PY

export PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
if [[ -z "${ALPHABRAIN_ROBOCASA_RUNTIME:-}" && -f "$REPO_ROOT/third_party/manifest.json" ]]; then
  export ALPHABRAIN_ROBOCASA_RUNTIME="$REPO_ROOT/third_party"
fi
export PYTHONPATH="$REPO_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"

"$SIM_PYTHON" -B -m scripts.v2.eval.rollout \
  --config "$SMOKE_CFG" \
  --output "$OUTPUT_DIR" \
  --servers "$SERVER" \
  --render_gpus "$RENDER_GPU" \
  --workers_per_server 1 \
  --continue_worker_errors

"$SIM_PYTHON" -B "$REPO_ROOT/scripts/summarize_results.py" "$OUTPUT_DIR"
