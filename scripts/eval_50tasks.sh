#!/usr/bin/env bash
set -euo pipefail

# Run full 50-task x 30-trial (1,500-episode) RoboCasa365 evaluation for one or more seeds.
#
# Example (single GPU / single server):
#   bash scripts/eval_50tasks.sh \
#     --seeds "seed7" \
#     --servers "127.0.0.1:45000" \
#     --render-gpus "0" \
#     --workers-per-server 8 \
#     --output-root ./eval_outputs
#
# Example (8 GPUs / 8 servers on ports 45000..45007):
#   bash scripts/eval_50tasks.sh \
#     --seeds "seed7" \
#     --servers "127.0.0.1:45000 127.0.0.1:45001 127.0.0.1:45002 127.0.0.1:45003 127.0.0.1:45004 127.0.0.1:45005 127.0.0.1:45006 127.0.0.1:45007" \
#     --render-gpus "0 1 2 3 4 5 6 7" \
#     --workers-per-server 24 \
#     --output-root ./eval_outputs

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEEDS="${SEEDS:-seed7}"
SERVERS="${SERVERS:-127.0.0.1:45000}"
RENDER_GPUS="${RENDER_GPUS:-0}"
WORKERS_PER_SERVER="${WORKERS_PER_SERVER:-8}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/eval_outputs}"
SIM_PYTHON="${SIM_PYTHON:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seeds) SEEDS="$2"; shift 2 ;;
    --servers) SERVERS="$2"; shift 2 ;;
    --render-gpus) RENDER_GPUS="$2"; shift 2 ;;
    --workers-per-server) WORKERS_PER_SERVER="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --sim-python) SIM_PYTHON="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

export PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
if [[ -z "${ALPHABRAIN_ROBOCASA_RUNTIME:-}" && -f "$REPO_ROOT/third_party/manifest.json" ]]; then
  export ALPHABRAIN_ROBOCASA_RUNTIME="$REPO_ROOT/third_party"
fi
export PYTHONPATH="$REPO_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"

read -r -a SERVER_ARR <<< "$SERVERS"
read -r -a GPU_ARR <<< "$RENDER_GPUS"
read -r -a SEED_ARR <<< "$SEEDS"

OUT_DIRS=()
for seed in "${SEED_ARR[@]}"; do
  SCENE_FILE="$REPO_ROOT/eval_configs/scenes/${seed}.json"
  if [[ ! -f "$SCENE_FILE" ]]; then
    echo "Scene manifest not found: $SCENE_FILE" >&2
    exit 1
  fi
  OUT_DIR="$OUTPUT_ROOT/$seed"
  mkdir -p "$OUT_DIR"
  CFG_PATH="$OUT_DIR/rollout_config.json"

  "$SIM_PYTHON" -B - "$REPO_ROOT/eval_configs/rollout_config.json" "$SCENE_FILE" "$CFG_PATH" <<'PY'
import json, sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
cfg["scenes"] = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
Path(sys.argv[3]).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
print(f"Prepared {sys.argv[3]} with {len(cfg['scenes'])} episodes")
PY

  "$SIM_PYTHON" -B -m scripts.v2.eval.rollout \
    --config "$CFG_PATH" \
    --output "$OUT_DIR" \
    --servers "${SERVER_ARR[@]}" \
    --render_gpus "${GPU_ARR[@]}" \
    --workers_per_server "$WORKERS_PER_SERVER" \
    --continue_worker_errors \
    --episode_retries 2

  OUT_DIRS+=("$OUT_DIR")
done

"$SIM_PYTHON" -B "$REPO_ROOT/scripts/summarize_results.py" "${OUT_DIRS[@]}"
