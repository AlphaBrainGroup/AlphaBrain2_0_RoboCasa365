#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HF_REPO_ID="${HF_REPO_ID:-AlphaBrain2/AlphaBrain2_0_RoboCasa365}"
OUT_DIR="${1:-./weights/AlphaBrain2_0_RoboCasa365}"

if [[ -n "${INFERENCE_PYTHON:-}" ]]; then
  PYTHON_BIN="$INFERENCE_PYTHON"
elif [[ -x "$REPO_ROOT/.venv-infer/bin/python" ]]; then
  PYTHON_BIN="$REPO_ROOT/.venv-infer/bin/python"
else
  PYTHON_BIN="python3"
fi

mkdir -p "$OUT_DIR"
PYTHONDONTWRITEBYTECODE=1 "$PYTHON_BIN" -B - "$HF_REPO_ID" "$OUT_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id, out_dir = sys.argv[1], sys.argv[2]
path = snapshot_download(
    repo_id=repo_id,
    local_dir=out_dir,
    local_dir_use_symlinks=False,
)
print(f"Downloaded {repo_id} -> {path}")
PY
