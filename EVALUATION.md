# End-to-End RoboCasa365 Evaluation Guide

This guide explains how to reproduce **AlphaBrain2.0** evaluation on the **RoboCasa365** 50-task benchmark (`v1.0.1`, `split=pretrain`, 30 trials/task = 1,500 episodes/seed) from a clean Linux GPU machine.

The evaluation architecture uses two decoupled Python 3.12 environments communicating over WebSocket:
1. **Policy Server Environment (`env-infer`)**: PyTorch + Qwen3-VL + FlashAttention-2.
2. **Simulator / Rollout Client Environment (`env-eval`)**: MuJoCo 3.3.1 (EGL) + RoboSuite 1.5.2 + RoboCasa v1.0.1.

---

## 1. Environment Setup

### Prerequisites
- Linux x86_64 with NVIDIA GPU(s) (BF16 support recommended, e.g., H100/H800/A100, >= 24 GB VRAM per policy server)
- A driver compatible with CUDA 12.8 and working headless EGL
- Python 3.12

### 1.1 Policy Server Environment (`env-infer`)

Run all commands from the repository root. Use Python 3.12 development headers, a C++ compiler and a CUDA toolkit with `nvcc`. The H800 test used CUDA 12.8. Install PyTorch and the build tools first so FlashAttention can import them during compilation. Set `FLASH_ATTN_CUDA_ARCHS=90` for H100/H800 or `80` for A100.

```bash
python3.12 -m venv .venv-infer
source .venv-infer/bin/activate
python -m pip install --upgrade pip
python -m pip install -c requirements-inference.txt torch numpy packaging psutil 'setuptools<82' wheel ninja
export FLASH_ATTN_CUDA_ARCHS=90  # H100/H800
FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=8 python -m pip install --no-build-isolation -r requirements-inference.txt
python -m pip check
python -c 'import torch, flash_attn; print(torch.cuda.get_device_name(), flash_attn.__version__)'
deactivate
```

### 1.2 Simulator & Rollout Client Environment (`env-eval`)

Use clean source checkouts of [RoboSuite](https://github.com/ARISE-Initiative/robosuite) and [RoboCasa](https://github.com/robocasa/robocasa). Set `ROBOSUITE_MIRROR` and `ROBOCASA_MIRROR` to the Git mirrors available on your network. Skip the two clone commands if the repositories are already in `third_party/`.

```bash
mkdir -p third_party
git clone "$ROBOSUITE_MIRROR" third_party/robosuite
git clone "$ROBOCASA_MIRROR" third_party/robocasa
git -C third_party/robosuite checkout --detach aaa8b9b214ce8e77e82926d677b4d61d55e577ab
git -C third_party/robocasa checkout --detach 4f8a2980def75a55dff96b990745b83540425f09
```

RoboCasa's full installation pulls in LeRobot 0.3.3 for dataset tools. It requires Gymnasium below 1.0, while this evaluation uses 1.2.3. Keep RoboCasa in its source tree and register that directory in the simulator environment. This preserves the asset indices and scene files. The evaluation scripts detect `third_party/manifest.json` automatically.

```bash
python3.12 -m venv .venv-eval
source .venv-eval/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-eval.txt -e ./third_party/robosuite
python - <<'PY'
import json
import subprocess
from pathlib import Path
from sysconfig import get_path

root = Path("third_party").resolve()
revisions = {}
for name in ("robosuite", "robocasa"):
    revisions[name] = subprocess.check_output(
        ["git", "-C", str(root / name), "rev-parse", "HEAD"], text=True
    ).strip()
(root / "manifest.json").write_text(json.dumps({"source_revisions": revisions}, indent=2) + "\n")
Path(get_path("purelib"), "robocasa-source.pth").write_text(str(root / "robocasa") + "\n")
PY
python -m pip check
ALPHABRAIN_ROBOCASA_RUNTIME="$PWD/third_party" PYTHONPATH="$PWD/code" PYNPUT_BACKEND=dummy \
  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python -B - <<'PY'
from scripts.v2.eval.benchmarks.robocasa_runtime import check_simulator_versions
print(check_simulator_versions())
PY
deactivate
```

### 1.3 Kitchen assets

Prepare all six asset groups, including the Objaverse, Lightwheel and AI-generated objects. If you already have the extracted assets, place them under `third_party/robocasa/robocasa/models/assets/` and retain the tracked scene files and asset indices. For a fresh setup, the RoboCasa asset registry is in `models/assets/box_links/box_links_assets.json`. Use your mirrored asset locations when running the asset installer.

```bash
PYNPUT_BACKEND=dummy MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
  ./.venv-eval/bin/python -m robocasa.scripts.download_kitchen_assets --type all
```

---

## 2. Download & Verify Model Weights

If you have a local copy of the model repository, place it at `./weights/AlphaBrain2_0_RoboCasa365` and run only the checksum command. For a download, configure your Hugging Face mirror through `HF_ENDPOINT` before running the script.

```bash
INFERENCE_PYTHON=./.venv-infer/bin/python \
bash scripts/download_ckpt.sh ./weights/AlphaBrain2_0_RoboCasa365
(cd ./weights/AlphaBrain2_0_RoboCasa365 && sha256sum -c SHA256SUMS.txt)
```

The server loads the Qwen3-VL-4B-Instruct base model, tokenizer and processor before loading the policy weights. To run offline, set `BASE_VLM_DIR` to the absolute path of the complete local model directory and run these commands in the server terminal.

```bash
mkdir -p Qwen
ln -s "${BASE_VLM_DIR:?Set BASE_VLM_DIR to the local Qwen model directory}" Qwen/Qwen3-VL-4B-Instruct
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

---

## 3. Start Policy Server(s)

### Single GPU (Port 45000)
```bash
INFERENCE_PYTHON=./.venv-infer/bin/python \
bash scripts/serve.sh \
  --ckpt ./weights/AlphaBrain2_0_RoboCasa365/exports/step_00080000 \
  --host 127.0.0.1 \
  --port 45000 \
  --gpu 0
```

### Multi-GPU (Example: 8 GPUs on Ports 45000–45007)
```bash
for gpu in 0 1 2 3 4 5 6 7; do
  port=$((45000 + gpu))
  INFERENCE_PYTHON=./.venv-infer/bin/python \
  bash scripts/serve.sh \
    --ckpt ./weights/AlphaBrain2_0_RoboCasa365/exports/step_00080000 \
    --host 127.0.0.1 \
    --port "$port" \
    --gpu "$gpu" > "/tmp/alphabrain_server_${port}.log" 2>&1 &
done
```
### Verify Server Readiness
`serve_release.py` runs quietly without INFO-level startup banners. Verify readiness either by checking the ready file written on bind (`/tmp/alphabrain_server_<port>.ready.json`) or via a direct WebSocket handshake:

```bash
# Option A: check ready file written by scripts/serve.sh
ls -l /tmp/alphabrain_server_45000.ready.json

# Option B: WebSocket handshake check (returns server metadata once ready)
./.venv-eval/bin/python -B -c '
import asyncio, msgpack, websockets
async def check():
    async with websockets.connect("ws://127.0.0.1:45000") as ws:
        meta = msgpack.unpackb(await ws.recv())
        print("READY:", meta.get("policy_backend"), meta.get("benchmark"), meta.get("action_space"))
asyncio.run(check())
'
```

---

## 4. Quick Single-Task Smoke Test

Use a fresh output directory to exercise WebSocket inference, EGL rendering, and result aggregation on one episode (`CloseToasterOvenDoor`). Existing records are reused when you resume a run.
```bash
SIM_PYTHON=./.venv-eval/bin/python \
bash scripts/eval_smoke.sh \
  --server 127.0.0.1:45000 \
  --render-gpu 0 \
  --output ./eval_outputs/smoke
```

Check `eval_outputs/smoke/summary.json` for `complete=true`, `valid_episodes=1` and `infrastructure_errors=0`. The `successes` field reports whether the robot completed the task. The rollout runner can exit normally after recording a worker error.

---

## 5. Full 50-Task Evaluation with Seed 7

Choose one of the following commands. Both use `eval_configs/scenes/seed7.json` and run 30 trials per task for a total of 1,500 episodes. The task registry (`eval_configs/task_registry.json`) contains 18 Atomic-Seen, 16 Composite-Seen and 16 Composite-Unseen tasks.

### Single-GPU / Single-Server Run
```bash
SIM_PYTHON=./.venv-eval/bin/python \
bash scripts/eval_50tasks.sh \
  --seeds "seed7" \
  --servers "127.0.0.1:45000" \
  --render-gpus "0" \
  --workers-per-server 8 \
  --output-root ./eval_outputs
```

### 8-GPU Parallel Run
```bash
SIM_PYTHON=./.venv-eval/bin/python \
bash scripts/eval_50tasks.sh \
  --seeds "seed7" \
  --servers "127.0.0.1:45000 127.0.0.1:45001 127.0.0.1:45002 127.0.0.1:45003 127.0.0.1:45004 127.0.0.1:45005 127.0.0.1:45006 127.0.0.1:45007" \
  --render-gpus "0 1 2 3 4 5 6 7" \
  --workers-per-server 24 \
  --output-root ./eval_outputs
```

The rollout runner is resumable: re-running the same `--output-root` skips episodes already recorded in `episodes.jsonl`.

---

## 6. Recompute Seed 7 Success Rates

`eval_50tasks.sh` prints the scores automatically. To recompute them from `eval_outputs/seed7/episodes.jsonl` and save the per-task results, run the following command.
```bash
./.venv-eval/bin/python -B scripts/summarize_results.py \
  ./eval_outputs/seed7 \
  --json ./eval_outputs/summary.json
```
This outputs Overall (50 tasks), Atomic-Seen (18), Composite-Seen (16), Composite-Unseen (16), error counts, and per-task success rates.
