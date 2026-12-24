# AlphaBrain2.0 — RoboCasa365 Evaluation Release

Official **eval-only** inference and evaluation release for **AlphaBrain2.0** (AI² Robotics XLab) on the **RoboCasa365** 50-task benchmark (`v1.0.1`, `split=pretrain`).

## Architecture & Inference Protocol
- **Architecture:** Vision-Language-Action (VLA) model (`Qwen3-VL-4B` backbone + 16-layer flow-matching DiT action expert)
- **Cameras:** `["left", "right", "wrist"]`
- **Action Generation:** `action_horizon=50`, `execution_steps=15`, `denoising_steps=10`
- **Normalization:** Bundled inside the model weights package (`data_engine_normalization/`)

## Repository Layout
- `code/`: Inference policy server (`serve_release.py`) and RoboCasa365 rollout runner (`scripts.v2.eval.rollout` + `measured_target50`)
- `eval_configs/`: Inference configs (`config.inference.json`, `build_report.inference.json`), 50-task registry (`task_registry.json`), rollout config (`rollout_config.json`), and scene manifests. The examples use `scenes/seed7.json`.
- `scripts/`: `download_ckpt.sh`, `serve.sh`, `eval_smoke.sh`, `eval_50tasks.sh`, `summarize_results.py`
- `requirements-inference.txt` / `requirements-eval.txt`: Pinned Python dependencies
- [EVALUATION.md](EVALUATION.md): Installation, asset setup, and single-seed evaluation on one or eight GPUs

## Quick Start

Follow [EVALUATION.md](EVALUATION.md) to create `.venv-infer` and `.venv-eval` and prepare the kitchen assets. Run the commands below from the repository root.

### 1. Download & Verify Weights
```bash
INFERENCE_PYTHON=./.venv-infer/bin/python \
bash scripts/download_ckpt.sh ./weights/AlphaBrain2_0_RoboCasa365
(cd ./weights/AlphaBrain2_0_RoboCasa365 && sha256sum -c SHA256SUMS.txt)
```

### 2. Start Policy Server
Keep this terminal open. In a second terminal, [check that the server is ready](EVALUATION.md#verify-server-readiness) before starting the simulator.

```bash
INFERENCE_PYTHON=./.venv-infer/bin/python \
bash scripts/serve.sh \
  --ckpt ./weights/AlphaBrain2_0_RoboCasa365/exports/step_00080000 \
  --host 127.0.0.1 \
  --port 45000 \
  --gpu 0
```

### 3. Single-Task Smoke Test & Full 50-Task Evaluation
```bash
# Quick 1-episode verification
SIM_PYTHON=./.venv-eval/bin/python \
bash scripts/eval_smoke.sh --server 127.0.0.1:45000 --render-gpu 0 --output ./eval_outputs/smoke

# Seed 7 runs 30 trials on each of 50 tasks (1,500 episodes).
SIM_PYTHON=./.venv-eval/bin/python \
bash scripts/eval_50tasks.sh \
  --seeds "seed7" \
  --servers "127.0.0.1:45000" \
  --render-gpus "0" \
  --workers-per-server 8 \
  --output-root ./eval_outputs
```

### 4. Recompute Seed 7 Scores
```bash
./.venv-eval/bin/python -B scripts/summarize_results.py ./eval_outputs/seed7
```

## RoboCasa365 Results (50 Tasks, 30 Trials/Task, `v1.0.1`, `split=pretrain`, 5-Seed Mean)

| Metric | 5-Seed Mean (%) |
| :--- | :---: |
| **Overall (50 tasks)** | **64.67** |
| **Atomic-Seen (18 tasks)** | **82.48** |
| **Composite-Seen (16 tasks)** | **61.33** |
| **Composite-Unseen (16 tasks)** | **47.96** |

## License
See [LICENSE](LICENSE).
