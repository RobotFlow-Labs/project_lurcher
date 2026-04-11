<p align="center">
  <img src="assets/hero.png" alt="LURCHER Hero" width="100%">
</p>

# ANIMA LURCHER — Wave-10 WARDOG #26

Layer-Guided UAV Tracking for the Shenzhen Robot Fair UAV-defense stack.

- Paper: *Layer-Guided UAV Tracking: Enhancing Efficiency and Occlusion Robustness*
- ArXiv: <https://arxiv.org/abs/2602.13636>
- Reference repo: <https://github.com/XiaoMoc/LGTrack>
- Paper target: UAVDT Prec 82.8 / Succ 60.4 / 258.7 FPS
- Backends: MLX (Apple Silicon) + CUDA (L4) + CPU

## Module Status

| Area | Status |
|---|---|
| Paper verification | ✅ Verified with CTO-queue risks |
| Core model scaffold (SGLA + GGCA + ORR) | ✅ Done |
| Evaluation pipeline (DTB70 / UAVDT / UAV123) | ✅ Code-ready (PRD-04) |
| FastAPI serving + Docker | ✅ Code-ready (PRD-05) |
| ROS2 node + launch | ✅ Code-ready (PRD-06) |
| Production hardening + exports | ✅ Code-ready (PRD-07) |
| Full training run | ⏸ Waiting on NIGHTHAWK HiRes mega build (GPUs 2-7) |
| HF checkpoint push | ⏸ Post-training |

Test suite: **75/75 green** as of 2026-04-11 (PRDs 01→07 plus thread-safe
observability, hardened FastAPI guardrails, and seeded reproducibility).
All training code is ready; training is intentionally deferred while
NIGHTHAWK builds the 2.75M-frame mega dataset.

## Quick Start

```bash
# 1. Activate the forge-data venv (preferred on GPU server)
source /mnt/forge-data/activate.sh

# 2. Inference smoke test
PYTHONPATH=src python -m anima_lurcher.infer --backend auto --batch 1

# 3. Benchmark smoke (synthetic sequences — paper metrics locked in)
PYTHONPATH=src python -m anima_lurcher.eval --subset smoke --tracker identity --seed 42

# 4. Production self-check (used by the Docker healthcheck)
PYTHONPATH=src python -m anima_lurcher.production --self-check --backend cpu

# 5. Tests
PYTHONPATH=src python -m pytest tests/ -q
```

## Serving

```bash
# CPU-only (smoke)
docker compose -f docker/docker-compose.serve.yml up --build lurcher-cpu
curl localhost:8080/health
curl -X POST localhost:8080/predict -d '{"use_random": true}' -H "Content-Type: application/json"

# GPU (requires nvidia-container-toolkit)
docker compose -f docker/docker-compose.serve.yml --profile gpu up --build lurcher-gpu
```

Endpoints: `/health`, `/ready`, `/info`, `/metrics`, `/predict`, `/predict/b64`.

## ROS2

```bash
# Inside anima-ros2-bridge container
ros2 launch ros2/launch/lurcher.launch.py backend:=cuda image_topic:=/camera/image_raw
```

Publishes `/lurcher/bbox` (tracked bounding boxes) and `/lurcher/state` (heartbeat).

## Dual Compute

All runtime entrypoints accept `--backend mlx|cuda|cpu|auto`. Numerical parity targets:

- fp32 atol ≤ 1e-4
- fp16 atol ≤ 1e-2

See `src/anima_lurcher/device.py` and the dual-backend rule in `.claude/rules/dual_backend.md`.

## Key Files

| Path | Purpose |
|---|---|
| `PRD.md`, `prds/` | 7-PRD build plan (foundation → production) |
| `ASSETS.md` | Datasets, checkpoints, metrics, verification status |
| `tasks/` | Granular task suite |
| `src/anima_lurcher/model/lgtrack.py` | LGTrackLite scaffold |
| `src/anima_lurcher/data/uav_eval.py` | DTB70 / UAVDT / UAV123 adapters |
| `src/anima_lurcher/eval.py` | Benchmark runner + paper-delta report |
| `src/anima_lurcher/api.py` | FastAPI serving layer |
| `src/anima_lurcher/ros2/node.py` | ROS2 tracker node |
| `src/anima_lurcher/production.py` | Thread-safe health tracker, fallback, self-check |
| `src/anima_lurcher/reproducibility.py` | Global seeding for python/numpy/torch |
| `scripts/export_model.sh` | pth → safetensors → onnx → TRT fp16/fp32 |
| `reports/TRAINING_REPORT.md` | Config lock + acceptance gates |
| `docs/PRODUCTION_CHECKLIST.md` | Full demo-readiness checklist |
| `anima_module.yaml` | ANIMA registry manifest |

## Training (deferred)

GPUs 2-7 on the forge-data server are reserved for the NIGHTHAWK HiRes mega build (~2.75M augmented UAV frames). LURCHER training will resume on GPUs 0-1 after `/mnt/train-data/datasets/nighthawk_mega_highres/DONE.flag` appears. Everything else — eval, serving, ROS2, exports — is already wired and tested.

## Paper credit

```
@article{xiaomoc2026layerguided,
  title={Layer-Guided UAV Tracking: Enhancing Efficiency and Occlusion Robustness},
  author={XiaoMoc et al.},
  journal={arXiv preprint arXiv:2602.13636},
  year={2026}
}
```
