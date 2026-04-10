# ANIMA LURCHER — Wave-10 WARDOG

Paper-driven module for **LGTrack**:
- Paper: *Layer-Guided UAV Tracking: Enhancing Efficiency and Occlusion Robustness*
- ArXiv: <https://arxiv.org/abs/2602.13636>
- Reference repo: <https://github.com/XiaoMoc/LGTrack>

## Current Status

Phase: **Initial bootstrap (verification + PRD + code scaffold)**

Completed in this pass:
- Verified paper metadata, method sections, and reported metrics against source PDF.
- Cloned and inspected reference repo implementation.
- Added full PRD/task suite (`prds/`, `tasks/`) and asset manifest (`ASSETS.md`).
- Implemented initial LGTrack-style scaffold in `src/anima_lurcher/`:
  - SGLA selector
  - GGCA attention
  - Cox-style ORR masking
  - dry-run inference/training CLIs
- Enforced dual backend interface with `--backend mlx|cuda|cpu`.
- Added YOLO26 integration hook for detector-side adaptation.

## Quick Start

```bash
uv pip install -e ".[dev]"

# Inference smoke test
python -m anima_lurcher --backend auto --batch 1

# Dry-run training
python -m anima_lurcher.train --backend cpu --steps 2 --batch 2

# Tests
pytest -q
```

## Key Files

- `PRD.md`: top-level build plan for the module.
- `ASSETS.md`: datasets, checkpoints, metrics, and verification status.
- `prds/`: 7 implementation PRDs (foundation -> production).
- `tasks/`: granular build tasks mapped to PRDs.
- `src/anima_lurcher/model/lgtrack.py`: initial paper-aligned model scaffold.
- `scripts/download_data.sh`: dataset preflight and gated-download stub.

## Dual Compute Notes

The project must run on both MLX and CUDA:
- runtime selection: `src/anima_lurcher/device.py`
- CLI flag: `--backend mlx|cuda|cpu|auto`
- tolerance targets: fp32 `1e-4`, fp16 `1e-2`

## YOLO26 Requirement

Per wave instruction, YOLO-based detection hooks default to **YOLO26**.
Config is maintained in `configs/default.toml` under `[yolo26]`.
