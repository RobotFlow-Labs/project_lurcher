# LGTrack Reproduction Report (LURCHER)

> Paper: Layer-Guided UAV Tracking (arXiv:2602.13636)
> Source: `src/anima_lurcher/eval.py`
> Mode: **SMOKE** — synthetic sequences, identity tracker (upper bound sanity check).
> Real benchmark numbers are deferred until training completes (GPUs currently
> reserved for the NIGHTHAWK HiRes mega dataset build).

## How to reproduce this table

```bash
source .venv/bin/activate
PYTHONPATH=src python -m anima_lurcher.eval \
  --subset smoke --tracker identity --json
```

To run against the real benchmarks once datasets are mounted:

```bash
PYTHONPATH=src python -m anima_lurcher.eval \
  --subset full --tracker identity \
  --data-root /Volumes/AIFlowDev/RobotFlowLabs/datasets
```

## Results (smoke run)

| Dataset | Local Prec | Paper Prec | ΔPrec | Local Succ | Paper Succ | ΔSucc | Seq | Frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DTB70 | 100.00 | 84.00 | +16.00 | 100.00 | 64.80 | +35.20 | 2 | 32 |
| UAVDT | 100.00 | 82.80 | +17.20 | 100.00 | 60.40 | +39.60 | 2 | 32 |
| UAV123 | 100.00 | 84.30 | +15.70 | 100.00 | 66.20 | +33.80 | 2 | 32 |

The identity tracker returns ground-truth boxes, so 100 / 100 is expected.
This table exists to prove the metric pipeline is wired correctly. Real
numbers will replace this once the LGTrackLite checkpoint is trained.

## Paper metrics (target)

| Benchmark | Precision | Success | FPS (GPU) |
|---|---:|---:|---:|
| DTB70 | 84.0 | 64.8 | 258.7 |
| UAVDT | 82.8 | 60.4 | 258.7 |
| UAV123 | 84.3 | 66.2 | 258.7 |

## Reproduction gates

Phase-2 acceptance (pre-Shenzhen demo):

- DTB70 Prec ≥ 82.0, Succ ≥ 63.0
- UAVDT Prec ≥ 80.0, Succ ≥ 58.0
- UAV123 Prec ≥ 82.0, Succ ≥ 64.0
- Throughput ≥ 180 FPS on L4 (initial), ≥ 240 FPS after optimization.

These gates are encoded in `PAPER_METRICS` in `src/anima_lurcher/eval.py`
and in `prds/PRD-04-evaluation.md`.
