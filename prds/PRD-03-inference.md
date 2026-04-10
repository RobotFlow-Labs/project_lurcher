# PRD-03: Inference Pipeline

> Module: LURCHER | Priority: P0
> Depends on: PRD-02
> Status: ⬜ Not started

## Objective
Provide a stable inference entrypoint that loads config/model, resolves backend, and exposes YOLO26-compatible detector hooks.

## Context (from paper)
Inference in LGTrack uses positional priors (Hamming/Hanning window) and selects the highest scoring box after map penalty (§4.1(3)).

## Acceptance Criteria
- [ ] Inference CLI runs with `--backend` and `--batch` parameters.
- [ ] Model creation is config-driven.
- [ ] YOLO26 loader is lazy and non-blocking for smoke tests.
- [ ] Inference output includes backend metadata and tensor shape checks.
- [ ] Smoke test command passes on CPU.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|---|---|---|---:|
| `src/anima_lurcher/infer.py` | CLI + model bootstrap | §4.1(3) | 110 |
| `src/anima_lurcher/yolo26.py` | YOLO26 adapter hook | wave rule | 50 |
| `src/anima_lurcher/__main__.py` | module entrypoint | — | 10 |
| `tests/test_yolo26.py` | fallback and runtime shape checks | — | 20 |

## Architecture Detail (from paper)
### Inputs
- CLI args: backend, batch size.
- Config hyperparameters from TOML.

### Outputs
- Dict-like runtime report:
  - backend
  - yolo26_loaded
  - output tensor shapes

### Algorithm
```python
runtime = resolve_backend(args.backend)
cfg = load_config()
tracker = build_model_from_config(cfg)
yolo_runtime, yolo_model = load_yolo26(cfg.yolo26.base_model)
out = tracker(template, search)
```

## Dependencies
```toml
ultralytics = ">=8.3"
```

## Data Requirements
| Asset | Size | Path | Download |
|---|---:|---|---|
| YOLO26 weights (optional in smoke mode) | TBD | models volume | gated |

## Test Plan
```bash
python -m anima_lurcher --backend cpu --batch 1
pytest -q tests/test_yolo26.py
```

## References
- Paper: §4.1(3)
- Feeds into: PRD-04, PRD-05
