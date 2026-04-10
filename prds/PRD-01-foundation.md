# PRD-01: Foundation & Config

> Module: LURCHER | Priority: P0
> Depends on: None
> Status: ⬜ Not started

## Objective
Establish a deterministic, testable project foundation with configuration, backend selection, and dataset preflight tooling.

## Context (from paper)
LGTrack uses specific model/training settings (ViT depth, `l*`, augmentation, optimizer/LR schedule) that must be represented explicitly for reproducibility.

Paper reference: §4.1 (Implementation Details).

## Acceptance Criteria
- [ ] Typed config loader captures paper parameters and wave-specific overrides.
- [ ] Runtime backend resolver supports `auto|mlx|cuda|cpu`.
- [ ] Dataset preflight script checks shared paths without mutating shared storage.
- [ ] Unit tests cover config loading and backend resolution.
- [ ] Test: `pytest -q` passes for foundation tests.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|---|---|---|---:|
| `configs/default.toml` | paper + wave settings | §4.1 | 80 |
| `src/anima_lurcher/config.py` | typed loader | §4.1 | 120 |
| `src/anima_lurcher/device.py` | backend selection | wave requirement | 90 |
| `scripts/download_data.sh` | dataset preflight | §4 datasets | 40 |
| `tests/test_config.py` | config tests | — | 40 |
| `tests/test_device.py` | backend tests | — | 40 |

## Architecture Detail (from paper)
### Inputs
- `configs/default.toml`: module metadata, paper hyperparameters, data paths.

### Outputs
- `LurcherConfig` object with immutable typed fields.
- `RuntimeDevice` object carrying resolved backend + torch device.

### Algorithm
```python
# Config + backend bootstrap
cfg = load_config("configs/default.toml")
runtime = resolve_backend(requested="auto")
assert runtime.backend in {"mlx", "cuda", "cpu"}
```

## Dependencies
```toml
tomli = ">=2.0"  # py<3.11
```

## Data Requirements
| Asset | Size | Path | Download |
|---|---:|---|---|
| Shared dataset root | n/a | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/` | mounted volume |

## Test Plan
```bash
pytest -q tests/test_config.py tests/test_device.py
bash -n scripts/download_data.sh
```

## References
- Paper: §4.1
- Local implementation scaffold: `src/anima_lurcher/config.py`, `src/anima_lurcher/device.py`
- Feeds into: PRD-02
