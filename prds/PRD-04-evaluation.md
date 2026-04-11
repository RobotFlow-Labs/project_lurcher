# PRD-04: Evaluation & Reproduction

> Module: LURCHER | Priority: P1
> Depends on: PRD-03
> Status: ✅ Code-ready (numbers deferred to post-NIGHTHAWK training)

## Objective
Establish repeatable benchmark evaluation against paper metrics and produce a delta report.

## Context (from paper)
Paper evaluates on DTB70, UAVDT, UAV123 and reports key metrics including Prec/Succ/FPS (Table 1, Table 2).

## Acceptance Criteria
- [ ] Dataset adapters exist for DTB70/UAVDT/UAV123 metadata and sequence iteration.
- [ ] Evaluation script computes Precision and Success consistently.
- [ ] Benchmark report compares paper values to local runs.
- [ ] Reproduction log records runtime hardware and config hash.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|---|---|---|---:|
| `src/anima_lurcher/eval.py` | benchmark runner | §4.2 | 160 |
| `src/anima_lurcher/data/uav_eval.py` | dataset adapters | §4 datasets | 160 |
| `reports/repro-2602.13636.md` | paper-vs-local report | Table 1/2 | 100 |
| `tests/test_eval_metrics.py` | metric sanity checks | — | 70 |

## Architecture Detail (from paper)
### Inputs
- Sequence frames + GT boxes.
- Tracker predictions per frame.

### Outputs
- Precision, Success, FPS summaries by dataset.

### Algorithm
```python
for sequence in dataset:
    pred = run_tracker(sequence)
    prec = precision_metric(pred, gt)
    succ = success_auc(pred, gt)
aggregate_and_compare_with_paper_tables()
```

## Dependencies
```toml
numpy = ">=1.24"
opencv-python-headless = ">=4.9"
```

## Data Requirements
| Asset | Size | Path | Download |
|---|---:|---|---|
| DTB70 | 70 seq | shared datasets | manual/gated |
| UAVDT | ~80k frames | shared datasets | manual/gated |
| UAV123 | 123 seq | shared datasets | manual/gated |

## Test Plan
```bash
pytest -q tests/test_eval_metrics.py
python -m anima_lurcher.eval --backend cuda --dataset UAVDT --subset smoke
```

## References
- Paper: §4.2, Table 1, Table 2
- Depends on: PRD-03
- Feeds into: PRD-07
