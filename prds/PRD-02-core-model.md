# PRD-02: Core Model Architecture (LGTrack)

> Module: LURCHER | Priority: P0
> Depends on: PRD-01
> Status: ⬜ Not started

## Objective
Implement the core LGTrack-style model blocks (SGLA, GGCA, ORR) and assemble a runnable tracker class.

## Context (from paper)
The paper introduces three co-designed components:
- GGCA for lightweight global spatial/channel enhancement (§3.2)
- SGLA to select deep layers adaptively and reduce redundant computation (§3.3)
- ORR training strategy via Cox-process masking and consistency loss (§3.4)

## Acceptance Criteria
- [ ] SGLA selector outputs layer probabilities and labels.
- [ ] GGCA supports grouped channels and Avg+Max pooling branches.
- [ ] ORR masking pipeline returns differentiable consistency loss.
- [ ] Assembled model forward returns `pred_boxes`, `score_map`, and training losses.
- [ ] Test: `pytest -q tests/test_model_shapes.py` passes.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|---|---|---|---:|
| `src/anima_lurcher/model/sgla.py` | layer selector + similarity labels | §3.3 Eq(8-11) | 90 |
| `src/anima_lurcher/model/attention.py` | GGCA | §3.2 Eq(4-7) | 90 |
| `src/anima_lurcher/model/occlusion.py` | Cox masking + ORR loss | §3.4 Eq(12) | 110 |
| `src/anima_lurcher/model/lgtrack.py` | assembled model | §3.1-3.4 | 220 |
| `tests/test_model_shapes.py` | shape + smoke tests | — | 50 |

## Architecture Detail (from paper)
### Inputs
- `template`: `Tensor[B,3,128,128]`
- `search`: `Tensor[B,3,256,256]`

### Outputs
- `pred_boxes`: `Tensor[B,4]`
- `score_map`: `Tensor[B,1,H',W']`
- `sim_loss`: scalar

### Algorithm
```python
# Paper Section 3
z_tokens, x_tokens = patch_embed(template), patch_embed(search)
tokens = concat(z_tokens, x_tokens)

# SGLA (Eq. 8-11)
selector_probs = MLP(tokens[:, 0])
active_layers = select_layers(selector_probs)
tokens = run_transformer_with_dynamic_activation(tokens, active_layers)

# GGCA (Eq. 4-7)
feature_map = reshape_search_tokens(tokens)
feature_map = GGCA(feature_map)

# heads + ORR (Eq. 12)
pred = head(feature_map)
loss_orr = mse(clean_template_repr, masked_template_repr)
```

## Dependencies
```toml
torch = ">=2.0"
torchvision = ">=0.15"
```

## Data Requirements
| Asset | Size | Path | Download |
|---|---:|---|---|
| Paper hyperparameters | n/a | `configs/default.toml` | local |

## Test Plan
```bash
pytest -q tests/test_model_shapes.py
python -m anima_lurcher --backend cpu --batch 1
```

## References
- Paper: §3.2, §3.3, §3.4
- Reference impl: `repositories/LGTrack/lib/models/lgtrack/`
- Depends on: PRD-01
- Feeds into: PRD-03
