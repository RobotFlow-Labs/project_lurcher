"""Training scaffold for LGTrackLite.

This file provides a deterministic dry-run trainer for phase-1 validation.
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from .config import load_config
from .device import add_backend_arg, resolve_backend
from .infer import build_model_from_config



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LGTrackLite dry-run training.")
    add_backend_arg(parser)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--batch", type=int, default=2)
    return parser.parse_args()



def main() -> None:
    args = parse_args()
    cfg = load_config()
    runtime = resolve_backend(args.backend)

    model = build_model_from_config().train()
    device = torch.device(runtime.torch_device)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr_head)

    for step in range(args.steps):
        template = torch.randn(args.batch, 3, 128, 128, device=device)
        search = torch.randn(args.batch, 3, 256, 256, device=device)
        target_boxes = torch.rand(args.batch, 4, device=device)

        out = model(template, search)
        loss_bbox = F.l1_loss(out.pred_boxes, target_boxes)
        selector_target = out.selector_labels
        selector_loss = F.binary_cross_entropy(out.selector_probs, selector_target)
        loss = loss_bbox + 0.1 * out.sim_loss + 0.05 * selector_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        print(
            {
                "step": step,
                "loss": float(loss.item()),
                "loss_bbox": float(loss_bbox.item()),
                "loss_orr": float(out.sim_loss.item()),
                "loss_selector": float(selector_loss.item()),
                "backend": runtime.backend,
            }
        )


if __name__ == "__main__":
    main()
