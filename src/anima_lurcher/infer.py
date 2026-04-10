"""Inference entrypoint for phase-1 LURCHER scaffold."""

from __future__ import annotations

import argparse

import torch

from .config import load_config
from .device import add_backend_arg, resolve_backend
from .model import LGTrackLite
from .yolo26 import load_yolo26



def build_model_from_config() -> LGTrackLite:
    cfg = load_config()
    model = LGTrackLite(
        start_layer=cfg.sgla.start_layer,
        enabled_layers=cfg.sgla.enabled_layers,
        selector_hidden_dim=cfg.sgla.selector_hidden_dim,
        ggca_groups=cfg.ggca.groups,
        ggca_reduction=cfg.ggca.reduction,
        template_size=128,
        search_size=256,
        patch_size=16,
        mask_ratio=cfg.orr.mask_ratio,
        block_size=cfg.orr.block_size,
        gaussian_sigma_scale=cfg.orr.gaussian_sigma_scale,
    )
    return model



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LGTrackLite inference smoke test.")
    add_backend_arg(parser)
    parser.add_argument("--batch", type=int, default=1)
    return parser.parse_args()



def main() -> None:
    args = parse_args()
    runtime = resolve_backend(args.backend)
    cfg = load_config()

    runtime_yolo, _ = load_yolo26(cfg.yolo26.base_model, backend=runtime.backend)

    model = build_model_from_config()
    model.eval()

    device = torch.device(runtime.torch_device)
    model.to(device)

    template = torch.randn(args.batch, 3, 128, 128, device=device)
    search = torch.randn(args.batch, 3, 256, 256, device=device)

    with torch.no_grad():
        out = model(template, search)

    print(
        {
            "backend": runtime.backend,
            "torch_device": runtime.torch_device,
            "yolo26_loaded": runtime_yolo.loaded,
            "pred_boxes_shape": tuple(out.pred_boxes.shape),
            "score_map_shape": tuple(out.score_map.shape),
        }
    )


if __name__ == "__main__":
    main()
