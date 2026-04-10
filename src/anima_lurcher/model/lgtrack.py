"""Minimal LGTrack-style tracker scaffold for LURCHER.

Implements paper-grounded building blocks:
- Dynamic layer selection (SGLA)
- GGCA feature refinement
- ORR masking loss

This is intentionally lightweight and testable for phase-1 bootstrap.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .attention import GGCA
from .occlusion import cox_occlusion_mask, orr_mse_loss
from .sgla import SGLASelector, select_layers, similarity_labels


@dataclass(frozen=True)
class LGTrackOutput:
    pred_boxes: torch.Tensor
    score_map: torch.Tensor
    sim_loss: torch.Tensor
    selector_probs: torch.Tensor
    selector_labels: torch.Tensor


class LGTrackLite(nn.Module):
    """Patch-token tracker with dynamic deep-layer activation."""

    def __init__(
        self,
        embed_dim: int = 192,
        depth: int = 12,
        heads: int = 3,
        start_layer: int = 8,
        enabled_layers: int = 1,
        selector_hidden_dim: int = 160,
        ggca_groups: int = 4,
        ggca_reduction: int = 16,
        template_size: int = 128,
        search_size: int = 256,
        patch_size: int = 16,
        mask_ratio: float = 0.3,
        block_size: int = 16,
        gaussian_sigma_scale: float = 64.0,
    ) -> None:
        super().__init__()

        if start_layer >= depth - 1:
            raise ValueError("start_layer must be strictly smaller than depth - 1")

        self.embed_dim = embed_dim
        self.depth = depth
        self.start_layer = start_layer
        self.enabled_layers = enabled_layers
        self.template_size = template_size
        self.search_size = search_size
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.block_size = block_size
        self.gaussian_sigma_scale = gaussian_sigma_scale

        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.transformer_blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=embed_dim,
                    nhead=heads,
                    dim_feedforward=embed_dim * 4,
                    dropout=0.0,
                    batch_first=True,
                )
                for _ in range(depth)
            ]
        )

        self.selector = SGLASelector(
            input_dim=embed_dim,
            output_dim=depth - 1 - start_layer,
            hidden_dim=selector_hidden_dim,
        )

        search_hw = search_size // patch_size
        self.ggca = GGCA(channels=embed_dim, groups=ggca_groups, reduction=ggca_reduction)

        self.box_head = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, 4, kernel_size=1),
        )
        self.score_head = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, 1, kernel_size=1),
        )
        self._search_hw = search_hw

    def _tokens(self, template: torch.Tensor, search: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        tz = self.patch_embed(template).flatten(2).transpose(1, 2)
        sx = self.patch_embed(search).flatten(2).transpose(1, 2)
        t_len = tz.shape[1]
        s_len = sx.shape[1]
        tokens = torch.cat([tz, sx], dim=1)
        return tokens, t_len, s_len

    def _run_with_selection(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = tokens
        mid = None
        selector_probs = None
        absolute_layers = None

        for i, block in enumerate(self.transformer_blocks):
            if i < self.start_layer:
                x = block(x)
                continue

            if i == self.start_layer:
                x = block(x)
                mid = x.detach()
                selector_probs = self.selector(x[:, 0])
                absolute_layers = select_layers(selector_probs, self.enabled_layers, self.start_layer)
                continue

            active_idx = torch.where(absolute_layers == i)[0]
            if active_idx.numel() > 0:
                x_active = block(x[active_idx])
                x = x.clone()
                x[active_idx] = x_active

        if mid is None or selector_probs is None:
            raise RuntimeError("SGLA selection state was not initialized")

        candidates = []
        temp = mid
        for i in range(self.start_layer + 1, self.depth):
            temp = self.transformer_blocks[i](temp)
            candidates.append(temp)

        labels = similarity_labels(mid, candidates)
        return x, selector_probs, labels

    def _orr_loss(self, template: torch.Tensor, search: torch.Tensor, clean_tokens: torch.Tensor, t_len: int) -> torch.Tensor:
        mask = cox_occlusion_mask(
            batch_size=template.shape[0],
            image_height=template.shape[-2],
            image_width=template.shape[-1],
            block_size=self.block_size,
            mask_ratio=self.mask_ratio,
            device=template.device,
            sigma_scale=self.gaussian_sigma_scale,
        )
        masked_template = template * mask
        masked_tokens, _, _ = self._tokens(masked_template, search)
        masked_tokens, _, _ = self._run_with_selection(masked_tokens)
        return orr_mse_loss(clean_tokens[:, :t_len], masked_tokens[:, :t_len])

    def forward(self, template: torch.Tensor, search: torch.Tensor) -> LGTrackOutput:
        tokens, t_len, s_len = self._tokens(template, search)
        tokens, selector_probs, selector_labels = self._run_with_selection(tokens)

        search_tokens = tokens[:, t_len : t_len + s_len]
        b, n, c = search_tokens.shape
        hw = int(n**0.5)
        feat = search_tokens.transpose(1, 2).reshape(b, c, hw, hw)
        feat = self.ggca(feat)

        score_map = self.score_head(feat)
        box_map = self.box_head(feat)

        pooled = F.adaptive_avg_pool2d(box_map, output_size=1).flatten(1)
        pred_boxes = torch.sigmoid(pooled)

        sim_loss = self._orr_loss(template, search, tokens, t_len) if self.training else torch.zeros((), device=template.device)

        return LGTrackOutput(
            pred_boxes=pred_boxes,
            score_map=score_map,
            sim_loss=sim_loss,
            selector_probs=selector_probs,
            selector_labels=selector_labels,
        )
