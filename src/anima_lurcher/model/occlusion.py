"""Occlusion-robust masking utilities (paper Section 3.4)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F



def build_center_gaussian_intensity(height: int, width: int, sigma_scale: float = 64.0) -> torch.Tensor:
    """Build normalized center-focused intensity map."""
    cy = (height - 1) / 2.0
    cx = (width - 1) / 2.0
    ys = torch.arange(height, dtype=torch.float32)
    xs = torch.arange(width, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    sigma = max(1.0, sigma_scale * max(height, width) / 128.0)
    dist2 = (yy - cy).pow(2) + (xx - cx).pow(2)
    intensity = torch.exp(-dist2 / (2.0 * sigma * sigma))
    return intensity / intensity.sum().clamp_min(1e-8)



def cox_occlusion_mask(
    batch_size: int,
    image_height: int,
    image_width: int,
    block_size: int,
    mask_ratio: float,
    device: torch.device,
    sigma_scale: float = 64.0,
) -> torch.Tensor:
    """Approximate Cox-process-style mask using center-weighted multinomial draws."""
    if image_height % block_size != 0 or image_width % block_size != 0:
        raise ValueError("image dimensions must be divisible by block_size")

    h = image_height // block_size
    w = image_width // block_size
    patches = h * w
    masked_patches = max(1, int(round(mask_ratio * patches)))

    probs = build_center_gaussian_intensity(h, w, sigma_scale=sigma_scale).to(device).reshape(-1)
    probs = probs / probs.sum().clamp_min(1e-8)

    patch_mask = torch.ones((batch_size, patches), device=device)
    for i in range(batch_size):
        idx = torch.multinomial(probs, num_samples=masked_patches, replacement=False)
        patch_mask[i, idx] = 0.0

    patch_mask = patch_mask.view(batch_size, 1, h, w)
    image_mask = F.interpolate(patch_mask, size=(image_height, image_width), mode="nearest")
    return image_mask



def orr_mse_loss(reference_tokens: torch.Tensor, masked_tokens: torch.Tensor) -> torch.Tensor:
    """MSE consistency loss between clean and masked template token embeddings."""
    return torch.mean((reference_tokens - masked_tokens.detach()) ** 2)



def hamming_window(size: int, device: torch.device) -> torch.Tensor:
    win_1d = torch.hann_window(size, device=device)
    return torch.outer(win_1d, win_1d)
