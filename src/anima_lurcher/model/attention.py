"""GGCA attention module from LGTrack paper (Section 3.2)."""

from __future__ import annotations

import torch
from torch import nn


class GGCA(nn.Module):
    """Global-Grouped Coordinate Attention.

    Input shape: [B, C, H, W]
    Output shape: [B, C, H, W]
    """

    def __init__(self, channels: int, groups: int = 4, reduction: int = 16) -> None:
        super().__init__()
        if channels % groups != 0:
            raise ValueError(f"channels ({channels}) must be divisible by groups ({groups})")

        self.channels = channels
        self.groups = groups
        self.group_channels = channels // groups
        reduced = max(1, self.group_channels // reduction)

        self.pool_h_avg = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_h_max = nn.AdaptiveMaxPool2d((None, 1))
        self.pool_w_avg = nn.AdaptiveAvgPool2d((1, None))
        self.pool_w_max = nn.AdaptiveMaxPool2d((1, None))

        self.shared_conv = nn.Sequential(
            nn.Conv2d(self.group_channels, reduced, kernel_size=1, stride=1),
            nn.BatchNorm2d(reduced),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, self.group_channels, kernel_size=1, stride=1),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        xg = x.reshape(b, self.groups, self.group_channels, h, w)
        xg_flat = xg.reshape(b * self.groups, self.group_channels, h, w)

        h_avg = self.pool_h_avg(xg_flat)
        h_max = self.pool_h_max(xg_flat)
        w_avg = self.pool_w_avg(xg_flat)
        w_max = self.pool_w_max(xg_flat)

        att_h = self.sigmoid(self.shared_conv(h_avg) + self.shared_conv(h_max))
        att_w = self.sigmoid(self.shared_conv(w_avg) + self.shared_conv(w_max))

        att_h = att_h.reshape(b, self.groups, self.group_channels, h, 1)
        att_w = att_w.reshape(b, self.groups, self.group_channels, 1, w)

        out = xg * att_h * att_w
        return out.reshape(b, c, h, w)
