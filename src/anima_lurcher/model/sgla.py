"""Similarity-Guided Layer Adaptation (SGLA) selector."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class SGLASelector(nn.Module):
    """Three-layer MLP selector over layer logits.

    Given a compact token representation, predicts activation probability for
    candidate layers after `start_layer`.
    """

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 160) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x), inplace=True)
        x = F.relu(self.fc2(x), inplace=True)
        return torch.sigmoid(self.fc3(x))



def select_layers(probabilities: torch.Tensor, enabled_layers: int, start_layer: int) -> torch.Tensor:
    """Return sorted absolute layer indices for each batch element."""
    _, idx = torch.topk(probabilities, k=enabled_layers, dim=1)
    idx = torch.sort(idx, dim=1).values
    return idx + (start_layer + 1)



def similarity_labels(reference: torch.Tensor, candidates: list[torch.Tensor]) -> torch.Tensor:
    """Build one-hot labels from cosine-similarity argmax (Eq. 11 style)."""
    if not candidates:
        raise ValueError("candidates must be non-empty")

    sims = []
    for cand in candidates:
        sim = F.cosine_similarity(reference, cand, dim=-1).mean(dim=1)
        sims.append(sim)
    sim_tensor = torch.stack(sims, dim=1)

    labels = torch.zeros_like(sim_tensor)
    labels.scatter_(1, sim_tensor.argmax(dim=1, keepdim=True), 1.0)
    return labels
