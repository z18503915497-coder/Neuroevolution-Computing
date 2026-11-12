# -*- coding: utf-8 -*-
"""Sinusoidal time embedding (7.8)."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def sinusoidal_embedding(t: Tensor, dim: int = 128) -> Tensor:
    if int(dim) % 2 != 0:
        raise ValueError("embedding dimension must be even")
    half = int(dim) // 2
    index = torch.arange(half, dtype=torch.float64)
    omega = torch.exp(-math.log(10000.0) * 2.0 * index / float(dim))
    angles = t.to(torch.float64).reshape(-1, 1) * omega.reshape(1, -1)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int = 128, width: int = 256):
        super().__init__()
        self.dim = int(dim)
        self.net = nn.Sequential(
            nn.Linear(self.dim, int(width)),
            nn.SiLU(),
            nn.Linear(int(width), int(width)),
        )

    def forward(self, t: Tensor) -> Tensor:
        embedding = sinusoidal_embedding(t, self.dim)
        return self.net(embedding.to(next(self.parameters()).dtype))
