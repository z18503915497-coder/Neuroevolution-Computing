# -*- coding: utf-8 -*-
"""Epsilon network: width 256, depth 6, time vector added to every hidden layer."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .time_embedding import TimeEmbedding


class EpsilonMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 2,
        width: int = 256,
        depth: int = 6,
        embed_dim: int = 128,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.width = int(width)
        self.depth = int(depth)
        self.time_embedding = TimeEmbedding(embed_dim, width)
        self.input_layer = nn.Linear(self.input_dim, self.width)
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(self.width, self.width) for _ in range(self.depth)]
        )
        self.time_projections = nn.ModuleList(
            [nn.Linear(self.width, self.width, bias=False) for _ in range(self.depth)]
        )
        self.output_layer = nn.Linear(self.width, self.input_dim)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        embedding = self.time_embedding(t)
        hidden = self.input_layer(x)
        for linear, projection in zip(self.hidden_layers, self.time_projections):
            hidden = F.silu(linear(hidden) + projection(embedding))
        return self.output_layer(hidden)

    def num_parameters(self) -> int:
        return int(sum(parameter.numel() for parameter in self.parameters()))
