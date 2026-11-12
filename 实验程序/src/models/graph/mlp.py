# -*- coding: utf-8 -*-
"""Graph-free perceptron with the same depth and width as the graph models."""
from __future__ import annotations

import torch
from torch import nn

from .base import GraphModelBase


class GraphMLP(GraphModelBase):
    def __init__(
        self,
        num_features: int,
        num_classes: int,
        *,
        width: int = 64,
        depth: int = 2,
        dropout: float = 0.5,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        dims = [int(num_features)] + [int(width)] * (int(depth) - 1) + [int(num_classes)]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.layer_names = tuple(f"layer_{index}" for index in range(len(self.layers)))
        self.dropout = float(dropout)
        for index, layer in enumerate(self.layers):
            setattr(self, f"layer_{index}", layer)

    def forward_features(self, x: torch.Tensor, edge_index: torch.Tensor | None = None) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        hidden = x
        for index, layer in enumerate(self.layers):
            hidden = layer(hidden)
            if index < len(self.layers) - 1:
                hidden = torch.relu(hidden)
                hidden = torch.dropout(hidden, p=self.dropout, train=self.training)
            outputs.append(hidden)
        return outputs
