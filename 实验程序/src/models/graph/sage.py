# -*- coding: utf-8 -*-
"""GraphSAGE layer (5.5) and model implemented in native PyTorch."""
from __future__ import annotations

import torch
from torch import nn

from .base import GraphModelBase


class SAGEConv(nn.Module):
    """``h_i' = sigma(W [h_i; mean_{j in N(i)} h_j])`` with zero mean for isolated nodes."""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = True):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.weight = nn.Parameter(torch.empty(2 * self.in_channels, self.out_channels))
        self.bias = nn.Parameter(torch.empty(self.out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = int(x.size(0))
        if edge_index.numel():
            degree = torch.bincount(edge_index[0], minlength=num_nodes).to(x.dtype)
            neighbor_sum = x.new_zeros((num_nodes, x.size(1)))
            neighbor_sum.index_add_(0, edge_index[0], x[edge_index[1]])
            neighbor_mean = neighbor_sum / degree.clamp(min=1.0).unsqueeze(1)
            neighbor_mean[degree == 0] = 0.0
        else:
            neighbor_mean = x.new_zeros((num_nodes, x.size(1)))
        concatenated = torch.cat([x, neighbor_mean], dim=1)
        output = concatenated @ self.weight
        if self.bias is not None:
            output = output + self.bias
        return output


class GraphSAGE(GraphModelBase):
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
        self.layers = nn.ModuleList([SAGEConv(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.layer_names = tuple(f"layer_{index}" for index in range(len(self.layers)))
        self.dropout = float(dropout)
        for index, layer in enumerate(self.layers):
            setattr(self, f"layer_{index}", layer)

    def forward_features(self, x: torch.Tensor, edge_index: torch.Tensor) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        hidden = x
        for index, layer in enumerate(self.layers):
            hidden = layer(hidden, edge_index)
            if index < len(self.layers) - 1:
                hidden = torch.relu(hidden)
                hidden = torch.dropout(hidden, p=self.dropout, train=self.training)
            outputs.append(hidden)
        return outputs
