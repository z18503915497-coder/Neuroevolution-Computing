# -*- coding: utf-8 -*-
"""GCN layer (5.4) and a GCN model implemented in native PyTorch."""
from __future__ import annotations

import torch
from torch import nn

from .base import GraphModelBase


class GCNConv(nn.Module):
    """``H' = sigma(A_hat H W)`` with ``A_hat = D_tilde^{-1/2}(A+I)D_tilde^{-1/2}``."""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = True):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.weight = nn.Parameter(torch.empty(self.in_channels, self.out_channels))
        self.bias = nn.Parameter(torch.empty(self.out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = int(x.size(0))
        loops = torch.arange(num_nodes, device=x.device, dtype=torch.long)
        self_loops = torch.stack([loops, loops], dim=0)
        if edge_index.numel():
            edge = torch.cat([edge_index.to(torch.long), self_loops], dim=1)
        else:
            edge = self_loops
        deg = torch.bincount(edge[0], minlength=num_nodes).to(x.dtype).clamp(min=1.0)
        norm = deg[edge[0]].pow(-0.5) * deg[edge[1]].pow(-0.5)
        aggregated = x.new_zeros((num_nodes, x.size(1)))
        aggregated.index_add_(0, edge[0], x[edge[1]] * norm.unsqueeze(1))
        output = aggregated @ self.weight
        if self.bias is not None:
            output = output + self.bias
        return output


class GCN(GraphModelBase):
    def __init__(
        self,
        num_features: int,
        num_classes: int,
        *,
        width: int = 64,
        depth: int = 2,
        dropout: float = 0.5,
        residual: bool = False,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        dims = [int(num_features)] + [int(width)] * (int(depth) - 1) + [int(num_classes)]
        self.layers = nn.ModuleList([GCNConv(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.layer_names = tuple(f"layer_{index}" for index in range(len(self.layers)))
        self.dropout = float(dropout)
        self.residual = bool(residual)
        for index, layer in enumerate(self.layers):
            setattr(self, f"layer_{index}", layer)

    def forward_features(self, x: torch.Tensor, edge_index: torch.Tensor) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        hidden = x
        for index, layer in enumerate(self.layers):
            update = layer(hidden, edge_index)
            if (
                self.residual
                and index < len(self.layers) - 1
                and hidden.size(-1) == update.size(-1)
            ):
                update = hidden + update
            hidden = update
            if index < len(self.layers) - 1:
                hidden = torch.relu(hidden)
                hidden = torch.dropout(hidden, p=self.dropout, train=self.training)
            outputs.append(hidden)
        return outputs
