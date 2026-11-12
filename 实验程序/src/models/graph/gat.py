# -*- coding: utf-8 -*-
"""GAT layer (5.6) and model implemented in native PyTorch.

Hidden layers use 8 heads of 8 features and concatenate them; the output layer
uses 8 heads and averages their class scores, following section 8.1.3.
"""
from __future__ import annotations

import torch
from torch import nn

from .base import GraphModelBase


def _scatter_softmax(scores: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    heads = scores.size(1)
    expanded = index.view(-1, 1).expand(-1, heads)
    maximum = torch.full(
        (num_nodes, heads), -float("inf"), dtype=scores.dtype, device=scores.device
    )
    maximum.scatter_reduce_(0, expanded, scores, reduce="amax", include_self=True)
    shifted = scores - maximum.gather(0, expanded)
    exponent = torch.exp(shifted)
    normalizer = torch.zeros((num_nodes, heads), dtype=scores.dtype, device=scores.device)
    normalizer.index_add_(0, index, exponent)
    return exponent / normalizer.gather(0, expanded).clamp(min=1e-16)


class GATConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        heads: int = 1,
        concat: bool = True,
        negative_slope: float = 0.2,
        bias: bool = True,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.heads = int(heads)
        self.concat = bool(concat)
        self.negative_slope = float(negative_slope)
        self.lin = nn.Linear(self.in_channels, self.heads * self.out_channels, bias=False)
        self.att_src = nn.Parameter(torch.empty(self.heads, self.out_channels))
        self.att_dst = nn.Parameter(torch.empty(self.heads, self.out_channels))
        total = self.heads * self.out_channels if self.concat else self.out_channels
        self.bias = nn.Parameter(torch.empty(total)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = int(x.size(0))
        projected = self.lin(x).view(num_nodes, self.heads, self.out_channels)
        loops = torch.arange(num_nodes, device=x.device, dtype=torch.long)
        self_loops = torch.stack([loops, loops], dim=0)
        if edge_index.numel():
            edge = torch.cat([edge_index.to(torch.long), self_loops], dim=1)
        else:
            edge = self_loops
        src, dst = edge[0], edge[1]
        scores = (projected[src] * self.att_src).sum(dim=-1)
        scores = scores + (projected[dst] * self.att_dst).sum(dim=-1)
        scores = torch.nn.functional.leaky_relu(scores, negative_slope=self.negative_slope)
        attention = _scatter_softmax(scores, dst, num_nodes)

        aggregated = x.new_zeros((num_nodes, self.heads, self.out_channels))
        for head in range(self.heads):
            aggregated[:, head, :].index_add_(
                0, dst, attention[:, head].unsqueeze(1) * projected[src, head, :]
            )
        if self.concat:
            output = aggregated.reshape(num_nodes, self.heads * self.out_channels)
        else:
            output = aggregated.mean(dim=1)
        if self.bias is not None:
            output = output + self.bias
        return output


class GAT(GraphModelBase):
    def __init__(
        self,
        num_features: int,
        num_classes: int,
        *,
        width: int = 64,
        depth: int = 2,
        dropout: float = 0.5,
        heads: int = 8,
        head_dim: int = 8,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.heads = int(heads)
        self.head_dim = int(head_dim)
        layers: list[nn.Module] = []
        in_channels = int(num_features)
        for index in range(int(depth)):
            if index < int(depth) - 1:
                layers.append(
                    GATConv(
                        in_channels,
                        self.head_dim,
                        heads=self.heads,
                        concat=True,
                    )
                )
                in_channels = self.heads * self.head_dim
            else:
                layers.append(
                    GATConv(
                        in_channels,
                        int(num_classes),
                        heads=self.heads,
                        concat=False,
                    )
                )
        self.layers = nn.ModuleList(layers)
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
