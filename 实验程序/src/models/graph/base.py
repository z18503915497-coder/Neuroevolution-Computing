# -*- coding: utf-8 -*-
"""Shared graph-model interface required by Lab 5 Task 1."""
from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn


class GraphModelBase(nn.Module):
    """``logits = model(x, edge_index)`` and ``hidden = model.forward_features(...)``."""

    layer_names: tuple[str, ...] = ()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x, edge_index)[-1]

    def forward_features(self, x: torch.Tensor, edge_index: torch.Tensor) -> list[torch.Tensor]:
        raise NotImplementedError

    def hidden_layers(self) -> "OrderedDict[str, nn.Module]":
        modules = OrderedDict()
        for index, name in enumerate(self.layer_names[:-1]):
            modules[name] = getattr(self, name)
        return modules

    def diagnostic_parameter_groups(self) -> "OrderedDict[str, list[nn.Parameter]]":
        groups = OrderedDict()
        for index, name in enumerate(self.layer_names):
            module = getattr(self, name)
            groups[name] = [parameter for parameter in module.parameters() if parameter.requires_grad]
        return groups

    @property
    def classifier(self) -> nn.Module:
        return getattr(self, self.layer_names[-1])
