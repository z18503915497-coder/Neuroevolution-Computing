from __future__ import annotations

import math
from collections import OrderedDict

import torch
from torch import nn


ACTIVATIONS = {"relu", "tanh"}
NORMS = {"none", "batchnorm", "layernorm"}
INITS = {"he", "xavier", "gaussian"}


def make_activation(name: str) -> nn.Module:
    name = str(name).lower()
    if name == "relu":
        return nn.ReLU(inplace=False)
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"unknown activation: {name}")


def make_norm(name: str, width: int) -> nn.Module | None:
    name = str(name).lower()
    if name == "none":
        return None
    if name == "batchnorm":
        return nn.BatchNorm1d(width)
    if name == "layernorm":
        return nn.LayerNorm(width)
    raise ValueError(f"unknown normalization: {name}")


def init_linear(linear: nn.Linear, scheme: str, gaussian_sigma: float | None) -> None:
    """Explicit research initialization; never rely on PyTorch defaults."""
    scheme = str(scheme).lower()
    fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(linear.weight)
    if scheme == "he":
        nn.init.kaiming_normal_(linear.weight, mode="fan_in", nonlinearity="relu")
    elif scheme == "xavier":
        nn.init.xavier_normal_(linear.weight)
    elif scheme == "gaussian":
        if gaussian_sigma is None or float(gaussian_sigma) <= 0:
            raise ValueError("gaussian init requires positive gaussian_sigma")
        nn.init.normal_(linear.weight, mean=0.0, std=float(gaussian_sigma))
    else:
        raise ValueError(f"unknown init scheme: {scheme}")
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


def theoretical_chi(scheme: str, fan_in: int, fan_out: int, gaussian_sigma: float | None) -> float:
    """Per-layer signal multiplier chi as defined by formulas (1.5)-(1.7)."""
    scheme = str(scheme).lower()
    if scheme == "he":
        return 1.0
    if scheme == "xavier":
        return 0.5
    if scheme == "gaussian":
        if gaussian_sigma is None:
            raise ValueError("gaussian init requires gaussian_sigma")
        return fan_in * float(gaussian_sigma) ** 2 / 2.0
    raise ValueError(f"unknown init scheme: {scheme}")


class DeepMLP(nn.Module):
    """Fully connected network (1.1): L hidden blocks Linear -> Norm -> activation, then logits."""

    def __init__(
        self,
        input_dim: int = 784,
        num_classes: int = 10,
        width: int = 256,
        depth: int = 16,
        activation: str = "relu",
        norm: str = "none",
        init: str = "he",
        gaussian_sigma: float | None = None,
    ):
        super().__init__()
        if int(depth) < 1:
            raise ValueError("depth must be >= 1")
        if int(width) < 1:
            raise ValueError("width must be >= 1")
        self.input_dim = int(input_dim)
        self.width = int(width)
        self.depth = int(depth)
        self.activation_name = str(activation).lower()
        self.norm_name = str(norm).lower()
        self.init_name = str(init).lower()

        blocks: list[nn.Sequential] = []
        for layer_index in range(self.depth):
            in_dim = self.input_dim if layer_index == 0 else self.width
            modules: list[nn.Module] = [nn.Linear(in_dim, self.width)]
            norm_module = make_norm(self.norm_name, self.width)
            if norm_module is not None:
                modules.append(norm_module)
            modules.append(make_activation(self.activation_name))
            blocks.append(nn.Sequential(*modules))
        self.blocks = nn.ModuleList(blocks)
        self.classifier = nn.Linear(self.width, int(num_classes))

        for module in self.modules():
            if isinstance(module, nn.Linear):
                init_linear(module, self.init_name, gaussian_sigma)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = x.flatten(1)
        for block in self.blocks:
            h = block(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))

    def hidden_layers(self) -> "OrderedDict[str, nn.Module]":
        return OrderedDict(
            (f"h{index + 1}", block[-1]) for index, block in enumerate(self.blocks)
        )

    def diagnostic_parameter_groups(self) -> "OrderedDict[str, list[nn.Parameter]]":
        groups: "OrderedDict[str, list[nn.Parameter]]" = OrderedDict()
        for index, block in enumerate(self.blocks):
            params: list[nn.Parameter] = []
            for module in block:
                params.extend(list(module.parameters(recurse=False)))
            groups[f"h{index + 1}"] = params
        groups["output"] = list(self.classifier.parameters())
        return groups

    def linear_layer_count(self) -> int:
        return self.depth + 1

    def per_layer_fan(self) -> list[tuple[int, int]]:
        fans = [(self.input_dim, self.width)]
        fans.extend([(self.width, self.width)] * (self.depth - 1))
        fans.append((self.width, self.classifier.out_features))
        return fans
