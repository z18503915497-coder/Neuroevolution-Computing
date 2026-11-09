from __future__ import annotations

import math
from collections import OrderedDict

from torch import nn

from .deep_mlp import init_linear, make_activation, make_norm


class ResidualBlock(nn.Module):
    """(1.11): h_out = h + alpha * (W2 * phi(N(W1 h + b1)) + b2)."""

    def __init__(self, width: int, activation: str = "relu", norm: str = "none", alpha: float = 1.0):
        super().__init__()
        modules: list[nn.Module] = [nn.Linear(width, width)]
        norm_module = make_norm(norm, width)
        if norm_module is not None:
            modules.append(norm_module)
        modules.append(make_activation(activation))
        modules.append(nn.Linear(width, width))
        self.branch = nn.Sequential(*modules)
        self.alpha = float(alpha)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.alpha * self.branch(h)


class ResidualMLP(nn.Module):
    """Stem (Linear->Norm->activation), L residual blocks, linear classifier.

    Depth follows the PDF: L blocks, i.e. 2L linear layers inside the residual
    part; total linear layers = 1 stem + 2L + 1 classifier.
    """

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
        residual_alpha: str = "one",
    ):
        super().__init__()
        if int(depth) < 1:
            raise ValueError("depth must be >= 1")
        self.input_dim = int(input_dim)
        self.width = int(width)
        self.depth = int(depth)
        self.activation_name = str(activation).lower()
        self.norm_name = str(norm).lower()
        self.init_name = str(init).lower()
        self.residual_alpha_mode = str(residual_alpha).lower()
        if self.residual_alpha_mode == "one":
            alpha = 1.0
        elif self.residual_alpha_mode == "inv_sqrt":
            alpha = 1.0 / math.sqrt(self.depth)
        else:
            raise ValueError(f"unknown residual alpha mode: {residual_alpha}")
        self.alpha = alpha

        stem_modules: list[nn.Module] = [nn.Linear(self.input_dim, self.width)]
        norm_module = make_norm(self.norm_name, self.width)
        if norm_module is not None:
            stem_modules.append(norm_module)
        stem_modules.append(make_activation(self.activation_name))
        self.stem = nn.Sequential(*stem_modules)

        self.blocks = nn.ModuleList(
            [
                ResidualBlock(
                    width=self.width,
                    activation=self.activation_name,
                    norm=self.norm_name,
                    alpha=alpha,
                )
                for _ in range(self.depth)
            ]
        )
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
        h = self.stem(x.flatten(1))
        for block in self.blocks:
            h = block(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))

    def hidden_layers(self) -> "OrderedDict[str, nn.Module]":
        layers: "OrderedDict[str, nn.Module]" = OrderedDict()
        layers["stem"] = self.stem[-1]
        for index, block in enumerate(self.blocks):
            layers[f"res{index + 1}"] = block
        return layers

    def diagnostic_parameter_groups(self) -> "OrderedDict[str, list[nn.Parameter]]":
        groups: "OrderedDict[str, list[nn.Parameter]]" = OrderedDict()
        stem_params: list[nn.Parameter] = []
        for module in self.stem:
            stem_params.extend(list(module.parameters(recurse=False)))
        groups["stem"] = stem_params
        for index, block in enumerate(self.blocks):
            block_params: list[nn.Parameter] = []
            for module in block.branch:
                block_params.extend(list(module.parameters(recurse=False)))
            groups[f"res{index + 1}"] = block_params
        groups["output"] = list(self.classifier.parameters())
        return groups

    def linear_layer_count(self) -> int:
        return 1 + 2 * self.depth + 1
