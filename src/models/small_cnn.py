from __future__ import annotations

import torch
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, width: int = 64, depth: int = 4, num_classes: int = 10):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")
        layers: list[nn.Module] = []
        in_channels = 3
        for index in range(int(depth)):
            layers.extend(
                [
                    nn.Conv2d(in_channels, int(width), kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(int(width)),
                    nn.ReLU(inplace=True),
                ]
            )
            in_channels = int(width)
            if index < int(depth) - 1:
                layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(int(width), int(num_classes))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))


def build_model(config: dict) -> nn.Module:
    model_cfg = config["model"]
    name = str(model_cfg["name"]).lower()
    if name in {"small_cnn", "smallcnn"}:
        return SmallCNN(
            width=int(model_cfg["width"]),
            depth=int(model_cfg["depth"]),
            num_classes=int(model_cfg.get("num_classes", 10)),
        )
    raise ValueError(f"unknown model: {model_cfg['name']}")
