# -*- coding: utf-8 -*-
"""SimCLR encoder and projection head for Lab 4."""
from __future__ import annotations

import torch
from torch import nn

from ..models.vision.resnet import BasicBlock


class SSLResNet18(nn.Module):
    """CIFAR ResNet-18: 3x3 stem without max-pool, width scaled by ``width``."""

    def __init__(self, width: int = 32):
        super().__init__()
        self.width = int(width)
        self.stem = nn.Sequential(
            nn.Conv2d(3, self.width, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(self.width),
            nn.ReLU(inplace=True),
        )
        self.stage1 = self._stage(self.width, self.width, stride=1)
        self.stage2 = self._stage(self.width, self.width * 2, stride=2)
        self.stage3 = self._stage(self.width * 2, self.width * 4, stride=2)
        self.stage4 = self._stage(self.width * 4, self.width * 8, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = self.width * 8
        self._init_weights()

    @staticmethod
    def _stage(in_channels: int, out_channels: int, stride: int) -> nn.Sequential:
        return nn.Sequential(
            BasicBlock(in_channels, out_channels, stride=stride),
            BasicBlock(out_channels, out_channels, stride=1),
        )

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return torch.flatten(self.pool(x), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim, bias=False),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class SimCLRModel(nn.Module):
    def __init__(self, encoder: SSLResNet18, head: ProjectionHead):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, x: torch.Tensor):
        h = self.encoder.forward_features(x)
        return h, self.head(h)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder.forward_features(x)


def build_simclr_model(
    *,
    width: int = 32,
    projection_hidden: int = 512,
    projection_dim: int = 128,
) -> SimCLRModel:
    encoder = SSLResNet18(width=width)
    head = ProjectionHead(encoder.out_dim, projection_hidden, projection_dim)
    return SimCLRModel(encoder, head)


class SupervisedResNet18(nn.Module):
    def __init__(self, width: int = 32, num_classes: int = 10):
        super().__init__()
        self.encoder = SSLResNet18(width=width)
        self.fc = nn.Linear(self.encoder.out_dim, int(num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.encoder.forward_features(x))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder.forward_features(x)
