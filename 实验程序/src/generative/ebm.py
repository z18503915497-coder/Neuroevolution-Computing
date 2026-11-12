# -*- coding: utf-8 -*-
"""Energy-based model with the quadratic confinement of Lab 6 (6.2)."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class ResidualNet(nn.Module):
    """Bounded residual r(x) in (-1, 1): hidden ReLU layers and a tanh output."""

    def __init__(self, input_dim: int = 2, width: int = 128, hidden_layers: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        last = int(input_dim)
        for _ in range(int(hidden_layers)):
            layers.append(nn.Linear(last, int(width)))
            layers.append(nn.ReLU())
            last = int(width)
        layers.append(nn.Linear(last, 1))
        layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x).squeeze(-1)


class EnergyModel(nn.Module):
    """E_theta(x) = ||x||^2 / (2 s^2) + r_theta(x); the quadratic term stays outside the net."""

    supports_exact_log_prob = False

    def __init__(
        self,
        input_dim: int = 2,
        width: int = int(128),
        hidden_layers: int = 3,
        scale: float = 3.0,
        rmin: float = -1.0,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.scale = float(scale)
        self.rmin = float(rmin)
        self.residual_net = ResidualNet(self.input_dim, width, hidden_layers)

    def quadratic(self, x: Tensor) -> Tensor:
        return (x * x).sum(dim=-1) / (2.0 * self.scale**2)

    def residual(self, x: Tensor) -> Tensor:
        return self.residual_net(x)

    def forward(self, x: Tensor) -> Tensor:
        return self.quadratic(x) + self.residual(x)

    def log_prob(self, x: Tensor, estimator=None) -> Tensor:
        if estimator is None:
            raise RuntimeError(
                "exact log_prob is unavailable for an energy model; "
                "use a GridDensityEstimator and the normalized_on_omega flag"
            )
        return estimator.log_prob_hat_omega(self, x)

    def num_parameters(self) -> int:
        return int(sum(parameter.numel() for parameter in self.parameters()))


def energy_magnitude_penalty(energy_pos: Tensor, energy_neg: Tensor, coefficient: float) -> Tensor:
    """Optional Du-Mordatch style penalty; only used when the coefficient is in config."""
    return float(coefficient) * (energy_pos.pow(2).mean() + energy_neg.pow(2).mean())


def energy_loss(energy_fn, x_pos: Tensor, x_neg: Tensor) -> Tensor:
    """(6.4): the negative input is detached; the number E(x-) keeps its parameter gradient."""
    e_pos = energy_fn(x_pos)
    e_neg = energy_fn(x_neg.detach())
    return e_pos.mean() - e_neg.mean()


def tail_bound(scale: float = 3.0, rmin: float = -1.0, radius: float = 14.0) -> float:
    """Right-hand side of (6.3) for d = 2."""
    return math.exp(-rmin) * 2.0 * math.pi * scale**2 * math.exp(-radius**2 / (2.0 * scale**2))
