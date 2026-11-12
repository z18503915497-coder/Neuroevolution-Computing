# -*- coding: utf-8 -*-
"""Epsilon parameterization (7.7) and the exact mixture predictor (7.15)."""
from __future__ import annotations

import torch
from torch import Tensor

from .schedules import DiffusionSchedule


class EpsilonParameterization:
    def training_target(self, x0: Tensor, noise: Tensor, t: Tensor) -> Tensor:
        return noise

    def to_x0(self, model_output: Tensor, x_t: Tensor, t: Tensor, schedule: DiffusionSchedule) -> Tensor:
        alpha_bar = schedule.alpha_bar.to(x_t.device, x_t.dtype)[t.reshape(-1)]
        shape = [alpha_bar.shape[0]] + [1] * (x_t.dim() - 1)
        coefficient = alpha_bar.reshape(shape)
        return (x_t - (1.0 - coefficient).sqrt() * model_output) / coefficient.sqrt()

    def to_epsilon(self, model_output: Tensor, x_t: Tensor, t: Tensor, schedule: DiffusionSchedule) -> Tensor:
        return model_output

    def score(self, epsilon: Tensor, t: Tensor, schedule: DiffusionSchedule) -> Tensor:
        alpha_bar = schedule.alpha_bar.to(epsilon.device, epsilon.dtype)[t.reshape(-1)]
        shape = [alpha_bar.shape[0]] + [1] * (epsilon.dim() - 1)
        return -epsilon / (1.0 - alpha_bar.reshape(shape)).sqrt()


class ExactEpsilonPredictor:
    """eps*(x,t) from the exact score of the noised standardized mixture."""

    def __init__(self, target, schedule: DiffusionSchedule, standardizer):
        self.target = target
        self.schedule = schedule
        self.standardizer = standardizer

    def __call__(self, x_t: Tensor, t: Tensor) -> Tensor:
        t = torch.as_tensor(t, dtype=torch.long, device=x_t.device).reshape(-1)
        alpha_bar = self.schedule.alpha_bar.to(x_t.device, x_t.dtype)[t]
        score = self.target.exact_score_standardized(
            x_t.double(), alpha_bar.double(), self.standardizer
        ).to(x_t.dtype)
        shape = [alpha_bar.shape[0]] + [1] * (x_t.dim() - 1)
        coefficient = alpha_bar.reshape(shape)
        return -(1.0 - coefficient).sqrt() * score
