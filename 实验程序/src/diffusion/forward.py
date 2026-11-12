# -*- coding: utf-8 -*-
"""One-step forward process (7.1)-(7.2)."""
from __future__ import annotations

import torch
from torch import Tensor

from .schedules import DiffusionSchedule


def _view_batch(values: Tensor, x0: Tensor) -> Tensor:
    shape = [values.shape[0]] + [1] * (x0.dim() - 1)
    return values.reshape(shape)


def q_sample(
    x0: Tensor,
    t: Tensor,
    schedule: DiffusionSchedule,
    noise: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """xt = sqrt(alpha_bar_t) x0 + sqrt(1-alpha_bar_t) eps; t is per-object."""
    t = torch.as_tensor(t, dtype=torch.long, device=x0.device).reshape(-1)
    if t.shape[0] != x0.shape[0]:
        raise ValueError("t must have one entry per object")
    if noise is None:
        noise = torch.randn(x0.shape, generator=generator, dtype=x0.dtype, device=x0.device)
    alpha_bar = schedule.alpha_bar.to(device=x0.device, dtype=x0.dtype)[t]
    coefficient = _view_batch(alpha_bar, x0)
    x_t = coefficient.sqrt() * x0 + (1.0 - coefficient).sqrt() * noise
    return x_t, noise
