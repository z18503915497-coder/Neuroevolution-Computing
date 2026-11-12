# -*- coding: utf-8 -*-
"""Linear and cosine noise schedules (7.1)-(7.4), float64."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

COSINE_DELTA = 0.008
BETA_CLIP = 0.999


@dataclass
class DiffusionSchedule:
    kind: str
    T: int
    beta_min: float
    beta_max: float
    beta: Tensor
    alpha: Tensor
    alpha_bar: Tensor
    snr: Tensor
    log_snr: Tensor
    posterior_var: Tensor

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "T": int(self.T),
            "beta_min": float(self.beta_min),
            "beta_max": float(self.beta_max),
            "alpha_bar_T": float(self.alpha_bar[-1].item()),
            "alpha_bar_max": 1e-3,
        }


def make_schedule(
    kind: str,
    T: int,
    beta_min: float = 1e-4,
    beta_max: float = 0.02,
    *,
    alpha_bar_max: float = 1e-3,
) -> DiffusionSchedule:
    T = int(T)
    if T < 2:
        raise ValueError("T must be at least 2")
    beta = torch.zeros(T + 1, dtype=torch.float64)
    if kind == "linear":
        for t in range(1, T + 1):
            beta[t] = beta_min + (t - 1) / (T - 1) * (beta_max - beta_min)
        alpha = 1.0 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        alpha_bar[0] = 1.0
    elif kind == "cosine":
        alpha_bar_cos = torch.zeros(T + 1, dtype=torch.float64)
        alpha_bar_cos[0] = 1.0

        def f(value: float) -> float:
            return math.cos(((value / T) + COSINE_DELTA) / (1.0 + COSINE_DELTA) * math.pi / 2.0) ** 2

        f0 = f(0.0)
        for t in range(1, T + 1):
            alpha_bar_cos[t] = f(float(t)) / f0
        for t in range(1, T + 1):
            ratio = float(alpha_bar_cos[t] / alpha_bar_cos[t - 1])
            beta[t] = min(1.0 - ratio, BETA_CLIP)
        alpha = 1.0 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        alpha_bar[0] = 1.0
    else:
        raise ValueError(f"unknown schedule kind: {kind}")

    if not bool(torch.all(beta[1:] > 0)) or not bool(torch.all(beta[1:] < 1)):
        raise ValueError("beta must lie strictly inside (0, 1)")
    if not bool(torch.all(alpha_bar[1:] < alpha_bar[:-1])):
        raise ValueError("alpha_bar must be strictly decreasing")
    if abs(float(alpha_bar[0].item()) - 1.0) > 0:
        raise ValueError("alpha_bar[0] must equal 1")
    if float(alpha_bar[-1].item()) > float(alpha_bar_max):
        raise ValueError(
            f"alpha_bar[T]={float(alpha_bar[-1]):.3e} exceeds alpha_bar_max={alpha_bar_max:.1e}"
        )

    posterior_var = torch.zeros(T + 1, dtype=torch.float64)
    for t in range(2, T + 1):
        posterior_var[t] = (1.0 - alpha_bar[t - 1]) / (1.0 - alpha_bar[t]) * beta[t]
    posterior_var[1] = 0.0

    snr = torch.full((T + 1,), float("inf"), dtype=torch.float64)
    for t in range(1, T + 1):
        snr[t] = alpha_bar[t] / (1.0 - alpha_bar[t])
    log_snr = torch.log(snr)

    return DiffusionSchedule(
        kind=kind,
        T=T,
        beta_min=float(beta_min),
        beta_max=float(beta_max),
        beta=beta,
        alpha=alpha,
        alpha_bar=alpha_bar,
        snr=snr,
        log_snr=log_snr,
        posterior_var=posterior_var,
    )
