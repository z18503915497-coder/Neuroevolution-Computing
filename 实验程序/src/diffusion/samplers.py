# -*- coding: utf-8 -*-
"""DDPM (7.16) and DDIM (7.17) samplers."""
from __future__ import annotations

import math
import time

import torch
from torch import Tensor

from .schedules import DiffusionSchedule


def ddim_taus(T: int, K: int) -> list[int]:
    """Strictly increasing tau grid, tau_K = T, all in [1, T]."""
    if K < 1:
        raise ValueError("K must be positive")
    raw = [
        min(max(1, int(round(index * T / K))), int(T))
        for index in range(1, K + 1)
    ]
    taus = sorted(set(raw))
    if taus[-1] != int(T):
        taus.append(int(T))
    if len(taus) != len(set(taus)):
        raise ValueError("tau grid must be strictly increasing")
    return taus


def _batch_t(value: int, batch: int, device) -> Tensor:
    return torch.full((batch,), int(value), dtype=torch.long, device=device)


def ddpm_sample(
    eps_fn,
    schedule: DiffusionSchedule,
    x_T: Tensor,
    z: Tensor | None = None,
    keep: list[int] | None = None,
    *,
    sigma_mode: str = "beta_tilde",
    generator: torch.Generator | None = None,
) -> tuple[Tensor, dict]:
    started = time.perf_counter()
    x = x_T.detach().clone()
    batch = int(x.shape[0])
    T = int(schedule.T)
    if z is None:
        z = torch.randn((T, *x.shape), generator=generator, dtype=x.dtype, device=x.device)
    else:
        if z.shape[0] < T:
            raise ValueError("z must provide one noise tensor per diffusion step")
    keep_set = set(int(value) for value in (keep or []))
    saved: dict[int, Tensor] = {}
    nfe = 0
    with torch.no_grad():
        for t in range(T, 0, -1):
            if t in keep_set:
                saved[t] = x.detach().clone()
            eps = eps_fn(x, _batch_t(t, batch, x.device))
            nfe += 1
            beta = float(schedule.beta[t].item())
            alpha = float(schedule.alpha[t].item())
            alpha_bar = float(schedule.alpha_bar[t].item())
            mean = (x - beta / math.sqrt(1.0 - alpha_bar) * eps) / math.sqrt(alpha)
            if t > 1:
                if sigma_mode == "beta_tilde":
                    variance = float(schedule.posterior_var[t].item())
                elif sigma_mode == "beta":
                    variance = beta
                else:
                    raise ValueError(f"unknown sigma_mode: {sigma_mode}")
                x = mean + math.sqrt(max(variance, 0.0)) * z[t - 1]
            else:
                x = mean
    return x.detach(), {
        "NFE": nfe,
        "time_sec": time.perf_counter() - started,
        "device": str(x.device),
        "num_samples": batch,
        "taus": None,
        "saved": saved,
        "sigma_mode": sigma_mode,
    }


def ddim_sample(
    eps_fn,
    schedule: DiffusionSchedule,
    x_T: Tensor,
    K: int,
    eta: float = 0.0,
    keep: list[int] | None = None,
    z: Tensor | None = None,
    *,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, dict]:
    if not 0.0 <= float(eta) <= 1.0:
        raise ValueError("eta must be in [0, 1]")
    started = time.perf_counter()
    x = x_T.detach().clone()
    batch = int(x.shape[0])
    taus = ddim_taus(int(schedule.T), int(K))
    if z is None:
        z = torch.randn((len(taus), *x.shape), generator=generator, dtype=x.dtype, device=x.device)
    elif z.shape[0] < len(taus):
        raise ValueError("z must provide one noise tensor per DDIM step")
    keep_set = set(int(value) for value in (keep or []))
    saved: dict[int, Tensor] = {}
    nfe = 0
    with torch.no_grad():
        for index in range(len(taus) - 1, -1, -1):
            t = taus[index]
            previous = taus[index - 1] if index > 0 else 0
            if t in keep_set:
                saved[t] = x.detach().clone()
            eps = eps_fn(x, _batch_t(t, batch, x.device))
            nfe += 1
            alpha_bar = float(schedule.alpha_bar[t].item())
            x0_hat = (x - math.sqrt(1.0 - alpha_bar) * eps) / math.sqrt(alpha_bar)
            if previous == 0:
                x = x0_hat
            else:
                alpha_bar_prev = float(schedule.alpha_bar[previous].item())
                sigma = float(eta) * math.sqrt(
                    (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)
                ) * math.sqrt(max(1.0 - alpha_bar / alpha_bar_prev, 0.0))
                x = (
                    math.sqrt(alpha_bar_prev) * x0_hat
                    + math.sqrt(max(1.0 - alpha_bar_prev - sigma**2, 0.0)) * eps
                    + sigma * z[index]
                )
    return x.detach(), {
        "NFE": nfe,
        "time_sec": time.perf_counter() - started,
        "device": str(x.device),
        "num_samples": batch,
        "taus": taus,
        "saved": saved,
        "eta": float(eta),
    }
