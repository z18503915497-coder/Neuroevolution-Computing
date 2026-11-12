# -*- coding: utf-8 -*-
"""Langevin-chain diagnostics for E1 (Lab 6 section 10.1)."""
from __future__ import annotations

import math

import torch
from torch import Tensor


def quadratic_stationary_variance(eta: float, sigma_sq: float | None = None) -> float:
    """(6.7): v = sigma^2 / (2 eta - eta^2); with sigma^2 = 2 eta T this is T / (1 - eta/2)."""
    eta = float(eta)
    if sigma_sq is None:
        sigma_sq = 2.0 * eta
    return float(sigma_sq / (2.0 * eta - eta * eta))


def quadratic_chain_variance(
    eta: float,
    temperature: float = 1.0,
    *,
    chains: int = 8,
    steps: int = 200000,
    burn: int = 10000,
    sigma: float | None = None,
    seed: int = 1234,
    chunk_report=None,
) -> dict:
    """Exact discrete recurrence on E(x)=x^2/2 without boundary, vectorized over chains."""
    eta = float(eta)
    temperature = float(temperature)
    if sigma is None:
        sigma = math.sqrt(2.0 * eta * temperature)
    sigma = float(sigma)
    generator = torch.Generator().manual_seed(int(seed))
    x = torch.randn((int(chains),), generator=generator, dtype=torch.float64)
    squared_sum = torch.zeros(int(chains), dtype=torch.float64)
    count = 0
    report_every = max(1, int(steps) // 20)
    for step in range(int(steps)):
        noise = torch.randn((int(chains),), generator=generator, dtype=torch.float64)
        x = (1.0 - eta) * x + sigma * noise
        if step >= int(burn):
            squared_sum += x * x
            count += 1
        if chunk_report is not None and (step + 1) % report_every == 0:
            chunk_report(step + 1, int(steps))
    variance = squared_sum / max(1, count)
    mean_variance = float(variance.mean().item())
    predicted = quadratic_stationary_variance(eta, sigma_sq=sigma * sigma)
    effective_temperature = sigma * sigma / (2.0 * eta)
    return {
        "eta": eta,
        "sigma": sigma,
        "sigma_sq": sigma * sigma,
        "temperature": temperature,
        "effective_temperature": effective_temperature,
        "chains": int(chains),
        "steps": int(steps),
        "burn": int(burn),
        "measured_variance_mean": mean_variance,
        "measured_variance_chains": [float(value) for value in variance.tolist()],
        "predicted_variance": predicted,
        "relative_error": abs(mean_variance - predicted) / predicted,
        "within_5_percent": abs(mean_variance - predicted) / predicted <= 0.05,
    }
