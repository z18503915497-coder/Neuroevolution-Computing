# -*- coding: utf-8 -*-
"""Invertibility error (6.14) and log-determinant checks."""
from __future__ import annotations

import copy

import torch
from torch import Tensor


def invertibility_error(flow, x: Tensor) -> dict:
    """eps_inv = ||x - f^{-1}(f(x))||_2 / (||x||_2 + 1e-8)."""
    with torch.no_grad():
        z, _ = flow.forward_transform(x)
        reconstructed = flow.inverse_transform(z)
        numerator = (x - reconstructed).norm(dim=-1)
        denominator = x.norm(dim=-1) + 1e-8
        values = numerator / denominator
    values = values.to(torch.float64)
    return {
        "median": float(values.median().item()),
        "max": float(values.max().item()),
        "mean": float(values.mean().item()),
        "values": [float(value) for value in values.tolist()],
        "num_points": int(values.numel()),
        "threshold": 1e-5,
        "passed": bool(float(values.median().item()) <= 1e-5),
    }


def logdet_check(flow, x: Tensor) -> dict:
    """Analytic sum of s_theta versus the autograd Jacobian log-determinant."""
    analytic = flow.coupling_logdet_sum(x)
    autograd = flow.logdet_autograd(x)
    difference = (analytic - autograd).abs()
    return {
        "analytic": [float(value) for value in analytic.to(torch.float64).tolist()],
        "autograd": [float(value) for value in autograd.to(torch.float64).tolist()],
        "max_abs_difference": float(difference.max().item()),
        "mean_abs_difference": float(difference.mean().item()),
        "threshold": 1e-5,
        "passed": bool(float(difference.max().item()) <= 1e-5),
    }


def to_float64(flow):
    model = copy.deepcopy(flow).double()
    model.eval()
    return model


def norm_ring_points(norm_value: float, count: int, seed: int = 4242) -> Tensor:
    """Points with an exact Euclidean norm, used for the E2 stress test."""
    generator = torch.Generator().manual_seed(int(seed))
    direction = torch.randn((int(count), 2), generator=generator, dtype=torch.float64)
    direction = direction / direction.norm(dim=-1, keepdim=True)
    return direction * float(norm_value)
