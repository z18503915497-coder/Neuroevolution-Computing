# -*- coding: utf-8 -*-
"""Representation collapse diagnostics (Lab 4 section 5.5)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def effective_rank(features: torch.Tensor, eps_c: float = 1e-6) -> dict:
    if features.ndim != 2:
        raise ValueError("features must be a 2D tensor")
    count = features.shape[0]
    centered = features - features.mean(dim=0, keepdim=True)
    covariance = centered.t() @ centered / max(1, count - 1)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp(min=0.0)
    trace = float(eigenvalues.sum().item())
    mean_squared_norm = float(features.pow(2).sum(dim=1).mean().item())
    collapse_scale = bool(trace <= eps_c * count * mean_squared_norm)
    if collapse_scale or trace <= 0.0:
        return {
            "effective_rank": None,
            "reff_over_d": None,
            "trace_cov": trace,
            "mean_squared_norm": mean_squared_norm,
            "collapse_scale": True,
            "eigenvalues": [float(x) for x in eigenvalues.tolist()],
        }
    proportions = eigenvalues / trace
    positive = proportions[proportions > 0]
    effective = float(torch.exp(-(positive * torch.log(positive)).sum()).item())
    return {
        "effective_rank": effective,
        "reff_over_d": effective / float(features.shape[1]),
        "trace_cov": trace,
        "mean_squared_norm": mean_squared_norm,
        "collapse_scale": False,
        "eigenvalues": [float(x) for x in eigenvalues.tolist()],
    }


def summarize_representation(h: torch.Tensor, z: torch.Tensor | None = None) -> dict:
    h_stats = effective_rank(h)
    h_stats["mean_norm"] = float(h.norm(dim=1).mean().item())
    result = {"h": h_stats}
    if z is not None:
        zhat = F.normalize(z, dim=1)
        z_stats = effective_rank(z)
        z_stats["mean_zhat_norm"] = float(zhat.mean(dim=0).norm().item())
        result["z_hat"] = z_stats
    return result


def pair_similarity(
    z1: torch.Tensor,
    z2: torch.Tensor,
    *,
    random_seed: int = 0,
) -> dict:
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    positive = float((z1 * z2).sum(dim=1).mean().item())
    generator = torch.Generator().manual_seed(int(random_seed))
    permutation = torch.randperm(z1.shape[0], generator=generator)
    random_similarity = float((z1 * z2[permutation]).sum(dim=1).mean().item())
    return {"positive_similarity": positive, "random_similarity": random_similarity}
