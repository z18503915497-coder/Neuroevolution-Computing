# -*- coding: utf-8 -*-
"""Score-field comparison on a 41x41 grid (Task 4.2)."""
from __future__ import annotations

import math

import torch
from torch import Tensor


def score_field(
    network,
    exact_predictor,
    schedule,
    target,
    standardizer,
    t_values: list[int],
    *,
    grid_size: int = 41,
    extent: float = 3.0,
) -> dict:
    axis = torch.linspace(-float(extent), float(extent), int(grid_size), dtype=torch.float64)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    points = torch.stack([xx, yy], dim=-1).reshape(-1, 2)
    result = {"grid_size": int(grid_size), "extent": float(extent), "levels": []}
    for t in t_values:
        t = int(t)
        alpha_bar = schedule.alpha_bar[t].to(torch.float64)
        t_tensor = torch.full((points.shape[0],), t, dtype=torch.long)
        with torch.no_grad():
            eps_network = network(points.float(), t_tensor).to(torch.float64)
        s_network = -eps_network / torch.sqrt(1.0 - alpha_bar)
        s_exact = exact_predictor.target.exact_score_standardized(
            points, alpha_bar.reshape(1), standardizer
        )
        dot = (s_network * s_exact).sum(dim=-1)
        norm_network = s_network.norm(dim=-1)
        norm_exact = s_exact.norm(dim=-1)
        cosine = dot / (norm_network * norm_exact + 1e-12)
        ratio = norm_network / (norm_exact + 1e-12)
        weights = target.pt_density_standardized(points, alpha_bar.reshape(1), standardizer)
        weights = weights / weights.sum()
        result["levels"].append(
            {
                "t": t,
                "t_over_T": t / float(schedule.T),
                "cosine_mean": float((weights * cosine).sum().item()),
                "length_ratio_mean": float((weights * ratio).sum().item()),
                "cosine_unweighted_mean": float(cosine.mean().item()),
                "length_ratio_unweighted_mean": float(ratio.mean().item()),
                "cosine_map": cosine.reshape(int(grid_size), int(grid_size)).tolist(),
                "length_ratio_map": ratio.reshape(int(grid_size), int(grid_size)).tolist(),
                "density_map": weights.reshape(int(grid_size), int(grid_size)).tolist(),
            }
        )
    return result
