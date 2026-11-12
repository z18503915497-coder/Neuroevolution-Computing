# -*- coding: utf-8 -*-
"""DDPM trajectory mode-selection diagnostic (Task 4.3)."""
from __future__ import annotations

import torch
from torch import Tensor


def mode_trajectory(
    saved_states: dict[int, Tensor],
    schedule,
    target,
    standardizer,
    final_samples_standardized: Tensor,
) -> dict:
    """Fraction of trajectories whose nearest noised center matches the final mode."""
    centers_std = (target.centers - standardizer.mean) / standardizer.std
    final_original = standardizer.unstandardize(final_samples_standardized.double())
    final_modes = target.mode_id(final_original)
    rows = []
    for t in sorted(saved_states):
        state = saved_states[t].double()
        alpha_bar = float(schedule.alpha_bar[int(t)].item())
        centers_t = alpha_bar**0.5 * centers_std
        distances = ((state.unsqueeze(-2) - centers_t.unsqueeze(0)) ** 2).sum(-1)
        nearest = distances.argmin(dim=-1)
        fraction = (nearest == final_modes).to(torch.float64).mean().item()
        rows.append(
            {
                "t": int(t),
                "t_over_T": int(t) / float(schedule.T),
                "fraction_matching_final": float(fraction),
                "num_trajectories": int(state.shape[0]),
            }
        )
    return {
        "rows": rows,
        "final_mode_counts": torch.bincount(
            final_modes, minlength=target.num_modes + 1
        ).tolist(),
    }
