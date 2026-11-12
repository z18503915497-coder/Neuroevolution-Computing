# -*- coding: utf-8 -*-
"""Per-timestep error decomposition (7.18)-(7.19)."""
from __future__ import annotations

import math

import torch
from torch import Tensor


def timestep_errors(
    network,
    exact_predictor,
    schedule,
    x0: Tensor,
    grid: list[int],
    parameterization,
    *,
    seed: int = 2027,
) -> list[dict]:
    rows = []
    batch = int(x0.shape[0])
    for t in grid:
        t = int(t)
        generator = torch.Generator().manual_seed(int(seed) + 1000 * t)
        noise = torch.randn(x0.shape, generator=generator, dtype=x0.dtype)
        alpha_bar = schedule.alpha_bar[t].to(x0.dtype)
        x_t = alpha_bar.sqrt() * x0 + (1.0 - alpha_bar).sqrt() * noise
        t_tensor = torch.full((batch,), t, dtype=torch.long)
        with torch.no_grad():
            eps_network = network(x_t, t_tensor)
        eps_exact = exact_predictor(x_t, t_tensor).detach()
        e_eps = float(((noise - eps_network) ** 2).mean().item())
        e_eps_star = float(((noise - eps_exact) ** 2).mean().item())
        e_net = float(((eps_exact - eps_network) ** 2).mean().item())
        # Finite-sample cross term; it vanishes in expectation because
        # eps* = E[eps | x_t] and eps_network is a function of x_t.
        cross = 2.0 * float(
            ((noise - eps_exact) * (eps_exact - eps_network)).mean().item()
        )
        x0_hat = parameterization.to_x0(eps_network, x_t, t_tensor, schedule)
        e_x0 = float(((x0 - x0_hat) ** 2).mean().item())
        snr = float(schedule.snr[t].item())
        rows.append(
            {
                "t": t,
                "t_over_T": t / float(schedule.T),
                "snr": snr,
                "log_snr": math.log(snr),
                "E_eps": e_eps,
                "E_eps_star": e_eps_star,
                "E_net": e_net,
                "cross_term": cross,
                "identity_with_cross": abs(e_eps - (e_eps_star + e_net + cross)),
                "E_x0": e_x0,
                "E_x0_identity": e_eps / snr,
                "identity_difference": abs(e_x0 - e_eps / snr),
            }
        )
    return rows
