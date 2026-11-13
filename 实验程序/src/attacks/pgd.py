# -*- coding: utf-8 -*-
"""PGD (8.10) with random start, R restarts and exact projection."""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def project_ball_and_box(values: Tensor, origin: Tensor, eps: float) -> Tensor:
    """Componentwise projection onto {||v-origin||inf <= eps} ∩ [0,1]^d."""
    lower = torch.maximum(origin - eps, torch.zeros_like(origin))
    upper = torch.minimum(origin + eps, torch.ones_like(origin))
    return torch.min(torch.max(values, lower), upper)


def pgd_attack(model, images: Tensor, labels: Tensor, eps_255: float, *,
               steps: int = 10, restarts: int = 1, alpha_255: float | None = None,
               seed: int = 0) -> tuple[Tensor, dict]:
    eps = float(eps_255) / 255.0
    steps = int(steps)
    restarts = int(restarts)
    if steps <= 0 or restarts <= 0:
        raise ValueError("steps and restarts must be positive")
    alpha = float(alpha_255) / 255.0 if alpha_255 is not None else 2.5 * eps / steps
    was_training = bool(model.training)
    model.eval()
    try:
        if eps == 0.0:
            adv = images.detach().clone()
        else:
            origin = images.detach()
            best_adv = origin.clone()
            best_loss = torch.full((origin.shape[0],), -float("inf"), dtype=origin.dtype)
            for restart in range(restarts):
                generator = torch.Generator().manual_seed(int(seed) + restart)
                shift = (torch.rand(origin.shape, generator=generator, dtype=origin.dtype) * 2.0 - 1.0) * eps
                x = project_ball_and_box(origin + shift, origin, eps)
                for _ in range(steps):
                    x = x.detach().requires_grad_(True)
                    per_example = F.cross_entropy(model(x), labels, reduction="none")
                    gradient, = torch.autograd.grad(per_example.sum(), x)
                    with torch.no_grad():
                        x = project_ball_and_box(x + alpha * gradient.sign(), origin, eps)
                with torch.no_grad():
                    per_example = F.cross_entropy(model(x), labels, reduction="none")
                    better = per_example > best_loss
                    best_adv[better] = x.detach()[better]
                    best_loss[better] = per_example[better]
            adv = best_adv.detach()
    finally:
        model.train(was_training)
    delta = adv - images
    linf = delta.abs().flatten(1).max(dim=1).values
    return adv, {
        "attack": "pgd",
        "eps_255": float(eps_255),
        "eps": eps,
        "alpha_255": alpha * 255.0,
        "alpha": alpha,
        "steps": steps,
        "restarts": restarts,
        "random_start": True,
        "max_linf": float(linf.max()),
        "within_eps": bool(float(linf.max()) <= eps + 1e-6),
        "in_unit_interval": bool(float(adv.min()) >= 0.0 and float(adv.max()) <= 1.0),
        "linf": linf,
    }
