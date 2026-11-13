# -*- coding: utf-8 -*-
"""FGSM (8.9) on [0,1] images; eps is given in 1/255 units."""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def _snapshot_mode(model) -> bool:
    return bool(model.training)


def fgsm_attack(model, images: Tensor, labels: Tensor, eps_255: float) -> tuple[Tensor, dict]:
    eps = float(eps_255) / 255.0
    was_training = _snapshot_mode(model)
    model.eval()
    try:
        if eps == 0.0:
            adv = images.detach().clone()
        else:
            x = images.detach().clone().requires_grad_(True)
            loss = F.cross_entropy(model(x), labels, reduction="mean")
            gradient, = torch.autograd.grad(loss, x)
            adv = torch.clamp(x + eps * gradient.sign(), 0.0, 1.0).detach()
    finally:
        model.train(was_training)
    delta = adv - images
    linf = delta.abs().flatten(1).max(dim=1).values
    return adv, {
        "attack": "fgsm",
        "eps_255": float(eps_255),
        "eps": eps,
        "random_start": False,
        "steps": 1,
        "restarts": 1,
        "max_linf": float(linf.max()),
        "within_eps": bool(float(linf.max()) <= eps + 1e-6),
        "in_unit_interval": bool(float(adv.min()) >= 0.0 and float(adv.max()) <= 1.0),
        "linf": linf,
    }
