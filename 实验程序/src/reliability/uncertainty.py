# -*- coding: utf-8 -*-
"""Uncertainty measures (8.7): larger means less confident."""
from __future__ import annotations

import torch
from torch import Tensor

from .metrics import softmax


def msp_uncertainty(logits: Tensor) -> Tensor:
    return 1.0 - softmax(logits).max(dim=1).values


def entropy_uncertainty(logits: Tensor) -> Tensor:
    probs = softmax(logits)
    return -(probs * torch.log(torch.clamp(probs, min=1e-12))).sum(dim=1)


def margin_uncertainty(logits: Tensor) -> Tensor:
    top2 = torch.topk(softmax(logits), k=2, dim=1).values
    return 1.0 - top2[:, 0] + top2[:, 1]


MEASURES = {
    "umsp": msp_uncertainty,
    "entropy": entropy_uncertainty,
    "margin": margin_uncertainty,
}


def uncertainty(logits: Tensor, name: str) -> Tensor:
    if name not in MEASURES:
        raise ValueError(f"unknown uncertainty measure: {name}")
    return MEASURES[name](logits)
