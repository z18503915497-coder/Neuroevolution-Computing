# -*- coding: utf-8 -*-
"""NT-Xent contrastive loss (Lab 4 equation 4.5)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def nt_xent(
    z1: torch.Tensor,
    z2: torch.Tensor,
    tau: float = 0.5,
) -> tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]:
    if z1.shape != z2.shape:
        raise ValueError("both view projections must have the same shape")
    if float(tau) <= 0.0:
        raise ValueError("tau must be positive")
    batch = z1.shape[0]
    projections = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
    cosine = projections @ projections.t()
    logits = cosine / float(tau)
    mask = torch.eye(2 * batch, dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(mask, float("-inf"))
    targets = (torch.arange(2 * batch, device=logits.device) + batch) % (2 * batch)
    loss = F.cross_entropy(logits, targets)
    with torch.no_grad():
        positive = cosine.diagonal(offset=batch).mean()
        positive = 0.5 * (positive + cosine.diagonal(offset=-batch).mean())
        negative_mask = ~mask
        row_index = torch.arange(2 * batch, device=logits.device)
        negative_mask[row_index, (row_index + batch) % (2 * batch)] = False
        negative = cosine[negative_mask].mean()
    return loss, 2 * batch - 2, positive, negative
