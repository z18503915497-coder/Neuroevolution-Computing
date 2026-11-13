# -*- coding: utf-8 -*-
"""Explicit modality masks and modality dropout (Lab 9 equations 9.10-9.11)."""
from __future__ import annotations

import numpy as np
import torch


def validate_mask(mask_v, mask_a) -> tuple[torch.Tensor, torch.Tensor]:
    mask_v = torch.as_tensor(mask_v, dtype=torch.bool)
    mask_a = torch.as_tensor(mask_a, dtype=torch.bool)
    if mask_v.shape != mask_a.shape:
        raise ValueError("mask_v and mask_a must have the same shape")
    if torch.any(~(mask_v | mask_a)):
        raise ValueError("mask (0, 0) is forbidden: at least one modality must be present")
    return mask_v, mask_a


def temporal_mean(features: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean over time, excluding padding; features are [B, T, d]."""
    if features.ndim != 3:
        raise ValueError("features must be [B, T, d]")
    if mask is None:
        return features.mean(dim=1)
    mask = torch.as_tensor(mask, dtype=torch.bool, device=features.device)
    if mask.shape != features.shape[:2]:
        raise ValueError("mask must be [B, T]")
    weights = mask.to(features.dtype).unsqueeze(-1)
    total = (features * weights).sum(dim=1)
    count = weights.sum(dim=1).clamp_min(1.0)
    return total / count


def apply_modality_mask(
    visual: torch.Tensor,
    audio: torch.Tensor,
    mask_v: torch.Tensor,
    mask_a: torch.Tensor,
    *,
    null_v: torch.Tensor | None = None,
    null_a: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace missing clip representations with a null token.

    ``visual`` and ``audio`` are already time-averaged [B, d].  The mask is
    applied here, inside the model, so a caller cannot silently substitute a
    tensor without changing the mask.
    """
    mask_v, mask_a = validate_mask(mask_v, mask_a)
    if visual.shape[0] != mask_v.shape[0] or audio.shape[0] != mask_a.shape[0]:
        raise ValueError("mask batch size does not match representations")
    if null_v is None:
        null_v = torch.zeros_like(visual)
    if null_a is None:
        null_a = torch.zeros_like(audio)
    out_v = torch.where(mask_v[:, None], visual, null_v)
    out_a = torch.where(mask_a[:, None], audio, null_a)
    return out_v, out_a


def sample_modality_dropout(rng: np.random.Generator, p_drop: float) -> tuple[int, int]:
    """One sample from (9.11); returns (m_v, m_a)."""
    if not 0.0 <= float(p_drop) < 1.0:
        raise ValueError("p_drop must be in [0, 1)")
    draw = float(rng.random())
    if draw < float(p_drop) / 2.0:
        return 0, 1
    if draw < float(p_drop):
        return 1, 0
    return 1, 1


def sample_dropout_batch(
    rng: np.random.Generator,
    p_drop: float,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    pairs = [sample_modality_dropout(rng, p_drop) for _ in range(int(batch_size))]
    mask_v = torch.tensor([pair[0] for pair in pairs], dtype=torch.bool)
    mask_a = torch.tensor([pair[1] for pair in pairs], dtype=torch.bool)
    return mask_v, mask_a
