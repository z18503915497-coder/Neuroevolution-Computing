# -*- coding: utf-8 -*-
"""Attention diagnostics from Lab 3 section 8.3."""
from __future__ import annotations

import torch


def _mean(value: torch.Tensor) -> float:
    return float(value.mean().item())


def summarize_attention(
    weights: list[torch.Tensor],
    answer_positions: torch.LongTensor | None = None,
    source_positions: torch.LongTensor | None = None,
    *,
    window: int = 16,
    eps: float = 1e-12,
) -> dict:
    """Summarize per-block, per-head attention without mixing heads.

    weights: list of (B, h, L, L) tensors, one per block.
    answer_positions: (B,) rows to read the answer from.
    source_positions: (B,) position of the correct value for target mass.
    """
    blocks = []
    for block_index, attention in enumerate(weights):
        if attention.ndim != 4:
            raise ValueError("attention weights must have shape (B, h, L, L)")
        batch, heads, length, _ = attention.shape
        entropy = -(attention * torch.log(attention + eps)).sum(dim=-1)
        positions = torch.arange(length, device=attention.device)
        distance = (attention * (positions[:, None] - positions[None, :]).abs()).sum(dim=-1)
        window_mask = (positions[:, None] - positions[None, :]).abs() <= int(window)
        window_mass = (attention * window_mask).sum(dim=-1)
        max_weight = attention.max(dim=-1).values
        head_rows = []
        for head in range(heads):
            entropy_head = entropy[:, head, :]
            distance_head = distance[:, head, :]
            window_head = window_mass[:, head, :]
            max_head = max_weight[:, head, :]
            row = {
                "head": head,
                "entropy": _mean(entropy_head),
                "distance": _mean(distance_head),
                "window_mass": _mean(window_head),
                "max_weight": _mean(max_head),
                "entropy_answer": None,
                "target_mass": None,
            }
            if answer_positions is not None:
                valid = answer_positions >= 0
                if bool(valid.any()):
                    rows = answer_positions[valid].to(attention.device)
                    values = entropy_head[valid, rows]
                    row["entropy_answer"] = _mean(values)
            if answer_positions is not None and source_positions is not None:
                valid = (answer_positions >= 0) & (source_positions >= 0)
                if bool(valid.any()):
                    rows = answer_positions[valid].to(attention.device)
                    sources = source_positions[valid].to(attention.device)
                    batch_indices = torch.arange(int(valid.sum().item()), device=attention.device)
                    values = attention[valid][batch_indices, head, rows, sources]
                    row["target_mass"] = _mean(values)
            head_rows.append(row)
        blocks.append({"block": block_index, "heads": head_rows})
    return {"window": int(window), "blocks": blocks}


def attention_sanity(weights: list[torch.Tensor], allowed: torch.BoolTensor | None = None) -> dict:
    """Check row normalisation and forbidden mass. allowed is (L, L) or (B, L, L)."""
    row_sum_error = 0.0
    forbidden_mass = 0.0
    for attention in weights:
        sums = attention.sum(dim=-1)
        row_sum_error = max(row_sum_error, float((sums - 1.0).abs().max().item()))
        if allowed is not None:
            mask = allowed.to(attention.device)
            if mask.ndim == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)
            elif mask.ndim == 3:
                mask = mask.unsqueeze(1)
            forbidden_mass = max(forbidden_mass, float((attention * (~mask)).max().item()))
    return {"max_row_sum_error": row_sum_error, "max_forbidden_mass": forbidden_mass}
