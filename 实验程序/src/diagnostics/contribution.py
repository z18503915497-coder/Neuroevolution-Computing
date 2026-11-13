# -*- coding: utf-8 -*-
"""Modality contribution by intervention in one model (Lab 9 equation 9.9)."""
from __future__ import annotations

import numpy as np
import torch

from .metrics import macro_f1, majority_class_macro_f1


def probabilities(model, visual, audio, mask_v, mask_a, *, visual_mask=None, audio_mask=None) -> dict:
    model.eval()
    with torch.no_grad():
        output = model(visual, audio, mask_v, mask_a, visual_mask=visual_mask, audio_mask=audio_mask)
    return {
        "probs": output.probs.detach().cpu(),
        "logits": output.logits.detach().cpu(),
        "gate": None if output.gate is None else output.gate.detach().cpu(),
    }


def _macro_f1_from_probs(probs: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:
    prediction = probs.argmax(dim=-1).numpy()
    return macro_f1(prediction, labels.numpy(), num_classes=num_classes)


def contribution_summary(
    probs_full: torch.Tensor,
    probs_no_audio: torch.Tensor,
    probs_no_video: torch.Tensor,
    probs_shuffled_audio: torch.Tensor,
    labels: torch.Tensor,
    *,
    num_classes: int = 8,
) -> dict:
    labels = torch.as_tensor(labels, dtype=torch.long)
    m_full = _macro_f1_from_probs(probs_full, labels, num_classes)
    m_no_audio = _macro_f1_from_probs(probs_no_audio, labels, num_classes)
    m_no_video = _macro_f1_from_probs(probs_no_video, labels, num_classes)
    m_shuffled = _macro_f1_from_probs(probs_shuffled_audio, labels, num_classes)
    majority = majority_class_macro_f1(labels.numpy(), num_classes=num_classes)
    m0 = float(majority["macro_f1"])
    denominator = m_full - m0

    def tilde(value: float) -> float | None:
        return None if abs(denominator) < 1e-12 else float(value / denominator)

    delta_audio = (probs_full - probs_no_audio).abs().sum(dim=-1)
    delta_video = (probs_full - probs_no_video).abs().sum(dim=-1)
    delta_shuffle = (probs_full - probs_shuffled_audio).abs().sum(dim=-1)
    ra = float(m_full - m_no_audio)
    rv = float(m_full - m_no_video)
    return {
        "M_AV": float(m_full),
        "M_no_audio": float(m_no_audio),
        "M_no_video": float(m_no_video),
        "M_shuffled_audio": float(m_shuffled),
        "M0": float(m0),
        "Ra": ra,
        "Rv": rv,
        "Rtilde_a": tilde(ra),
        "Rtilde_v": tilde(rv),
        "delta_a_mean": float(delta_audio.mean()),
        "delta_v_mean": float(delta_video.mean()),
        "delta_shuffle_mean": float(delta_shuffle.mean()),
        "delta_a": delta_audio.tolist(),
        "delta_v": delta_video.tolist(),
        "delta_shuffle": delta_shuffle.tolist(),
        "count": int(labels.numel()),
    }


def class_change_fraction(probs_before: torch.Tensor, probs_after: torch.Tensor) -> float:
    before = probs_before.argmax(dim=-1)
    after = probs_after.argmax(dim=-1)
    return float((before != after).float().mean())


def null_replacement(probs: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(probs)
