# -*- coding: utf-8 -*-
"""Fusion registry for Lab 9: unimodal, early, late and gated (9.5-9.7)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from ..diagnostics.metrics import macro_f1
from .modality_mask import apply_modality_mask, temporal_mean, validate_mask


@dataclass
class FusionOutput:
    logits: torch.Tensor
    probs: torch.Tensor
    gate: torch.Tensor | None = None
    fused: torch.Tensor | None = None


class MLPHead(nn.Module):
    """One hidden layer, as required by the Lab 9 PDF."""

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Linear(int(hidden_dim), int(num_classes)),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def count_trainable_parameters(model: nn.Module | None) -> int:
    if model is None:
        return 0
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _clip_means(visual, audio, visual_mask, audio_mask):
    zv = temporal_mean(visual, visual_mask)
    za = temporal_mean(audio, audio_mask)
    return zv, za


class UnimodalModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, modality: str):
        super().__init__()
        if modality not in {"visual", "audio"}:
            raise ValueError("modality must be 'visual' or 'audio'")
        self.modality = modality
        self.head = MLPHead(input_dim, hidden_dim, num_classes)

    def forward(self, visual, audio, mask_v, mask_a, visual_mask=None, audio_mask=None):
        mask_v, mask_a = validate_mask(mask_v, mask_a)
        zv, za = _clip_means(visual, audio, visual_mask, audio_mask)
        if self.modality == "visual":
            if torch.any(~mask_v):
                raise ValueError("visual model cannot be evaluated without video")
            logits = self.head(zv)
        else:
            if torch.any(~mask_a):
                raise ValueError("audio model cannot be evaluated without audio")
            logits = self.head(za)
        return FusionOutput(logits=logits, probs=torch.softmax(logits, dim=-1))


class EarlyFusion(nn.Module):
    def __init__(self, visual_dim: int, audio_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.head = MLPHead(visual_dim + audio_dim, hidden_dim, num_classes)

    def forward(self, visual, audio, mask_v, mask_a, visual_mask=None, audio_mask=None):
        mask_v, mask_a = validate_mask(mask_v, mask_a)
        zv, za = _clip_means(visual, audio, visual_mask, audio_mask)
        zv, za = apply_modality_mask(zv, za, mask_v, mask_a)
        fused = torch.cat([zv, za], dim=-1)
        logits = self.head(fused)
        return FusionOutput(logits=logits, probs=torch.softmax(logits, dim=-1), fused=fused)


class GatedFusion(nn.Module):
    """Gated multimodal unit with scalar or vector gate (9.7)."""

    def __init__(
        self,
        visual_dim: int,
        audio_dim: int,
        fusion_dim: int,
        hidden_dim: int,
        num_classes: int,
        gate_type: str = "vector",
    ):
        super().__init__()
        if gate_type not in {"vector", "scalar"}:
            raise ValueError("gate_type must be 'vector' or 'scalar'")
        self.gate_type = gate_type
        self.fusion_dim = int(fusion_dim)
        self.visual_proj = nn.Linear(visual_dim, fusion_dim, bias=True)
        self.audio_proj = nn.Linear(audio_dim, fusion_dim, bias=True)
        gate_out = fusion_dim if gate_type == "vector" else 1
        self.gate_layer = nn.Linear(visual_dim + audio_dim, gate_out, bias=True)
        self.head = MLPHead(fusion_dim, hidden_dim, num_classes)

    def forward(self, visual, audio, mask_v, mask_a, visual_mask=None, audio_mask=None):
        mask_v, mask_a = validate_mask(mask_v, mask_a)
        zv, za = _clip_means(visual, audio, visual_mask, audio_mask)
        zv, za = apply_modality_mask(zv, za, mask_v, mask_a)
        uv = torch.tanh(self.visual_proj(zv))
        ua = torch.tanh(self.audio_proj(za))
        gate = torch.sigmoid(self.gate_layer(torch.cat([zv, za], dim=-1)))
        if self.gate_type == "scalar":
            fused = gate * uv + (1.0 - gate) * ua
            gate_for_stats = gate.squeeze(-1)
        else:
            fused = gate * uv + (1.0 - gate) * ua
            gate_for_stats = gate.mean(dim=-1)
        logits = self.head(fused)
        return FusionOutput(
            logits=logits,
            probs=torch.softmax(logits, dim=-1),
            gate=gate_for_stats,
            fused=fused,
        )


class LateFusion:
    """Parameter-free late fusion; ``fit`` is a no-op and masks select a branch."""

    def __init__(self, lam: float = 0.5):
        if not 0.0 <= float(lam) <= 1.0:
            raise ValueError("lambda must be in [0, 1]")
        self.lam = float(lam)

    def combine(self, p_v: torch.Tensor, p_a: torch.Tensor, mask_v, mask_a) -> torch.Tensor:
        mask_v, mask_a = validate_mask(mask_v, mask_a)
        lam = torch.full((p_v.shape[0], 1), self.lam, dtype=p_v.dtype, device=p_v.device)
        lam = torch.where(mask_v[:, None], lam, torch.zeros_like(lam))
        lam = torch.where(mask_a[:, None], lam, torch.ones_like(lam))
        return lam * p_v + (1.0 - lam) * p_a

    def __call__(self, p_v: torch.Tensor, p_a: torch.Tensor, mask_v, mask_a) -> torch.Tensor:
        return self.combine(p_v, p_a, mask_v, mask_a)


def head_parameter_count(input_dim: int, hidden_dim: int, num_classes: int) -> int:
    return int(input_dim) * int(hidden_dim) + int(hidden_dim) + int(hidden_dim) * int(num_classes) + int(num_classes)


def nearest_head_width(target_parameters: int, input_dim: int, num_classes: int) -> dict:
    step = int(input_dim) + int(num_classes) + 1
    width = max(1, int(round((int(target_parameters) - int(num_classes)) / max(step, 1))))
    actual = head_parameter_count(input_dim, width, num_classes)
    ratio = actual / max(1, int(target_parameters))
    return {
        "width": int(width),
        "parameters": int(actual),
        "target_parameters": int(target_parameters),
        "relative_gap": abs(ratio - 1.0),
        "within_one_percent": abs(ratio - 1.0) <= 0.01,
    }


def build_fusion_model(
    kind: str,
    *,
    visual_dim: int,
    audio_dim: int,
    hidden_dim: int,
    num_classes: int,
    fusion_dim: int = 64,
    gate_type: str = "vector",
) -> nn.Module:
    kind = str(kind).lower()
    if kind == "early":
        return EarlyFusion(visual_dim, audio_dim, hidden_dim, num_classes)
    if kind == "gated":
        return GatedFusion(
            visual_dim,
            audio_dim,
            fusion_dim=fusion_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            gate_type=gate_type,
        )
    if kind == "video":
        return UnimodalModel(visual_dim, hidden_dim, num_classes, "visual")
    if kind == "audio":
        return UnimodalModel(audio_dim, hidden_dim, num_classes, "audio")
    raise ValueError(f"unknown fusion kind: {kind}")


def select_late_lambda(
    p_v: torch.Tensor,
    p_a: torch.Tensor,
    labels: torch.Tensor,
    *,
    grid: tuple[float, ...] = tuple(index / 10 for index in range(11)),
) -> dict:
    """Choose lambda on validation; lambda=1/2 is always retained in results."""
    labels = torch.as_tensor(labels, dtype=torch.long)
    records = []
    for lam in grid:
        probs = float(lam) * p_v + (1.0 - float(lam)) * p_a
        prediction = probs.argmax(dim=-1)
        score = macro_f1(prediction.numpy(), labels.numpy())
        records.append({"lambda": float(lam), "val_macro_f1": float(score)})
    best = max(records, key=lambda item: (item["val_macro_f1"], -abs(item["lambda"] - 0.5)))
    half = next(item for item in records if abs(item["lambda"] - 0.5) < 1e-12)
    return {"best": best, "half": half, "grid": records}
