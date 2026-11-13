# -*- coding: utf-8 -*-
"""Calibration and probability metrics from saved logits.

All functions take raw logits of shape [N, C] and integer labels of shape
[N]; temperature scaling is applied by dividing the logits before the call,
so every metric can be recomputed without a new forward pass.
"""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def softmax(logits: Tensor) -> Tensor:
    return torch.softmax(logits, dim=1)


def accuracy(logits: Tensor, labels: Tensor) -> float:
    return float((logits.argmax(dim=1) == labels).float().mean())


def confidence(logits: Tensor) -> Tensor:
    return softmax(logits).max(dim=1).values


def nll(logits: Tensor, labels: Tensor) -> float:
    return float(F.cross_entropy(logits, labels, reduction="mean"))


def brier(logits: Tensor, labels: Tensor) -> float:
    probs = softmax(logits)
    one_hot = F.one_hot(labels, num_classes=probs.shape[1]).to(probs.dtype)
    return float(((probs - one_hot) ** 2).sum(dim=1).mean())


def _bin_indices(conf: Tensor, M: int, scheme: str) -> Tensor:
    if scheme == "equal_width":
        return torch.clamp((conf * M).long(), 0, M - 1)
    if scheme == "equal_mass":
        n = conf.numel()
        order = torch.argsort(conf, stable=True)
        base, remainder = divmod(n, M)
        index = torch.empty(n, dtype=torch.long)
        start = 0
        for m in range(M):
            size = base + (1 if m < remainder else 0)
            index[order[start:start + size]] = m
            start += size
        return index
    raise ValueError(f"unknown binning scheme: {scheme}")


def ece(logits: Tensor, labels: Tensor, M: int = 15, scheme: str = "equal_width") -> dict:
    """Expected calibration error (8.4).

    Empty bins contribute nothing; their number is reported explicitly.
    ``scheme`` is ``equal_width`` (equal-width confidence bins) or
    ``equal_mass`` (bins with an equal number of objects).
    """
    if M <= 0:
        raise ValueError("M must be positive")
    probs = softmax(logits)
    conf = probs.max(dim=1).values
    correct = (probs.argmax(dim=1) == labels).float()
    index = _bin_indices(conf, M, scheme)
    total = float(conf.numel())
    value = 0.0
    empty = 0
    bins = []
    for m in range(M):
        mask = index == m
        count = int(mask.sum())
        if count == 0:
            empty += 1
            bins.append({"count": 0, "accuracy": None, "confidence": None})
            continue
        bin_accuracy = float(correct[mask].mean())
        bin_confidence = float(conf[mask].mean())
        value += count / total * abs(bin_accuracy - bin_confidence)
        bins.append({
            "count": count,
            "accuracy": bin_accuracy,
            "confidence": bin_confidence,
        })
    return {
        "value": float(value),
        "M": int(M),
        "scheme": scheme,
        "num_bins": int(M),
        "num_empty_bins": int(empty),
        "bins": bins,
    }


def reliability_diagram(logits: Tensor, labels: Tensor, M: int = 15, scheme: str = "equal_width") -> dict:
    """Data for a reliability diagram (accuracy and confidence per bin)."""
    return ece(logits, labels, M=M, scheme=scheme)


def confidence_histogram(logits: Tensor, bins: int = 15) -> dict:
    conf = confidence(logits)
    counts = torch.histc(conf, bins=bins, min=0.0, max=1.0)
    edges = torch.linspace(0.0, 1.0, bins + 1)
    return {
        "bins": int(bins),
        "edges": [float(x) for x in edges],
        "counts": [int(x) for x in counts],
    }


def classification_metrics(logits: Tensor, labels: Tensor, M: int = 15, scheme: str = "equal_width") -> dict:
    """Accuracy, ECE, NLL and Brier score for one saved-logit table."""
    calibration = ece(logits, labels, M=M, scheme=scheme)
    return {
        "accuracy": accuracy(logits, labels),
        "ece": calibration,
        "nll": nll(logits, labels),
        "brier": brier(logits, labels),
        "mean_confidence": float(confidence(logits).mean()),
        "count": int(labels.numel()),
    }
