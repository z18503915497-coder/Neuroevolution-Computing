# -*- coding: utf-8 -*-
"""Selective prediction: risk-coverage curves and AURC (8.11)-(8.12)."""
from __future__ import annotations

import math

import torch
from torch import Tensor


def _sorted_order(uncertainty: Tensor) -> Tensor:
    return torch.argsort(uncertainty, stable=True)


def risk_coverage(uncertainty: Tensor, correct: Tensor) -> dict:
    """Full risk-coverage curve over all thresholds, plus AURC.

    Objects are ordered by increasing uncertainty.  ``Risk(k)`` is the error
    share among the k most certain objects; AURC is the mean of ``Risk(k)``
    over k = 1..N.  The curve starts at coverage 1/N; coverage 0 has no risk
    and is represented separately as ``None``.
    """
    order = _sorted_order(uncertainty)
    errors = (~correct.bool())[order].to(torch.float64)
    n = int(errors.numel())
    cumulative = torch.cumsum(errors, dim=0)
    k = torch.arange(1, n + 1, dtype=torch.float64)
    risks = cumulative / k
    return {
        "coverages": (k / n).tolist(),
        "risks": risks.tolist(),
        "aurc": float(risks.mean()),
        "zero_coverage_risk": None,
        "error_rate": float(errors.mean()),
    }


def aurc(uncertainty: Tensor, correct: Tensor) -> float:
    order = _sorted_order(uncertainty)
    errors = (~correct.bool())[order].to(torch.float64)
    cumulative = torch.cumsum(errors, dim=0)
    k = torch.arange(1, int(errors.numel()) + 1, dtype=torch.float64)
    return float((cumulative / k).mean())


def risk_at_coverage(uncertainty: Tensor, correct: Tensor, coverage: float) -> float | None:
    if not 0.0 <= float(coverage) <= 1.0:
        raise ValueError("coverage must be in [0, 1]")
    n = int(correct.numel())
    accepted = int(math.floor(float(coverage) * n))
    if accepted == 0:
        return None
    order = _sorted_order(uncertainty)[:accepted]
    return float((~correct.bool())[order].to(torch.float64).mean())


def predictor(logits: Tensor, uncertainty: Tensor, threshold: float) -> tuple[Tensor, Tensor]:
    """Return predicted classes and the acceptance mask U(x) <= threshold."""
    predictions = logits.argmax(dim=1)
    accepted = uncertainty <= float(threshold)
    return predictions, accepted


def selective_risk(predictions: Tensor, labels: Tensor, accepted: Tensor) -> float | None:
    """Error share among accepted objects; None at zero coverage."""
    count = int(accepted.sum())
    if count == 0:
        return None
    errors = (predictions[accepted] != labels[accepted]).to(torch.float64)
    return float(errors.mean())


def oracle_aurc(correct: Tensor) -> float:
    """AURC of the order that puts every error last (the lowest possible)."""
    errors = ~correct.bool()
    oracle_uncertainty = errors.to(torch.float64)
    return aurc(oracle_uncertainty, correct)
