# -*- coding: utf-8 -*-
"""Reliability, calibration and uncertainty tools for Lab 8."""

from .calibration import TemperatureScaler
from .evaluator import evaluate_classification
from .metrics import accuracy, brier, confidence, ece, nll, softmax
from .ood import aupr, auroc, fpr_at_95, fpr_at_95_details, detection_metrics
from .selective import aurc, oracle_aurc, predictor, risk_coverage, risk_at_coverage, selective_risk
from .uncertainty import entropy_uncertainty, margin_uncertainty, msp_uncertainty

__all__ = [
    "TemperatureScaler",
    "evaluate_classification",
    "predictor",
    "selective_risk",
    "accuracy",
    "brier",
    "confidence",
    "ece",
    "nll",
    "softmax",
    "aupr",
    "auroc",
    "fpr_at_95",
    "fpr_at_95_details",
    "detection_metrics",
    "aurc",
    "oracle_aurc",
    "risk_coverage",
    "risk_at_coverage",
    "entropy_uncertainty",
    "margin_uncertainty",
    "msp_uncertainty",
]
