# -*- coding: utf-8 -*-
"""Guarded evaluators: classification metrics are undefined for OOD data."""
from __future__ import annotations

import torch

from .metrics import classification_metrics


def evaluate_classification(logits, labels, *, ood_flags=None, M: int = 15,
                            scheme: str = "equal_width") -> dict:
    """Accuracy/ECE/NLL/Brier for ID data only.

    Raises when any object is marked OOD: those objects have no true class, so
    none of these metrics is defined on them.
    """
    if ood_flags is not None:
        flags = torch.as_tensor(ood_flags, dtype=torch.bool)
        if bool(flags.any()):
            raise ValueError("accuracy/ECE/NLL/Brier are undefined for OOD objects")
    logits = torch.as_tensor(logits, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.long)
    return classification_metrics(logits, labels, M=M, scheme=scheme)
