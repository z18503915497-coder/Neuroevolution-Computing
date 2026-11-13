# -*- coding: utf-8 -*-
"""OOD detection metrics (8.13); class labels are never accepted."""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


def _as_numpy(values: Tensor | np.ndarray) -> np.ndarray:
    if isinstance(values, Tensor):
        return values.detach().cpu().numpy().astype(np.float64)
    return np.asarray(values, dtype=np.float64)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.shape[0], dtype=np.float64)
    start = 0
    while start < sorted_values.shape[0]:
        end = start
        while end + 1 < sorted_values.shape[0] and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        ranks[order[start:end + 1]] = (start + end) / 2.0 + 1.0
        start = end + 1
    return ranks


def auroc(id_scores: Tensor | np.ndarray, ood_scores: Tensor | np.ndarray) -> float:
    """Pr(U(X_ood) > U(X_id)) with ties counted as 1/2."""
    id_values = _as_numpy(id_scores)
    ood_values = _as_numpy(ood_scores)
    if id_values.size == 0 or ood_values.size == 0:
        raise ValueError("both score sets must be non-empty")
    ranks = _average_ranks(np.concatenate([id_values, ood_values]))
    ood_rank_sum = ranks[id_values.size:].sum()
    n_ood = ood_values.size
    return float((ood_rank_sum - n_ood * (n_ood + 1) / 2.0) / (id_values.size * n_ood))


def aupr(id_scores: Tensor | np.ndarray, ood_scores: Tensor | np.ndarray) -> float:
    """Average precision with OOD as the positive class."""
    id_values = _as_numpy(id_scores)
    ood_values = _as_numpy(ood_scores)
    scores = np.concatenate([id_values, ood_values])
    labels = np.concatenate([np.zeros(id_values.size), np.ones(ood_values.size)])
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    positives = labels.sum()
    if positives == 0:
        raise ValueError("no OOD objects")
    cumulative_tp = np.cumsum(labels)
    cumulative_fp = np.cumsum(1.0 - labels)
    precision = cumulative_tp / (cumulative_tp + cumulative_fp)
    recall = cumulative_tp / positives
    previous_recall = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - previous_recall) * precision))


def fpr_at_95(id_scores: Tensor | np.ndarray, ood_scores: Tensor | np.ndarray) -> float:
    """FPR on ID objects at the threshold that detects 95% of OOD objects."""
    id_values = _as_numpy(id_scores)
    ood_values = _as_numpy(ood_scores)
    threshold = float(np.quantile(ood_values, 0.95))
    return float(np.mean(id_values > threshold))


def score_histogram(id_scores: Tensor | np.ndarray, ood_scores: Tensor | np.ndarray,
                    bins: int = 30) -> dict:
    id_values = _as_numpy(id_scores)
    ood_values = _as_numpy(ood_scores)
    low = float(min(id_values.min(), ood_values.min()))
    high = float(max(id_values.max(), ood_values.max()))
    if high <= low:
        high = low + 1e-12
    edges = np.linspace(low, high, bins + 1)
    id_counts, _ = np.histogram(id_values, bins=edges)
    ood_counts, _ = np.histogram(ood_values, bins=edges)
    return {
        "bins": int(bins),
        "edges": [float(x) for x in edges],
        "id_counts": [int(x) for x in id_counts],
        "ood_counts": [int(x) for x in ood_counts],
    }


def detection_metrics(scores: Tensor | np.ndarray, ood_flags: Tensor | np.ndarray) -> dict:
    """AUROC/AUPR/FPR@95 from scores and binary OOD flags only.

    The signature deliberately has no class-label argument: OOD objects have
    no true class.
    """
    flags = np.asarray(ood_flags.detach().cpu() if isinstance(ood_flags, Tensor) else ood_flags).astype(bool)
    values = _as_numpy(scores)
    if flags.size != values.size:
        raise ValueError("scores and OOD flags must have the same length")
    result = {
        "count": int(values.size),
        "ood_count": int(flags.sum()),
        "id_count": int((~flags).sum()),
        "auroc": auroc(values[~flags], values[flags]),
        "aupr": aupr(values[~flags], values[flags]),
        "fpr_at_95": fpr_at_95(values[~flags], values[flags]),
    }
    return result
