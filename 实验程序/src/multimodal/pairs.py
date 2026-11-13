# -*- coding: utf-8 -*-
"""Conflicting-pair protocols for Lab 9 E3 (equations 9.13 and section 5.8)."""
from __future__ import annotations

import itertools

import numpy as np
import torch

from ..diagnostics.metrics import accuracy, auroc, macro_f1

FORBIDDEN_METRICS = {
    "b": {"accuracy", "macro_f1", "ece", "risk"},
    "protocol_b": {"accuracy", "macro_f1", "ece", "risk"},
}


def assert_metric_defined(protocol: str, metric: str) -> None:
    protocol_key = str(protocol).lower()
    metric_key = str(metric).lower().replace("-", "_")
    if metric_key in FORBIDDEN_METRICS.get(protocol_key, set()):
        raise ValueError(
            f"metric {metric!r} is undefined on protocol ({protocol_key}); "
            "use rv, ra, r0, conf, delta or gate instead"
        )


def build_pairs(clips: list[dict], *, seed: int, min_pairs: int = 200) -> dict:
    """Sample cross-actor same-label (a) and different-label (b) pairs."""
    if len(clips) < 2:
        raise ValueError("need at least two clips")
    same = []
    different = []
    for left, right in itertools.combinations(range(len(clips)), 2):
        if int(clips[left]["actor"]) == int(clips[right]["actor"]):
            continue
        if int(clips[left]["label"]) == int(clips[right]["label"]):
            same.append((left, right))
        else:
            different.append((left, right))
    if len(same) < int(min_pairs) or len(different) < int(min_pairs):
        raise ValueError(
            f"not enough cross-actor pairs: same={len(same)}, different={len(different)}, "
            f"required={min_pairs}"
        )
    rng = np.random.default_rng(int(seed))
    same_indices = rng.choice(len(same), size=int(min_pairs), replace=False)
    different_indices = rng.choice(len(different), size=int(min_pairs), replace=False)
    selected_same = [same[int(index)] for index in same_indices]
    selected_different = [different[int(index)] for index in different_indices]

    def pack(pairs):
        return [
            {
                "i": int(left),
                "j": int(right),
                "clip_i": clips[left]["clip_id"],
                "clip_j": clips[right]["clip_id"],
                "actor_i": int(clips[left]["actor"]),
                "actor_j": int(clips[right]["actor"]),
                "label_i": int(clips[left]["label"]),
                "label_j": int(clips[right]["label"]),
            }
            for left, right in pairs
        ]

    return {
        "seed": int(seed),
        "protocol_a": pack(selected_same),
        "protocol_b": pack(selected_different),
        "available_a": len(same),
        "available_b": len(different),
        "count_a": len(selected_same),
        "count_b": len(selected_different),
    }


def derangement(size: int, seed: int) -> np.ndarray:
    """A permutation with no fixed points, used for audio shuffling."""
    if int(size) < 2:
        raise ValueError("a derangement needs at least two items")
    rng = np.random.default_rng(int(seed))
    shift = int(rng.integers(1, int(size)))
    return (np.arange(int(size)) + shift) % int(size)


def verify_derangement(permutation: np.ndarray) -> None:
    permutation = np.asarray(permutation, dtype=np.int64)
    if permutation.shape != (permutation.size,):
        raise ValueError("permutation must be 1-D")
    if not np.array_equal(np.sort(permutation), np.arange(permutation.size)):
        raise ValueError("not a permutation")
    if np.any(permutation == np.arange(permutation.size)):
        raise ValueError("permutation has fixed points")


def evaluate_protocol_a(prediction, labels, *, num_classes: int = 8) -> dict:
    return {
        "accuracy": accuracy(prediction, labels),
        "macro_f1": macro_f1(prediction, labels, num_classes=num_classes),
        "count": int(len(labels)),
    }


def evaluate_protocol_b(
    prediction,
    label_i,
    label_j,
    *,
    confidence,
    delta,
    gate=None,
    num_classes: int = 8,
) -> dict:
    """rv/ra/r0 and confidence on pairs with no correct answer."""
    prediction = np.asarray(prediction, dtype=np.int64)
    label_i = np.asarray(label_i, dtype=np.int64)
    label_j = np.asarray(label_j, dtype=np.int64)
    if prediction.shape != label_i.shape or prediction.shape != label_j.shape:
        raise ValueError("prediction and labels must have the same shape")
    follows_v = float((prediction == label_i).mean())
    follows_a = float((prediction == label_j).mean())
    follows_none = float(1.0 - follows_v - follows_a)
    result = {
        "rv": follows_v,
        "ra": follows_a,
        "r0": follows_none,
        "conf": float(np.mean(confidence)),
        "delta": float(np.mean(delta)),
        "count": int(len(prediction)),
    }
    if gate is not None:
        result["gate_mean"] = float(np.mean(gate))
    else:
        result["gate_mean"] = None
    return result


def evaluate_protocol_c(scores_same, scores_different) -> dict:
    scores = np.concatenate([np.asarray(scores_same, dtype=np.float64),
                             np.asarray(scores_different, dtype=np.float64)])
    labels = np.concatenate([np.zeros(len(scores_same), dtype=np.int64),
                             np.ones(len(scores_different), dtype=np.int64)])
    return {
        "auroc": auroc(scores, labels),
        "count_same": int(len(scores_same)),
        "count_different": int(len(scores_different)),
    }


def original_confidence(probs: torch.Tensor) -> torch.Tensor:
    return torch.softmax(probs, dim=-1).max(dim=-1).values
