# -*- coding: utf-8 -*-
"""Gate summaries for Lab 9 section 8.2 item 5."""
from __future__ import annotations

import numpy as np
import torch


def summarize_gate(
    gate,
    labels,
    predictions,
    *,
    class_names: list[str] | None = None,
) -> dict:
    if gate is None:
        return {"available": False, "reason": "model has no gate"}
    gate = np.asarray(gate.detach().cpu() if isinstance(gate, torch.Tensor) else gate, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if gate.ndim != 1 or gate.shape[0] != labels.shape[0]:
        raise ValueError("gate must be [N] and match labels")
    correct = predictions == labels
    per_class = {}
    for value in np.unique(labels):
        mask = labels == value
        name = class_names[int(value)] if class_names and int(value) < len(class_names) else str(int(value))
        per_class[name] = {
            "mean": float(gate[mask].mean()),
            "std": float(gate[mask].std(ddof=0)),
            "count": int(mask.sum()),
        }
    return {
        "available": True,
        "mean": float(gate.mean()),
        "std": float(gate.std(ddof=0)),
        "min": float(gate.min()),
        "max": float(gate.max()),
        "mean_correct": float(gate[correct].mean()) if np.any(correct) else None,
        "mean_incorrect": float(gate[~correct].mean()) if np.any(~correct) else None,
        "per_class": per_class,
        "count": int(gate.size),
        "convention": "g -> 1 follows video, g -> 0 follows audio",
    }


def gate_snapshot(gate, clip_ids: list[str], labels, predictions) -> dict:
    summary = summarize_gate(gate, labels, predictions)
    gate_values = gate.detach().cpu().tolist() if isinstance(gate, torch.Tensor) else list(gate)
    summary["per_clip"] = [
        {"clip_id": str(clip_id), "gate": float(value)}
        for clip_id, value in zip(clip_ids, gate_values)
    ]
    return summary
