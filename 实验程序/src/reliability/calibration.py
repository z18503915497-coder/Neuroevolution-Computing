# -*- coding: utf-8 -*-
"""Temperature scaling (8.6), fitted on validation logits only."""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F


class TemperatureScaler:
    """One-parameter temperature calibrator.

    The optimised parameter is ``log T`` so that ``T > 0`` holds by
    construction.  ``fit`` accepts only objects labelled as ``val``; a
    foreign split or an id outside ``val_ids`` is rejected.
    """

    def __init__(self, min_log_t: float = -4.0, max_log_t: float = 4.0, grid: int = 801):
        self.min_log_t = float(min_log_t)
        self.max_log_t = float(max_log_t)
        self.grid = int(grid)
        self.log_temperature = 0.0

    @property
    def temperature(self) -> float:
        return float(math.exp(self.log_temperature))

    def _nll(self, logits: Tensor, labels: Tensor, log_t: float) -> float:
        return float(F.cross_entropy(logits / math.exp(log_t), labels, reduction="mean"))

    def fit(self, logits: Tensor, labels: Tensor, object_ids: Sequence[str], *,
            val_ids: Sequence[str] | None = None) -> "TemperatureScaler":
        ids = list(object_ids)
        if len(ids) != int(labels.numel()):
            raise ValueError("object_ids must have one entry per object")
        if any(not str(value).startswith("val:") for value in ids):
            raise ValueError("temperature scaling must be fitted on val objects only")
        if val_ids is not None:
            allowed = set(val_ids)
            if not set(ids) <= allowed:
                raise ValueError("calibrator received objects outside val_ids")
        # T = 1 (log T = 0) is inside the search interval by construction.
        candidates = torch.linspace(self.min_log_t, self.max_log_t, self.grid).tolist()
        if not (self.min_log_t <= 0.0 <= self.max_log_t):
            raise ValueError("search interval must contain log T = 0")
        values = [self._nll(logits, labels, value) for value in candidates]
        best_index = min(range(len(values)), key=values.__getitem__)
        best_log_t = candidates[best_index]
        # Golden-section refinement around the best grid point.
        left = candidates[max(0, best_index - 1)]
        right = candidates[min(len(candidates) - 1, best_index + 1)]
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        for _ in range(60):
            mid_left = right - ratio * (right - left)
            mid_right = left + ratio * (right - left)
            if self._nll(logits, labels, mid_left) < self._nll(logits, labels, mid_right):
                right = mid_right
            else:
                left = mid_left
        self.log_temperature = float((left + right) / 2.0)
        return self

    def transform(self, logits: Tensor) -> Tensor:
        return logits / self.temperature

    def state(self) -> dict:
        return {"temperature": self.temperature, "log_temperature": self.log_temperature}
