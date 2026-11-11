# -*- coding: utf-8 -*-
"""Length-extrapolation and log-log slope helpers for Lab 3."""
from __future__ import annotations

import math


def relative_retention(accuracy: float, reference: float, eps: float = 1e-8) -> float:
    return float(accuracy) / (float(reference) + eps)


def delta_position(method_accuracy: float, absolute_accuracy: float) -> float:
    return float(method_accuracy) - float(absolute_accuracy)


def first_drop_length(
    accuracies: dict[int, float],
    train_max: int,
    *,
    baseline: float = 1.0 / 64.0,
    tolerance: float = 0.05,
) -> int | None:
    threshold = baseline + tolerance
    for length in sorted(int(x) for x in accuracies):
        if length > int(train_max) and float(accuracies[length]) <= threshold:
            return int(length)
    return None


def fit_log_slope(lengths: list[int], values: list[float]) -> dict:
    if len(lengths) != len(values) or len(lengths) < 2:
        raise ValueError("need at least two paired points")
    xs = [math.log(float(x)) for x in lengths]
    ys = [math.log(float(y)) for y in values]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    variance = sum((x - mean_x) ** 2 for x in xs)
    if variance == 0:
        raise ValueError("lengths must not all be equal")
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / variance
    intercept = mean_y - slope * mean_x
    ss_total = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_total if ss_total > 0 else 1.0
    return {"slope": slope, "intercept": intercept, "r2": r2, "points": len(lengths)}


def two_point_slope(length1: int, value1: float, length2: int, value2: float) -> float:
    return (math.log(float(value2)) - math.log(float(value1))) / (math.log(float(length2)) - math.log(float(length1)))
