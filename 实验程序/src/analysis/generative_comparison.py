# -*- coding: utf-8 -*-
"""Paired-difference verdict (6.15) for the Lab 6 main comparison."""
from __future__ import annotations

import math


def paired_difference(values_a: list[float], values_b: list[float]) -> dict:
    """Delta_s = Q(A,s) - Q(B,s), mean and sample standard deviation (n-1)."""
    if len(values_a) != len(values_b) or not values_a:
        raise ValueError("paired samples must have equal non-zero length")
    deltas = [float(a) - float(b) for a, b in zip(values_a, values_b)]
    n = len(deltas)
    mean = sum(deltas) / n
    if n > 1:
        variance = sum((value - mean) ** 2 for value in deltas) / (n - 1)
        std = math.sqrt(variance)
    else:
        std = None
    same_sign = all(value > 0 for value in deltas) or all(value < 0 for value in deltas)
    two_std = None if std is None else 2.0 * std
    return {
        "deltas": deltas,
        "mean": mean,
        "sample_std": std,
        "two_std": two_std,
        "same_sign": bool(same_sign),
        "magnitude_at_least_two_std": (
            None if two_std is None else abs(mean) >= two_std
        ),
        "n": n,
    }


def verdict(difference: dict, noise_level: float | None = None) -> dict:
    """Difference is established only with same signs, |mean| >= 2s and above noise."""
    established = bool(difference["same_sign"] and difference["magnitude_at_least_two_std"])
    above_noise = None
    if noise_level is not None:
        above_noise = abs(float(difference["mean"])) >= float(noise_level)
        established = established and above_noise
    return {
        **difference,
        "noise_level": None if noise_level is None else float(noise_level),
        "mean_above_noise": above_noise,
        "established": bool(established),
        "conclusion_ru": (
            "различие установлено" if established else "различие не установлено"
        ),
    }
