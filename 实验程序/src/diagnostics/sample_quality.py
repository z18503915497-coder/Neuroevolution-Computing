# -*- coding: utf-8 -*-
"""Sample-quality metrics for the Lab 7 Gaussian mixture (7.20)."""
from __future__ import annotations

import statistics

import torch

from .density_metrics import coverage, dmode, mmd2_rbf, mode_proportions


def gmm_sample_quality(target, samples: torch.Tensor, reference: torch.Tensor, bandwidth: float) -> dict:
    labels_model = target.mode_id(samples)
    labels_true = target.mode_id(reference)
    p_model = mode_proportions(labels_model, target.num_modes)
    p_true = mode_proportions(labels_true, target.num_modes)
    cov = coverage(p_model, p_true, target.num_modes)
    return {
        "cov": cov["cov"],
        "covered_modes": cov["covered_modes"],
        "dmode": dmode(p_model, p_true),
        "mmd2": mmd2_rbf(reference, samples, bandwidth),
        "p_model": [float(value) for value in p_model.tolist()],
        "p_true": [float(value) for value in p_true.tolist()],
        "external_fraction": float(
            (labels_model == target.num_modes).to(torch.float64).mean().item()
        ),
        "num_samples": int(samples.shape[0]),
        "bandwidth": float(bandwidth),
    }


def gmm_noise_level(target, test_points: torch.Tensor, bandwidth: float, repeats: int = 5) -> dict:
    mmd_values = []
    dmode_values = []
    for index in range(int(repeats)):
        generator = torch.Generator().manual_seed(7101 + index)
        fresh = target.sample(int(test_points.shape[0]), generator)
        mmd_values.append(mmd2_rbf(test_points, fresh, bandwidth))
        p_fresh = mode_proportions(target.mode_id(fresh), target.num_modes)
        p_test = mode_proportions(target.mode_id(test_points), target.num_modes)
        dmode_values.append(dmode(p_fresh, p_test))
    return {
        "repeats": int(repeats),
        "fresh_seeds": [7101 + index for index in range(int(repeats))],
        "mmd2_mean": float(statistics.mean(mmd_values)),
        "mmd2_std": float(statistics.stdev(mmd_values)),
        "mmd2_abs_mean": float(statistics.mean(abs(value) for value in mmd_values)),
        "mmd2_values": mmd_values,
        "dmode_mean": float(statistics.mean(dmode_values)),
        "dmode_std": float(statistics.stdev(dmode_values)),
        "dmode_values": dmode_values,
    }
