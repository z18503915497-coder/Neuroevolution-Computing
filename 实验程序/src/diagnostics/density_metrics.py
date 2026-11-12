# -*- coding: utf-8 -*-
"""Density and sample-quality metrics from Lab 6 (6.12)-(6.14)."""
from __future__ import annotations

import math

import torch
from torch import Tensor

from ..generative.distributions import MODES_OUTSIDE


def _chunks(n: int, size: int = 1024):
    for start in range(0, n, size):
        yield start, min(n, start + size)


def rbf_kernel_sum(x: Tensor, y: Tensor, bandwidth: float) -> float:
    """Sum of exp(-||x-y||^2/(2h^2)) over all cross pairs, chunked in float64."""
    x = x.double()
    y = y.double()
    total = 0.0
    factor = 1.0 / (2.0 * float(bandwidth) ** 2)
    for start, end in _chunks(int(x.shape[0])):
        distances = torch.cdist(x[start:end], y).pow(2)
        total += float(torch.exp(-distances * factor).sum().item())
    return total


def mmd2_rbf(x: Tensor, y: Tensor, bandwidth: float, unbiased: bool = True) -> float:
    """MMD^2 with a Gaussian kernel; within-set terms use the U-statistic."""
    n = int(x.shape[0])
    m = int(y.shape[0])
    kxx = rbf_kernel_sum(x, x, bandwidth)
    kyy = rbf_kernel_sum(y, y, bandwidth)
    kxy = rbf_kernel_sum(x, y, bandwidth)
    if unbiased:
        kxx = (kxx - n) / (n * (n - 1))
        kyy = (kyy - m) / (m * (m - 1))
    else:
        kxx = kxx / (n * n)
        kyy = kyy / (m * m)
    kxy = kxy / (n * m)
    return float(kxx + kyy - 2.0 * kxy)


def median_bandwidth(points: Tensor, max_points: int = 2000, seed: int = 1729) -> dict:
    """Median pairwise distance on a fixed random subset of the train points."""
    points = points.double()
    if points.shape[0] > max_points:
        generator = torch.Generator().manual_seed(int(seed))
        indices = torch.randperm(points.shape[0], generator=generator)[:max_points]
        points = points[indices]
    distances = torch.cdist(points, points)
    upper = torch.triu_indices(points.shape[0], points.shape[0], offset=1)
    median = float(distances[upper[0], upper[1]].median().item())
    return {
        "h": median,
        "num_points": int(points.shape[0]),
        "selection_seed": int(seed),
        "note": "median pairwise distance on train points, one h per target",
    }


def mode_proportions(labels: Tensor, num_modes: int) -> Tensor:
    """Shares of modes 0..M-1 plus the external label as the last category."""
    labels = labels.to(torch.long)
    mapped = torch.where(labels < 0, torch.full_like(labels, int(num_modes)), labels)
    counts = torch.bincount(mapped, minlength=int(num_modes) + 1).to(torch.float64)
    return counts / counts.sum()


def coverage(p_model: Tensor, p_true: Tensor, num_modes: int) -> dict:
    """Cov = #{m : p_hat_m >= p_m / 2} / M; the external category is not a mode."""
    model_modes = p_model[:num_modes]
    true_modes = p_true[:num_modes]
    covered = model_modes >= 0.5 * true_modes
    return {
        "cov": float(covered.to(torch.float64).mean().item()),
        "covered_modes": [int(index) for index in torch.nonzero(covered).flatten().tolist()],
        "p_model": [float(value) for value in model_modes.tolist()],
        "p_true": [float(value) for value in true_modes.tolist()],
        "external_model": float(p_model[num_modes].item()),
        "external_true": float(p_true[num_modes].item()),
    }


def dmode(p_model: Tensor, p_true: Tensor) -> float:
    """D_mode = 1/2 sum |p_m - p_hat_m| including the external label."""
    return float(0.5 * (p_model - p_true).abs().sum().item())


def sample_quality(target, samples: Tensor, reference: Tensor, bandwidth: float) -> dict:
    """Cov, Dmode and MMD^2 of generated samples against the test reference."""
    num_modes = target.num_modes
    labels_model = target.mode_id(samples)
    labels_true = target.mode_id(reference)
    p_model = mode_proportions(labels_model, num_modes)
    p_true = mode_proportions(labels_true, num_modes)
    cov = coverage(p_model, p_true, num_modes)
    return {
        "cov": cov["cov"],
        "covered_modes": cov["covered_modes"],
        "dmode": dmode(p_model, p_true),
        "mmd2": mmd2_rbf(reference, samples, bandwidth),
        "p_model": [float(value) for value in p_model.tolist()],
        "p_true": [float(value) for value in p_true.tolist()],
        "external_fraction": float((labels_model == MODES_OUTSIDE).to(torch.float64).mean().item()),
        "bandwidth": float(bandwidth),
        "num_samples": int(samples.shape[0]),
    }


def metric_noise_level(target, test_points: Tensor, bandwidth: float, repeats: int = 5) -> dict:
    """Mean MMD2 and Dmode over five fresh target draws compared with test."""
    mmd_values = []
    dmode_values = []
    for index in range(int(repeats)):
        generator = torch.Generator().manual_seed(7001 + index)
        fresh = target.sample(int(test_points.shape[0]), generator)
        mmd_values.append(mmd2_rbf(test_points, fresh, bandwidth))
        p_fresh = mode_proportions(target.mode_id(fresh), target.num_modes)
        p_test = mode_proportions(target.mode_id(test_points), target.num_modes)
        dmode_values.append(dmode(p_fresh, p_test))
    return {
        "repeats": int(repeats),
        "fresh_seeds": [7001 + index for index in range(int(repeats))],
        "mmd2_mean": float(sum(mmd_values) / len(mmd_values)),
        "mmd2_abs_mean": float(sum(abs(value) for value in mmd_values) / len(mmd_values)),
        "mmd2_values": mmd_values,
        "dmode_mean": float(sum(dmode_values) / len(dmode_values)),
        "dmode_values": dmode_values,
        "note": (
            "fresh target points compared with test; the signed MMD2 mean can be "
            "slightly negative because its expectation is zero, so the noise scale "
            "uses the mean absolute value"
        ),
    }


def flow_nll(flow, x: Tensor) -> dict:
    """Mean negative log-likelihood and its standard error on a dataset."""
    with torch.no_grad():
        log_prob = flow.log_prob(x)
    log_prob = log_prob.to(torch.float64)
    n = int(log_prob.numel())
    mean = float(log_prob.mean().item())
    std = float(log_prob.std(unbiased=True).item()) if n > 1 else None
    sem = std / math.sqrt(n) if std is not None else None
    return {
        "nll": -mean,
        "mean_log_prob": mean,
        "std_log_prob": std,
        "sem": sem,
        "n": n,
    }
