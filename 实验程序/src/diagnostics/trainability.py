"""Trainability metrics (rho_T, GI, AVD) and the measurement entry point."""

from __future__ import annotations

import math
from collections import OrderedDict

import torch
from torch import nn

from .activations import ActivationMonitor
from .gradients import GradientMonitor


EPS = 1e-12
UNDERFLOW_THRESHOLD = 1e-30


def rho_T(loss_T: float, num_classes: int = 10) -> float:
    """Formula (1.14): ratio of held-out training loss to random-guess cross-entropy."""
    return float(loss_T) / math.log(int(num_classes))


def gradient_imbalance(layer_g: dict[str, float]) -> float | None:
    """Formula (1.16): GI = log10((max g_l + eps) / (min g_l + eps))."""
    values = [float(v) for v in layer_g.values() if v is not None and math.isfinite(float(v))]
    if len(values) < 2:
        return None
    return math.log10((max(values) + EPS) / (min(values) + EPS))


def activation_variation(layer_var: dict[str, float]) -> float | None:
    """Formula (1.17): max_l |log10(v_l + eps) - log10(v_1 + eps)| over hidden layers."""
    values = [float(v) for v in layer_var.values()]
    if not values:
        return None
    first = values[0]
    return max(abs(math.log10(v + EPS) - math.log10(first + EPS)) for v in values)


def _all_finite(values: list[float | None]) -> bool:
    for value in values:
        if value is None:
            continue
        if not math.isfinite(float(value)):
            return False
    return True


def numerical_failure(
    *,
    activation_stats: dict[str, dict],
    delta_stats: dict[str, dict],
    param_stats: dict[str, dict],
    losses: list[float | None],
) -> bool:
    if not _all_finite([value for value in losses]):
        return True
    for stats in activation_stats.values():
        if float(stats.get("nonfinite_fraction", 0.0)) > 0.0:
            return True
    for stats in delta_stats.values():
        if bool(stats.get("nonfinite", False)):
            return True
    for stats in param_stats.values():
        if bool(stats.get("nonfinite", False)):
            return True
    return False


def make_probe_vector(width: int, seed: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    vector = torch.randn(int(width), generator=generator, dtype=torch.float64)
    vector = vector / vector.norm()
    return vector.to(device=device, dtype=dtype)


def measure_forward_backward(
    model: nn.Module,
    inputs: torch.Tensor,
    *,
    probe_seed: int,
) -> dict:
    """One label-free probe measurement (1.18): forward_features + u^T h / B backward."""
    model.zero_grad(set_to_none=True)
    device = inputs.device
    activation_monitor = ActivationMonitor(model).attach()
    gradient_monitor = GradientMonitor(model).attach()
    try:
        h_last = model.forward_features(inputs)
        u = make_probe_vector(h_last.shape[1], probe_seed, device=device, dtype=h_last.dtype)
        probe_loss = (h_last @ u).mean()
        probe_loss.backward()
        gradient_monitor.capture_parameter_grads()
        activation_stats = activation_monitor.latest()
        delta_stats = gradient_monitor.latest_delta()
        param_stats = gradient_monitor.latest_params()
        probe_loss_value = float(probe_loss.detach().item())
    finally:
        activation_monitor.detach()
        gradient_monitor.detach()
        model.zero_grad(set_to_none=True)
    return {
        "probe": {
            "seed": int(probe_seed),
            "batch_size": int(inputs.shape[0]),
            "loss": probe_loss_value,
        },
        "activations": activation_stats,
        "delta": delta_stats,
        "params": param_stats,
    }


def chi_estimates(activation_stats: dict[str, dict], delta_stats: dict[str, dict]) -> dict:
    """Formulas (1.19); layers with q(l) < 1e-30 are excluded from the tail."""
    names = list(activation_stats.keys())
    q_values = [float(activation_stats[name]["msq"]) for name in names]
    valid = len(q_values)
    while valid > 1 and q_values[valid - 1] < UNDERFLOW_THRESHOLD:
        valid -= 1
    if valid < 2:
        return {
            "chi_fwd": None,
            "chi_bwd": None,
            "layers_total": len(names),
            "layers_used": valid,
            "q_first": q_values[0] if q_values else None,
            "q_last": q_values[-1] if q_values else None,
        }
    exponent = 1.0 / (valid - 1)
    chi_fwd = (q_values[valid - 1] / q_values[0]) ** exponent if q_values[0] > 0 else None
    delta_values = [float(delta_stats[name]["msq_delta"]) for name in names if name in delta_stats]
    chi_bwd = None
    if len(delta_values) >= valid and delta_values[0] > 0 and delta_values[valid - 1] > 0:
        chi_bwd = (delta_values[0] / delta_values[valid - 1]) ** exponent
    return {
        "chi_fwd": chi_fwd,
        "chi_bwd": chi_bwd,
        "layers_total": len(names),
        "layers_used": valid,
        "q_first": q_values[0],
        "q_last": q_values[valid - 1],
    }


def build_trainability_summary(
    measurement: dict,
    *,
    loss_T: float | None = None,
    num_classes: int = 10,
) -> dict:
    activation_stats = measurement["activations"]
    delta_stats = measurement["delta"]
    param_stats = measurement["params"]
    layer_g = {
        name: stats["g_l"]
        for name, stats in param_stats.items()
        if stats.get("g_l") is not None
    }
    layer_var = OrderedDict((name, float(stats["var"])) for name, stats in activation_stats.items())
    zero_fractions = [float(stats["zero_fraction"]) for stats in activation_stats.values()]
    saturated = [
        float(stats["saturated_fraction"])
        for stats in activation_stats.values()
        if stats.get("saturated_fraction") is not None
    ]
    summary = {
        "rho_T": rho_T(loss_T, num_classes) if loss_T is not None else None,
        "GI": gradient_imbalance(layer_g),
        "AVD": activation_variation(layer_var),
        "max_zero_fraction": max(zero_fractions) if zero_fractions else None,
        "max_saturated_fraction": max(saturated) if saturated else None,
        "numerical_failure": numerical_failure(
            activation_stats=activation_stats,
            delta_stats=delta_stats,
            param_stats=param_stats,
            losses=[measurement.get("probe", {}).get("loss"), loss_T],
        ),
        "probe": measurement.get("probe"),
        "layer_g_l": {name: stats.get("g_l") for name, stats in param_stats.items()},
        "layers": {
            name: {
                "msq": stats["msq"],
                "var": stats["var"],
                "zero_fraction": stats["zero_fraction"],
                "saturated_fraction": stats.get("saturated_fraction"),
            }
            for name, stats in activation_stats.items()
        },
    }
    return summary
