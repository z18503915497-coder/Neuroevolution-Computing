"""Trainability metrics (rho_T, GI, AVD), measurement entry points, residual growth."""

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


def _run_measured_step(
    model: nn.Module,
    forward_loss,
    *,
    loss_info: dict,
    gradient_source: str,
) -> dict:
    model.zero_grad(set_to_none=True)
    activation_monitor = ActivationMonitor(model).attach()
    gradient_monitor = GradientMonitor(model).attach()
    try:
        loss = forward_loss()
        loss.backward()
        gradient_monitor.capture_parameter_grads()
        activation_stats = activation_monitor.latest()
        delta_stats = gradient_monitor.latest_delta()
        param_stats = gradient_monitor.latest_params()
        loss_value = float(loss.detach().item())
    finally:
        activation_monitor.detach()
        gradient_monitor.detach()
        model.zero_grad(set_to_none=True)
    return {
        "loss": loss_value,
        "loss_info": loss_info,
        "gradient_source": gradient_source,
        "activations": activation_stats,
        "delta": delta_stats,
        "params": param_stats,
    }


def measure_forward_backward(
    model: nn.Module,
    inputs: torch.Tensor,
    *,
    probe_seed: int,
) -> dict:
    """One label-free probe measurement (1.18): forward_features + u^T h / B backward.

    This probes the network itself; its gradient is NOT the training loss gradient.
    """
    device = inputs.device

    def forward_loss():
        h_last = model.forward_features(inputs)
        u = make_probe_vector(h_last.shape[1], probe_seed, device=device, dtype=h_last.dtype)
        return (h_last @ u).mean()

    measurement = _run_measured_step(
        model,
        forward_loss,
        loss_info={
            "kind": "label_free_probe",
            "seed": int(probe_seed),
            "batch_size": int(inputs.shape[0]),
        },
        gradient_source="label_free_probe",
    )
    measurement["probe"] = {
        "seed": int(probe_seed),
        "batch_size": int(inputs.shape[0]),
        "loss": measurement["loss"],
    }
    return measurement


def measure_loss_gradient(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    criterion: nn.Module | None = None,
) -> dict:
    """Gradient measurement from the REAL supervised training loss on a fixed batch.

    Used for per-step GI/g_l statistics during training (formula 1.15), keeping
    them separate from label-free probe measurements (formula 1.18).
    """
    criterion = criterion or nn.CrossEntropyLoss()

    def forward_loss():
        return criterion(model(inputs), targets)

    measurement = _run_measured_step(
        model,
        forward_loss,
        loss_info={
            "kind": "train_loss_fixed_batch",
            "batch_size": int(targets.numel()),
            "criterion": "cross_entropy",
        },
        gradient_source="train_loss_fixed_batch",
    )
    measurement["probe"] = None
    return measurement


def chi_estimates(activation_stats: dict[str, dict], delta_stats: dict[str, dict]) -> dict:
    """Formulas (1.19); layers with q(l) < 1e-30 are excluded from the tail."""
    names = list(activation_stats.keys())
    total = len(names)
    nonfinite = any(
        float(stats.get("nonfinite_fraction", 0.0)) > 0.0 for stats in activation_stats.values()
    ) or any(bool(stats.get("nonfinite", False)) for stats in delta_stats.values())
    if nonfinite:
        return {
            "chi_fwd": None,
            "chi_bwd": None,
            "layers_total": total,
            "layers_used": 0,
            "layers_excluded": total,
            "q_first": None,
            "q_last": None,
            "reason": "numerical_failure",
        }

    q_values = [float(activation_stats[name]["msq"]) for name in names]
    valid = len(q_values)
    while valid > 1 and q_values[valid - 1] < UNDERFLOW_THRESHOLD:
        valid -= 1
    excluded = total - valid
    if valid < 2:
        return {
            "chi_fwd": None,
            "chi_bwd": None,
            "layers_total": total,
            "layers_used": valid,
            "layers_excluded": excluded,
            "q_first": q_values[0] if q_values else None,
            "q_last": q_values[-1] if q_values else None,
            "reason": "insufficient_valid_layers",
        }
    exponent = 1.0 / (valid - 1)
    chi_fwd = (q_values[valid - 1] / q_values[0]) ** exponent if q_values[0] > 0 else None
    delta_values = [float(delta_stats[name]["msq_delta"]) for name in names if name in delta_stats]
    chi_bwd = None
    if len(delta_values) >= valid and delta_values[0] > 0 and delta_values[valid - 1] > 0:
        chi_bwd = (delta_values[0] / delta_values[valid - 1]) ** exponent
    reason = None
    if chi_fwd is None:
        reason = "q_first_nonpositive"
    elif chi_bwd is None:
        reason = "delta_values_unavailable_or_nonpositive"
    return {
        "chi_fwd": chi_fwd,
        "chi_bwd": chi_bwd,
        "layers_total": total,
        "layers_used": valid,
        "layers_excluded": excluded,
        "q_first": q_values[0],
        "q_last": q_values[valid - 1],
        "reason": reason,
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
    measurement_loss = None
    if measurement.get("probe") is not None:
        measurement_loss = measurement["probe"].get("loss")
    if measurement_loss is None:
        measurement_loss = measurement.get("loss")
    failure = numerical_failure(
        activation_stats=activation_stats,
        delta_stats=delta_stats,
        param_stats=param_stats,
        losses=[measurement_loss, loss_T],
    )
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
    rho_value = None
    if loss_T is not None and math.isfinite(float(loss_T)):
        rho_value = rho_T(loss_T, num_classes)
    summary = {
        "rho_T": rho_value,
        "GI": None if failure else gradient_imbalance(layer_g),
        "AVD": None if failure else activation_variation(layer_var),
        "max_zero_fraction": None if failure else (max(zero_fractions) if zero_fractions else None),
        "max_saturated_fraction": None if failure else (max(saturated) if saturated else None),
        "numerical_failure": failure,
        "invalid_reason": "numerical_failure" if failure else None,
        "gradient_source": measurement.get("gradient_source"),
        "loss_info": measurement.get("loss_info"),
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


def measure_residual_growth(model: nn.Module, inputs: torch.Tensor, *, mode: str = "eval") -> dict:
    """E2 signal-growth evidence for residual networks (PDF p. 9, formulas 1.11-1.13).

    q0  = mean square of the activation entering the first residual block (stem output)
    qL  = mean square after the last residual block
    c   = mean square of the first branch output F(h0) divided by mean square of h0
    alpha=1:      (qL/q0)^(1/L) vs 1+c, relative error <= 0.2
    alpha=1/sqrt(L): qL/q0 <= 1.2 * exp(c)
    """
    blocks = getattr(model, "blocks", None)
    stem = getattr(model, "stem", None)
    if not blocks or stem is None or not hasattr(blocks[0], "branch"):
        raise TypeError("residual growth measurement requires a ResidualMLP-style model")
    was_training = model.training
    if str(mode).lower() == "train":
        model.train()
    else:
        model.eval()
    captured: dict[str, torch.Tensor] = {}
    handles = []

    def capture(name: str):
        def hook(module, hook_inputs, hook_output):
            tensor = hook_output[0] if isinstance(hook_output, tuple) else hook_output
            captured[name] = tensor.detach().to(torch.float64)

        return hook

    try:
        handles.append(stem[-1].register_forward_hook(capture("h0")))
        handles.append(blocks[0].branch.register_forward_hook(capture("branch0")))
        handles.append(blocks[-1].register_forward_hook(capture("h_last")))
        with torch.no_grad():
            model.forward_features(inputs)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    depth = len(blocks)
    alpha = float(getattr(model, "alpha", 1.0))
    alpha_mode = str(getattr(model, "residual_alpha_mode", "one")).lower()
    result = {
        "mode": str(mode).lower(),
        "depth_blocks": int(depth),
        "alpha": alpha,
        "alpha_mode": alpha_mode,
    }
    finite = all(bool(torch.isfinite(t).all().item()) for t in captured.values())
    if not finite:
        result.update(
            {
                "q0": None,
                "qL": None,
                "q_ratio": None,
                "branch_msq": None,
                "c": None,
                "growth_per_block": None,
                "theory_1_plus_c": None,
                "rel_err": None,
                "threshold": None,
                "pass": None,
                "numerical_failure": True,
                "reason": "non_finite_activation",
            }
        )
        return result

    q0 = float((captured["h0"] * captured["h0"]).mean().item())
    branch_msq = float((captured["branch0"] * captured["branch0"]).mean().item())
    qL = float((captured["h_last"] * captured["h_last"]).mean().item())
    result.update(
        {
            "q0": q0,
            "qL": qL,
            "branch_msq": branch_msq,
            "numerical_failure": False,
            "reason": None,
        }
    )
    if q0 <= 0:
        result.update(
            {
                "q_ratio": None,
                "c": None,
                "growth_per_block": None,
                "theory_1_plus_c": None,
                "rel_err": None,
                "threshold": None,
                "pass": None,
                "reason": "q0_nonpositive",
            }
        )
        return result
    c = branch_msq / q0
    result["c"] = c
    result["q_ratio"] = qL / q0
    if alpha_mode == "one":
        growth = (qL / q0) ** (1.0 / depth) if qL > 0 else None
        theory = 1.0 + c
        rel_err = abs(growth - theory) / theory if growth is not None else None
        result.update(
            {
                "growth_per_block": growth,
                "theory_1_plus_c": theory,
                "rel_err": rel_err,
                "threshold": 0.2,
                "pass": rel_err is not None and rel_err <= 0.2,
                "criterion": "(qL/q0)^(1/L) vs 1+c, relative error <= 0.2",
            }
        )
    elif alpha_mode == "inv_sqrt":
        threshold = 1.2 * math.exp(c)
        result.update(
            {
                "growth_per_block": None,
                "theory_1_plus_c": None,
                "rel_err": None,
                "threshold": threshold,
                "pass": qL / q0 <= threshold,
                "criterion": "qL/q0 <= 1.2*exp(c)",
            }
        )
    else:
        result.update(
            {
                "growth_per_block": None,
                "theory_1_plus_c": None,
                "rel_err": None,
                "threshold": None,
                "pass": None,
                "reason": "unknown_alpha_mode",
            }
        )
    return result
