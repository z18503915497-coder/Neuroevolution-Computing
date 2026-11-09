"""Layer diagnostics for trainability analysis (Lab 1)."""

from .activations import ActivationMonitor, tensor_stats
from .gradients import GradientMonitor
from .trainability import (
    EPS,
    UNDERFLOW_THRESHOLD,
    activation_variation,
    build_trainability_summary,
    chi_estimates,
    gradient_imbalance,
    make_probe_vector,
    measure_forward_backward,
    measure_loss_gradient,
    measure_residual_growth,
    rho_T,
)

__all__ = [
    "ActivationMonitor",
    "GradientMonitor",
    "tensor_stats",
    "rho_T",
    "gradient_imbalance",
    "activation_variation",
    "build_trainability_summary",
    "chi_estimates",
    "make_probe_vector",
    "measure_forward_backward",
    "measure_loss_gradient",
    "measure_residual_growth",
    "EPS",
    "UNDERFLOW_THRESHOLD",
]
