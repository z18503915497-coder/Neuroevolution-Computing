"""Activation statistics collected with forward hooks (no forward() changes)."""

from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn


def tensor_stats(tensor: torch.Tensor, *, activation: str) -> dict:
    """Layer statistics in float64. Works on detached tensors only."""
    x = tensor.detach().to(torch.float64)
    numel = int(x.numel())
    if numel == 0:
        raise ValueError("cannot compute statistics of an empty tensor")
    finite_mask = torch.isfinite(x)
    finite_count = int(finite_mask.sum().item())
    nonfinite_fraction = 1.0 - finite_count / numel
    x_safe = torch.where(finite_mask, x, torch.zeros_like(x))
    mean = x_safe.mean()
    var = x_safe.var(unbiased=False)
    msq = (x_safe * x_safe).mean()
    zero_fraction = (x_safe == 0).to(torch.float64).mean()
    saturated_fraction = None
    if str(activation).lower() == "tanh":
        # phi'(z) = 1 - tanh(z)^2 = 1 - h^2
        saturated_fraction = ((1.0 - x_safe * x_safe).abs() < 0.1).to(torch.float64).mean()
    return {
        "numel": numel,
        "mean": float(mean.item()),
        "std": float(var.sqrt().item()),
        "var": float(var.item()),
        "msq": float(msq.item()),
        "min": float(x_safe.min().item()),
        "max": float(x_safe.max().item()),
        "zero_fraction": float(zero_fraction.item()),
        "saturated_fraction": (
            float(saturated_fraction.item()) if saturated_fraction is not None else None
        ),
        "nonfinite_fraction": float(nonfinite_fraction),
    }


class ActivationMonitor:
    """Records per-layer activation statistics through forward hooks.

    Hooks never modify outputs and keep only detached float64 statistics,
    so no autograd graph is retained between measurements.
    """

    def __init__(self, model: nn.Module, *, activation: str | None = None):
        self.model = model
        self.activation = str(
            activation if activation is not None else getattr(model, "activation_name", "relu")
        ).lower()
        self._handles: list[object] = []
        self._records: "OrderedDict[str, list[dict]]" = OrderedDict()

    def _make_hook(self, name: str):
        def hook(module, inputs, output):
            if isinstance(output, tuple):
                output = output[0]
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"layer {name} did not return a tensor")
            self._records[name].append(tensor_stats(output, activation=self.activation))

        return hook

    def attach(self) -> "ActivationMonitor":
        for name, module in self.model.hidden_layers().items():
            self._records[name] = []
            self._handles.append(module.register_forward_hook(self._make_hook(name)))
        return self

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def clear(self) -> None:
        for name in self._records:
            self._records[name] = []

    def latest(self) -> dict[str, dict]:
        missing = [name for name, records in self._records.items() if not records]
        if missing:
            raise RuntimeError(f"no activation records for layers: {missing}")
        return {name: records[-1] for name, records in self._records.items()}

    def __enter__(self) -> "ActivationMonitor":
        return self.attach()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.detach()
