"""Gradient statistics collected with tensor hooks (gradients are never modified)."""

from __future__ import annotations

import math
from collections import OrderedDict

import torch
from torch import nn


def _norm64(tensors: list[torch.Tensor]) -> float | None:
    if not tensors:
        return None
    total = 0.0
    for tensor in tensors:
        value = tensor.detach().to(torch.float64)
        total += float((value * value).sum().item())
    return math.sqrt(total)


def _msq64(tensor: torch.Tensor) -> float:
    value = tensor.detach().to(torch.float64)
    return float((value * value).mean().item())


def _has_nonfinite(tensor: torch.Tensor) -> bool:
    return not bool(torch.isfinite(tensor.detach().to(torch.float64)).all().item())


class GradientMonitor:
    """Records layer output gradient (delta) and parameter gradient statistics.

    Call ``attach()`` before the forward pass, then ``capture_parameter_grads()``
    after ``backward()``. The monitor only stores float statistics; it never
    keeps references to graph tensors or modifies gradients.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self._handles: list[object] = []
        self._tensor_hooks: list[object] = []
        self._delta_records: "OrderedDict[str, list[dict]]" = OrderedDict()
        self._param_records: "OrderedDict[str, list[dict]]" = OrderedDict()

    def _make_forward_hook(self, name: str):
        def hook(module, inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if not isinstance(tensor, torch.Tensor) or not tensor.requires_grad:
                return

            def tensor_hook(grad, layer_name=name):
                self._delta_records[layer_name].append(
                    {
                        "msq_delta": _msq64(grad),
                        "grad_norm_output": _norm64([grad]),
                        "nonfinite": _has_nonfinite(grad),
                    }
                )

            self._tensor_hooks.append(tensor.register_hook(tensor_hook))

        return hook

    def attach(self) -> "GradientMonitor":
        for name, module in self.model.hidden_layers().items():
            self._delta_records[name] = []
            self._param_records[name] = []
            self._handles.append(module.register_forward_hook(self._make_forward_hook(name)))
        output_layer = getattr(self.model, "classifier", None)
        if output_layer is not None:
            self._delta_records["output"] = []
            self._param_records["output"] = []
            self._handles.append(output_layer.register_forward_hook(self._make_forward_hook("output")))
        return self

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        for handle in self._tensor_hooks:
            handle.remove()
        self._handles = []
        self._tensor_hooks = []

    def capture_parameter_grads(self) -> None:
        eps = 1e-12
        for name, params in self.model.diagnostic_parameter_groups().items():
            grads = [p.grad for p in params if p.grad is not None]
            grad_norm = _norm64(grads)
            param_norm = _norm64([p for p in params])
            param_count = int(sum(p.numel() for p in params))
            nonfinite = any(_has_nonfinite(g) for g in grads if g is not None)
            g_l = (
                grad_norm / math.sqrt(param_count)
                if grad_norm is not None and param_count > 0
                else None
            )
            ratio = (
                grad_norm / (param_norm + eps)
                if grad_norm is not None and param_norm is not None
                else None
            )
            self._param_records.setdefault(name, []).append(
                {
                    "grad_norm": grad_norm,
                    "param_norm": param_norm,
                    "param_count": param_count,
                    "g_l": g_l,
                    "grad_param_ratio": ratio,
                    "nonfinite": bool(nonfinite),
                }
            )

    def latest_delta(self) -> dict[str, dict]:
        records = {name: items[-1] for name, items in self._delta_records.items() if items}
        if not records:
            raise RuntimeError("no output-gradient records collected")
        return records

    def latest_params(self) -> dict[str, dict]:
        records = {name: items[-1] for name, items in self._param_records.items() if items}
        if not records:
            raise RuntimeError("no parameter-gradient records collected")
        return records

    def clear(self) -> None:
        for records in self._delta_records.values():
            records.clear()
        for records in self._param_records.values():
            records.clear()

    def __enter__(self) -> "GradientMonitor":
        return self.attach()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.detach()
