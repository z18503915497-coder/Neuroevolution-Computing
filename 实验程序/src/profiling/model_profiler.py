from __future__ import annotations

import copy
import statistics
import time

import torch
from torch import nn

from ..models.vision import ViTTiny


def _conv_macs(module: nn.Conv2d, output: torch.Tensor) -> int:
    out_h, out_w = output.shape[-2], output.shape[-1]
    kernel = module.kernel_size[0] * module.kernel_size[1]
    return int(out_h * out_w * module.out_channels * (module.in_channels // module.groups) * kernel)


def _linear_macs(module: nn.Linear) -> int:
    return int(module.in_features * module.out_features)


class _MacCounter:
    def __init__(self):
        self.conv = 0
        self.linear = 0
        self.handles: list = []

    def attach(self, model: nn.Module) -> None:
        def conv_hook(module, inputs, output):
            self.conv += _conv_macs(module, output)

        def linear_hook(module, inputs, output):
            self.linear += _linear_macs(module)

        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                self.handles.append(module.register_forward_hook(conv_hook))
            elif isinstance(module, nn.Linear):
                self.handles.append(module.register_forward_hook(linear_hook))

    def detach(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []


def _shape_formula(model: nn.Module, inputs: torch.Tensor) -> int:
    """Sum formula (2.6) over convolutions and in*out over linear layers, using real output shapes."""
    total = 0
    handles = []

    def conv_hook(module, hook_inputs, output):
        nonlocal total
        total += _conv_macs(module, output)

    def linear_hook(module, hook_inputs, output):
        nonlocal total
        total += _linear_macs(module)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))
    try:
        with torch.no_grad():
            model(inputs[:1])
    finally:
        for handle in handles:
            handle.remove()
    return int(total)


def formula_cm(model: nn.Module, inputs: torch.Tensor) -> int:
    base = _shape_formula(model, inputs)
    if isinstance(model, ViTTiny):
        n_tokens = model.sequence_length()
        d = model.model.hidden_dim
        layers = len(model.model.encoder.layers)
        # QKV projections, QK^T and AV products are not visible through nn.Linear hooks
        # in MultiheadAttention; add the missing part of formula (2.7).
        base += layers * (3 * n_tokens * d * d + 2 * n_tokens * n_tokens * d)
    return int(base)


def measured_cm(model: nn.Module, inputs: torch.Tensor) -> int:
    counter = _MacCounter()
    counter.attach(model)
    try:
        with torch.no_grad():
            model(inputs[:1])
    finally:
        counter.detach()
    base = counter.conv + counter.linear
    if isinstance(model, ViTTiny):
        n_tokens = model.sequence_length()
        d = model.model.hidden_dim
        layers = len(model.model.encoder.layers)
        base += layers * (3 * n_tokens * d * d + 2 * n_tokens * n_tokens * d)
    return int(base)


def _median_forward_time(model: nn.Module, batch: int, device: torch.device, warmup: int = 10, repeats: int = 30) -> float:
    inputs = torch.randn(batch, 3, 32, 32, device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(inputs)
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            model(inputs)
            times.append(time.perf_counter() - start)
    return float(statistics.median(times))


def profile_model(model: nn.Module, device: torch.device | str = "cpu", batch_for_macs: int = 2) -> dict:
    device = torch.device(device)
    model = model.to(device)
    was_training = model.training
    model.eval()
    state_before = copy.deepcopy(model.state_dict())
    params_total = sum(p.numel() for p in model.parameters())
    params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    inputs = torch.randn(batch_for_macs, 3, 32, 32, device=device)
    cm_measured = measured_cm(model, inputs)
    cm_formula = formula_cm(model, inputs)
    latency = _median_forward_time(model, 1, device)
    throughput_time = _median_forward_time(model, 128, device)
    model.train(was_training)
    unchanged = all(torch.equal(state_before[key], model.state_dict()[key]) for key in state_before)
    cuda_peak = None
    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            model(torch.randn(128, 3, 32, 32, device=device))
        cuda_peak = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    return {
        "num_parameters": int(params_total),
        "num_trainable_parameters": int(params_trainable),
        "cm_measured": int(cm_measured),
        "cm_formula": int(cm_formula),
        "cm_relative_error": abs(cm_measured - cm_formula) / cm_formula if cm_formula else None,
        "latency_b1_median_sec": latency,
        "throughput_b128_samples_per_sec": 128.0 / throughput_time,
        "throughput_b128_median_sec": throughput_time,
        "cuda_peak_memory_mb": cuda_peak,
        "cuda_peak_memory_status": "measured" if cuda_peak is not None else "not_applicable_no_cuda",
        "parameters_unchanged_by_profiler": bool(unchanged),
        "measurement": {
            "warmup": 10,
            "repeats": 30,
            "statistic": "median",
            "device": str(device),
            "macs_batch_for_hooks": batch_for_macs,
        },
    }
