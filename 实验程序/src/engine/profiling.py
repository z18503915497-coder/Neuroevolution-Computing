from __future__ import annotations

import time

import numpy as np
import psutil
import torch
from torch import nn

from ..utils import count_parameters


def profile_model(
    model: nn.Module,
    input_shape: tuple[int, ...],
    batch_sizes: list[int],
    device: torch.device,
    warmup: int = 10,
    repeats: int = 30,
) -> dict:
    model.eval()
    results = []
    process = psutil.Process()
    for batch_size in batch_sizes:
        batch_size = int(batch_size)
        inputs = torch.randn(batch_size, *input_shape, device=device)
        with torch.no_grad():
            for _ in range(max(0, int(warmup))):
                model(inputs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times = []
            for _ in range(max(1, int(repeats))):
                start = time.perf_counter()
                model(inputs)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
        values = np.asarray(times, dtype=np.float64)
        median = float(np.median(values))
        results.append(
            {
                "batch_size": batch_size,
                "latency_mean_ms": float(values.mean() * 1000.0),
                "latency_median_ms": float(median * 1000.0),
                "latency_p95_ms": float(np.percentile(values, 95) * 1000.0),
                "throughput_samples_per_sec": float(batch_size / median) if median > 0 else None,
            }
        )
    return {
        "num_parameters": count_parameters(model),
        "device": str(device),
        "input_shape": list(input_shape),
        "warmup": int(warmup),
        "repeats": int(repeats),
        "batch_sizes": results,
        "rss_mb": process.memory_info().rss / (1024 * 1024),
        "cuda_peak_memory_mb": (
            torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == "cuda" else None
        ),
    }
