from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn

from ..utils import count_parameters


def _latency_stats(times_sec: list[float], batch_size: int) -> dict:
    values_ms = np.asarray(times_sec, dtype=np.float64) * 1000.0
    mean = float(values_ms.mean())
    median = float(np.median(values_ms))
    p95 = float(np.percentile(values_ms, 95))
    std = float(values_ms.std(ddof=1)) if values_ms.size > 1 else 0.0
    cv = std / mean if mean > 0 else None
    return {
        "measurements": int(values_ms.size),
        "latency_mean_ms": mean,
        "latency_median_ms": median,
        "latency_p95_ms": p95,
        "latency_min_ms": float(values_ms.min()),
        "latency_max_ms": float(values_ms.max()),
        "latency_sample_std_ms": std,
        "latency_cv": cv,
        "cv_within_10_percent": bool(cv is not None and cv <= 0.10),
        "throughput_samples_per_sec": (
            float(batch_size / (median / 1000.0)) if median > 0 else None
        ),
        "throughput_mean_samples_per_sec": (
            float(batch_size / (mean / 1000.0)) if mean > 0 else None
        ),
        "per_sample_latency_mean_ms": float(mean / batch_size),
    }


def profile_model(
    model: nn.Module,
    input_shape: tuple[int, ...],
    batch_sizes: list[int],
    device: torch.device,
    warmup: int = 10,
    repeats: int = 30,
) -> dict:
    """Measure CPU/GPU inference latency after warm-up.

    The first un-warmed forward is timed separately with the same timing range
    as the measured forwards. No file I/O, printing, hashing or plotting occurs
    inside the timed intervals.
    """
    device = torch.device(device)
    model.eval()
    warmup = max(10, int(warmup))
    repeats = max(30, int(repeats))
    input_generator = torch.Generator(device="cpu")
    input_generator.manual_seed(2026)
    process = psutil.Process()
    results = []
    for batch_size in [int(value) for value in batch_sizes]:
        inputs = torch.randn(
            batch_size,
            *input_shape,
            generator=input_generator,
            dtype=torch.float32,
        ).to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        with torch.inference_mode():
            start = time.perf_counter()
            model(inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        first_unwarmed_sec = time.perf_counter() - start

        with torch.inference_mode():
            for _ in range(warmup):
                model(inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()

        def measure(count: int) -> list[float]:
            values: list[float] = []
            with torch.inference_mode():
                for _ in range(count):
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    begin = time.perf_counter()
                    model(inputs)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    values.append(time.perf_counter() - begin)
            return values

        times = measure(repeats)
        rounds = 1
        while rounds < 3:
            current = _latency_stats(times, batch_size)
            if current["latency_cv"] is not None and current["latency_cv"] <= 0.10:
                break
            times.extend(measure(repeats))
            rounds += 1

        stats = _latency_stats(times, batch_size)
        result = {
            "batch_size": batch_size,
            "warmup_iterations": warmup,
            "measurement_repeats": stats["measurements"],
            "measurement_rounds": rounds,
            "first_unwarmed_latency_ms": float(first_unwarmed_sec * 1000.0),
            "first_to_warmed_median_ratio": (
                float(first_unwarmed_sec * 1000.0 / stats["latency_median_ms"])
                if stats["latency_median_ms"] > 0
                else None
            ),
            "raw_latencies_ms": [float(value * 1000.0) for value in times],
            **stats,
        }
        if stats["latency_cv"] is not None and stats["latency_cv"] > 0.10:
            result["cv_exceeded_note"] = (
                "CV still above 10% after maximum measurement rounds; raw values retained; "
                "CPU timing variability is the likely source."
            )
        results.append(result)

    return {
        "num_parameters": count_parameters(model),
        "device": str(device),
        "num_threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "input_shape": list(input_shape),
        "input_dtype": "torch.float32",
        "input_source": "torch.randn(generator seed=2026), created outside timed intervals",
        "model_state": "eval",
        "inference_mode": True,
        "timing_method": (
            "time.perf_counter around a single model forward; CUDA synchronize before/after "
            "timed interval when CUDA is available; no file I/O, printing, hashing or plotting "
            "inside timed intervals"
        ),
        "warmup_required_min": 10,
        "repeats_required_min": 30,
        "warmup": warmup,
        "repeats": repeats,
        "batch_sizes": results,
        "rss_mb": process.memory_info().rss / (1024 * 1024),
        "cuda_peak_memory_mb": (
            torch.cuda.max_memory_allocated() / (1024 * 1024)
            if device.type == "cuda"
            else None
        ),
        "gpu_metrics_status": "measured" if device.type == "cuda" else "not_applicable_no_cuda",
    }


def save_profiling_plots(
    report: dict,
    out_dir: str | Path,
    prefix: str = "profiling",
) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = report["batch_sizes"]
    batches = [row["batch_size"] for row in rows]

    plt.figure(figsize=(7, 4.5))
    plt.plot(batches, [row["latency_mean_ms"] for row in rows], marker="o", label="mean")
    plt.plot(batches, [row["latency_median_ms"] for row in rows], marker="o", label="median")
    plt.plot(batches, [row["latency_p95_ms"] for row in rows], marker="o", label="p95")
    if rows and rows[0]["batch_size"] == 1:
        plt.axhline(
            rows[0]["first_unwarmed_latency_ms"],
            color="tab:red",
            linestyle="--",
            label="first un-warmed (B=1)",
        )
    plt.xlabel("batch size")
    plt.ylabel("latency (ms)")
    plt.title("Forward latency vs batch size")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    latency_path = out_dir / f"{prefix}_latency.png"
    plt.savefig(latency_path, dpi=120)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(
        batches,
        [row["throughput_samples_per_sec"] for row in rows],
        marker="o",
        label="throughput",
    )
    if rows:
        best = max(rows, key=lambda row: row["throughput_samples_per_sec"])
        plt.scatter(
            [best["batch_size"]],
            [best["throughput_samples_per_sec"]],
            color="tab:red",
            zorder=5,
            label=f"max @ B={best['batch_size']}",
        )
    plt.xlabel("batch size")
    plt.ylabel("throughput (samples/second)")
    plt.title("Forward throughput vs batch size")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    throughput_path = out_dir / f"{prefix}_throughput.png"
    plt.savefig(throughput_path, dpi=120)
    plt.close()

    return {
        "latency": str(latency_path),
        "throughput": str(throughput_path),
    }
