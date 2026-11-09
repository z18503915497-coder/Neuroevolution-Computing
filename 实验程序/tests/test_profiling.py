from __future__ import annotations

import math

import torch

from src.engine.profiling import profile_model
from src.models import SmallCNN


def test_profile_model_statistics_cpu():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = SmallCNN(width=4, depth=2, num_classes=10).eval()
        report = profile_model(
            model,
            input_shape=(3, 32, 32),
            batch_sizes=[1, 8],
            device=torch.device("cpu"),
            warmup=10,
            repeats=30,
        )
        expected_parameters = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        assert report["num_parameters"] == expected_parameters
        assert report["warmup"] == 10
        assert report["repeats"] == 30
        for row in report["batch_sizes"]:
            assert row["warmup_iterations"] == 10
            assert row["measurements"] >= 30
            assert len(row["raw_latencies_ms"]) == row["measurements"]
            assert row["first_unwarmed_latency_ms"] > 0
            assert row["latency_mean_ms"] > 0
            assert row["latency_median_ms"] > 0
            assert row["latency_p95_ms"] >= row["latency_median_ms"]
            assert row["latency_sample_std_ms"] >= 0
            assert math.isclose(
                row["throughput_samples_per_sec"],
                row["batch_size"] / (row["latency_median_ms"] / 1000.0),
                rel_tol=1e-9,
            )
            assert row["cv_within_10_percent"] == (row["latency_cv"] <= 0.10)
    finally:
        torch.set_num_threads(old_threads)
