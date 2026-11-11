# -*- coding: utf-8 -*-
"""Lab 3 E2: measure sequence length cost for math and sdpa attention backends."""
from __future__ import annotations

import argparse
import json
import statistics
import time
import tracemalloc
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from .config import config_hash, experiment_conditions_hash
from .diagnostics.extrapolation import fit_log_slope, two_point_slope
from .engine.manifest import (
    build_exp_id,
    build_manifest,
    create_run_dir,
    write_environment,
    write_git_artifacts,
    write_manifest,
    write_resolved_config,
)
from .lab3_common import (
    build_data_info,
    build_lab3_model,
    dataset_dir,
    load_dataset_manifest,
    load_lab3_config,
)
from .utils import get_git_state, relative_path, resolve_project_path, save_json, seed_everything, sha256_json


def _max_output_tensor_bytes(model: torch.nn.Module, tokens: torch.Tensor) -> int:
    maximum = [0]

    def visit(value) -> None:
        stack = [value]
        while stack:
            item = stack.pop()
            if torch.is_tensor(item):
                maximum[0] = max(maximum[0], int(item.numel() * item.element_size()))
            elif isinstance(item, (tuple, list)):
                stack.extend(item)

    handles = []
    for module in model.modules():
        if module is model:
            continue
        handles.append(module.register_forward_hook(lambda _module, _inputs, output: visit(output)))
    try:
        with torch.no_grad():
            model(tokens)
    finally:
        for handle in handles:
            handle.remove()
    return maximum[0]


def _tracemalloc_forward_bytes(model: torch.nn.Module, tokens: torch.Tensor) -> int:
    tracemalloc.start()
    try:
        with torch.no_grad():
            model(tokens)
        _current, peak = tracemalloc.get_traced_memory()
        return int(peak)
    finally:
        tracemalloc.stop()


def _measure(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    *,
    warmup: int,
    repeats: int,
) -> dict:
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(tokens)
    forward_times = []
    with torch.no_grad():
        for _ in range(repeats):
            start = time.perf_counter()
            model(tokens)
            forward_times.append(time.perf_counter() - start)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    targets = torch.randint(0, 64, (tokens.shape[0], tokens.shape[1]), dtype=torch.long, device=tokens.device)
    model.train()
    for _ in range(warmup):
        optimizer.zero_grad(set_to_none=True)
        logits = model(tokens)
        loss = F.cross_entropy(logits.reshape(-1, 64), targets.reshape(-1))
        loss.backward()
        optimizer.step()
    train_times = []
    for _ in range(repeats):
        optimizer.zero_grad(set_to_none=True)
        start = time.perf_counter()
        logits = model(tokens)
        loss = F.cross_entropy(logits.reshape(-1, 64), targets.reshape(-1))
        loss.backward()
        optimizer.step()
        train_times.append(time.perf_counter() - start)

    max_tensor = _max_output_tensor_bytes(model, tokens)
    traced = _tracemalloc_forward_bytes(model, tokens)
    return {
        "forward_median_sec": float(statistics.median(forward_times)),
        "forward_mean_sec": float(statistics.mean(forward_times)),
        "forward_p95_sec": float(sorted(forward_times)[int(0.95 * (len(forward_times) - 1))]),
        "train_step_median_sec": float(statistics.median(train_times)),
        "train_step_mean_sec": float(statistics.mean(train_times)),
        "max_forward_tensor_bytes": int(max_tensor),
        "tracemalloc_forward_peak_bytes": int(traced),
        "measurements": int(repeats),
        "warmup": int(warmup),
    }


def _alpha(values: dict[int, float]) -> dict:
    lengths = sorted(values)
    points = [values[length] for length in lengths]
    if any(value <= 0 for value in points):
        return {"slope_loglog": None, "slope_r2": None, "slope_two_largest": None, "doubling_ratios": {}}
    full = fit_log_slope(lengths, points)
    last_two = two_point_slope(lengths[-2], points[-2], lengths[-1], points[-1])
    doubling = {f"{lengths[i]}->{lengths[i+1]}": points[i + 1] / points[i] for i in range(len(points) - 1)}
    return {"slope_loglog": full["slope"], "slope_r2": full["r2"], "slope_two_largest": last_two, "doubling_ratios": doubling}


def _plot(results: dict, out_dir: Path) -> dict:
    paths = {}
    lengths = sorted(next(iter(results["backends"].values()))["lengths"])
    for metric, filename, ylabel, title in [
        ("forward_median_sec", "E2_time_forward.png", "forward time, s", "Forward time vs sequence length"),
        ("train_step_median_sec", "E2_time_train.png", "training step time, s", "Training step time vs sequence length"),
        ("max_forward_tensor_bytes", "E2_memory.png", "largest forward tensor, bytes", "Memory proxy vs sequence length"),
    ]:
        fig, axis = plt.subplots(figsize=(7.0, 4.3))
        for backend, record in results["backends"].items():
            values = [record["by_length"][str(length)][metric] for length in lengths]
            axis.plot(lengths, values, marker="o", label=f"{backend} (alpha={record['alpha'][metric]['slope_loglog']:.3f})")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("sequence length L")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
        fig.tight_layout()
        path = out_dir / filename
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths[metric] = str(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 3 E2 sequence profiler")
    parser.add_argument("--config", default="configs/lab3_e2.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    config = load_lab3_config(args.config, args.set)
    seed = int(config["experiment"]["seed"])
    seed_everything(seed, deterministic=True, strict=False, num_threads=config["experiment"].get("num_threads"))
    device = torch.device(config["experiment"].get("device", "cpu"))
    manifest = load_dataset_manifest(config)
    data_info = build_data_info(config, manifest)
    backends = [str(x) for x in config["lab3"].get("backends", ["math", "sdpa"])]
    lengths = [int(x) for x in config["lab3"].get("profile_lengths", [64, 128, 256, 512, 1024])]
    batch = int(config["lab3"].get("profile_batch_size", 4))
    warmup = int(config["lab3"].get("profile_warmup", 10))
    repeats = int(config["lab3"].get("profile_repeats", 30))

    results = {
        "stage": "Lab 3 E2 complexity profiling",
        "seed": seed,
        "task": config["lab3"]["task"],
        "batch_size": batch,
        "lengths": lengths,
        "warmup": warmup,
        "repeats": repeats,
        "backends": {},
        "width_probe": {},
    }
    for backend in backends:
        by_length = {}
        for length in lengths:
            model_config = json.loads(json.dumps(config))
            model_config["model"]["attention_backend"] = backend
            model_config["model"]["position_mode"] = "sinusoidal"
            model = build_lab3_model(model_config, seed=seed)
            model.to(device)
            tokens = torch.randint(0, 64, (batch, length), dtype=torch.long, device=device)
            measurement = _measure(model, tokens, warmup=warmup, repeats=repeats)
            by_length[str(length)] = measurement
            print(json.dumps({"backend": backend, "length": length, **measurement}, ensure_ascii=False), flush=True)
        alpha = {
            metric: _alpha({int(length): by_length[str(length)][metric] for length in lengths})
            for metric in (
                "forward_median_sec",
                "train_step_median_sec",
                "max_forward_tensor_bytes",
                "tracemalloc_forward_peak_bytes",
            )
        }
        results["backends"][backend] = {"lengths": lengths, "by_length": by_length, "alpha": alpha}

    if "math" in results["backends"]:
        base = results["backends"]["math"]
        reference_length = int(config["lab3"].get("width_probe_length", 256))
        reference = base["by_length"].get(str(reference_length))
        if reference is not None:
            wide_config = json.loads(json.dumps(config))
            wide_config["model"]["attention_backend"] = "math"
            wide_config["model"]["position_mode"] = "sinusoidal"
            wide_config["model"]["d"] = int(config["lab3"].get("width_probe_d", 256))
            wide_model = build_lab3_model(wide_config, seed=seed).to(device)
            tokens = torch.randint(0, 64, (batch, reference_length), dtype=torch.long, device=device)
            wide = _measure(wide_model, tokens, warmup=warmup, repeats=repeats)
            ratio = wide["forward_median_sec"] / reference["forward_median_sec"]
            expected_total = (2 * reference_length**2 * 128 + 4 * reference_length * 128**2) / (
                reference_length**2 * 128 + reference_length * 128**2
            )
            results["width_probe"] = {
                "length": reference_length,
                "d_base": 128,
                "d_wide": int(wide_config["model"]["d"]),
                "forward_median_base_sec": reference["forward_median_sec"],
                "forward_median_wide_sec": wide["forward_median_sec"],
                "measured_ratio": ratio,
                "attention_term_expected_ratio": 2.0,
                "projection_term_expected_ratio": 4.0,
                "combined_expected_ratio": expected_total,
            }

    cfg_hash = config_hash(config)
    condition_hash = experiment_conditions_hash(config)
    git_state = get_git_state()
    exp_id = build_exp_id(condition_hash, data_info["data_fingerprint"], seed, git_state)
    runs_root = resolve_project_path(config["experiment"]["output_root"])
    run_id, run_dir = create_run_dir(runs_root, exp_id)
    write_resolved_config(run_dir, config)
    probe_model = build_lab3_model(config, seed=seed)
    num_parameters = int(sum(parameter.numel() for parameter in probe_model.parameters()))
    record = build_manifest(
        run_id=run_id,
        exp_id=exp_id,
        config=config,
        config_hash=cfg_hash,
        git_state=git_state,
        data_info=data_info,
        seed=seed,
        device=device,
        num_parameters=num_parameters,
        run_dir=run_dir,
        condition_hash=condition_hash,
    )
    record["kind"] = "lab3_profile"
    record["lab3"] = {"backends": backends, "lengths": lengths, "batch_size": batch}
    write_manifest(run_dir, record)
    write_environment(run_dir, device)
    write_git_artifacts(run_dir, git_state)
    figures = _plot(results, run_dir)
    results.update(
        {
            "run_id": run_id,
            "git": {"commit": git_state.get("commit"), "dirty": bool(git_state.get("dirty"))},
            "data_fingerprint": data_info["data_fingerprint"],
            "figures": figures,
            "note": (
                "max_forward_tensor_bytes is a measured largest output tensor (not 4hL^2); "
                "tracemalloc tracks Python allocations and may miss PyTorch C++ allocations"
            ),
        }
    )
    save_json(run_dir / "summary.json", results)
    save_json(run_dir / "profile.json", results)
    save_json(resolve_project_path("实验结果/实验3/分析/E2_profile.json"), results)
    print(json.dumps({"run_id": run_id, "figures": figures}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
