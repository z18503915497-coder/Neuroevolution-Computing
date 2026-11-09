from __future__ import annotations

import argparse
import json

import torch

from .config import load_config
from .engine.checkpoint import load_checkpoint
from .engine.profiling import profile_model, save_profiling_plots
from .models import build_model
from .utils import (
    get_env_info,
    get_git_state,
    iso_now,
    relative_path,
    resolve_device,
    resolve_project_path,
    save_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile a Lab 0 model configuration")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--plot-prefix", default="profiling")
    args = parser.parse_args()

    config = load_config(args.config, args.set)
    torch.set_num_threads(int(config["experiment"].get("num_threads", 4)))
    device = resolve_device(config["experiment"].get("device", "auto"))
    model = build_model(config).to(device)

    checkpoint_info = None
    if args.checkpoint:
        checkpoint_path = resolve_project_path(args.checkpoint)
        payload = load_checkpoint(
            checkpoint_path, model, device=device, restore_rng=False
        )
        checkpoint_info = {
            "path": relative_path(checkpoint_path),
            "run_id": payload.get("run_id"),
            "exp_id": payload.get("exp_id"),
            "epoch": payload.get("epoch"),
            "global_step": payload.get("global_step"),
            "best_val_accuracy": payload.get("best_val_accuracy"),
            "best_val_loss": payload.get("best_val_loss"),
            "last_val_accuracy": payload.get("last_val_accuracy"),
            "last_val_loss": payload.get("last_val_loss"),
            "config_hash": payload.get("config_hash"),
            "condition_hash": payload.get("condition_hash"),
        }

    prof_cfg = config.get("profiling", {})
    report = profile_model(
        model,
        input_shape=tuple(config["data"].get("input_shape", [3, 32, 32])),
        batch_sizes=list(prof_cfg.get("batch_sizes", [1, 8, 32, 128])),
        device=device,
        warmup=int(prof_cfg.get("warmup", 10)),
        repeats=int(prof_cfg.get("repeats", 30)),
    )
    report["timestamp"] = iso_now()
    report["config_hash_note"] = "profile report is not a training run"
    report["checkpoint"] = checkpoint_info
    report["git"] = get_git_state()
    report["environment"] = get_env_info(device)
    report["cuda_available"] = torch.cuda.is_available()

    rows = report["batch_sizes"]
    if rows:
        smallest = min(rows, key=lambda row: row["batch_size"])
        min_latency = min(rows, key=lambda row: row["latency_median_ms"])
        max_throughput = max(
            rows, key=lambda row: row["throughput_samples_per_sec"]
        )
        q7_ratio = smallest["first_to_warmed_median_ratio"]
        if q7_ratio is None:
            q7_direction = "undefined"
        elif q7_ratio > 1.0:
            q7_direction = "first_unwarmed_slower"
        elif q7_ratio < 1.0:
            q7_direction = "first_unwarmed_faster"
        else:
            q7_direction = "equal"
        q7 = {
            "batch_size": smallest["batch_size"],
            "first_unwarmed_latency_ms": smallest["first_unwarmed_latency_ms"],
            "warmed_median_latency_ms": smallest["latency_median_ms"],
            "ratio_first_over_warmed_median": q7_ratio,
            "direction": q7_direction,
            "possible_processes": [
                "lazy operator/kernel selection and oneDNN/MKL initialization on first inference",
                "allocator/page-fault costs and cache warming",
                "thread-pool spin-up and CPU frequency scaling",
            ],
            "evidence_scope": (
                "The latency numbers are measured; the listed mechanisms are plausible "
                "interpretations and are not individually isolated by this profiling run."
            ),
            "source_run_id": checkpoint_info["run_id"] if checkpoint_info else None,
            "source_checkpoint": checkpoint_info["path"] if checkpoint_info else None,
        }
        same_batch = min_latency["batch_size"] == max_throughput["batch_size"]
        if same_batch:
            q8_explanation = (
                "The same batch size minimizes median latency and maximizes throughput "
                "in this measurement; per-batch overhead and parallelism happen to balance "
                "at that point."
            )
        else:
            q8_explanation = (
                "Median latency of one batch grows sublinearly with batch size, while "
                "throughput is batch_size divided by measured step time. The larger batch "
                "amortizes per-batch overhead, so maximum throughput occurs at a different "
                "(larger) batch size than minimum latency."
            )
        q8 = {
            "min_latency_batch_size": min_latency["batch_size"],
            "min_latency_median_ms": min_latency["latency_median_ms"],
            "max_throughput_batch_size": max_throughput["batch_size"],
            "max_throughput_samples_per_sec": max_throughput[
                "throughput_samples_per_sec"
            ],
            "same_batch_size": same_batch,
            "metric_basis": "median latency and throughput = batch_size / median latency",
            "explanation": q8_explanation,
            "source_run_id": checkpoint_info["run_id"] if checkpoint_info else None,
            "source_checkpoint": checkpoint_info["path"] if checkpoint_info else None,
        }
        report["counterfactuals"] = {"Q7": q7, "Q8": q8}

    out = (
        resolve_project_path(args.out)
        if args.out
        else resolve_project_path("实验结果/实验0/性能分析")
        / f"profiling_{report['timestamp'].replace(':', '').replace('+', '_')}.json"
    )
    plot_paths = save_profiling_plots(report, out.parent, prefix=args.plot_prefix)
    report["plots"] = {key: relative_path(value) for key, value in plot_paths.items()}
    save_json(out, report)

    summary = {
        "output": relative_path(out),
        "plots": report["plots"],
        "num_parameters": report["num_parameters"],
        "device": report["device"],
        "num_threads": report["num_threads"],
        "batch_sizes": [
            {
                "batch_size": row["batch_size"],
                "measurements": row["measurements"],
                "warmup": row["warmup_iterations"],
                "mean_ms": row["latency_mean_ms"],
                "median_ms": row["latency_median_ms"],
                "p95_ms": row["latency_p95_ms"],
                "sample_std_ms": row["latency_sample_std_ms"],
                "cv": row["latency_cv"],
                "throughput_samples_per_sec": row["throughput_samples_per_sec"],
                "first_unwarmed_ms": row["first_unwarmed_latency_ms"],
            }
            for row in report["batch_sizes"]
        ],
        "counterfactuals": report.get("counterfactuals"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
