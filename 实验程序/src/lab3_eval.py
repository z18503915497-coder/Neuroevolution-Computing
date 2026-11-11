# -*- coding: utf-8 -*-
"""Evaluate a trained Lab 3 run at multiple lengths and optionally collect attention diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .diagnostics.attention_stats import summarize_attention
from .engine.checkpoint import load_checkpoint
from .lab3_common import (
    build_lab3_model,
    dataset_dir,
    evaluate_dataset,
    load_dataset_manifest,
    load_split,
    validate_lab3_config,
)
from .utils import load_yaml, relative_path, resolve_project_path, save_json, sha256_file


def _load_run(path: str) -> tuple[Path, dict, dict]:
    run_dir = resolve_project_path(path)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    config = load_yaml(run_dir / "config.resolved.yaml")
    validate_lab3_config(config)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    return run_dir, config, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Lab 3 run")
    parser.add_argument("--run", required=True)
    parser.add_argument("--lengths", nargs="*", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--diagnostic-count", type=int, default=64)
    parser.add_argument("--diagnostic-batch-size", type=int, default=8)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    run_dir, config, summary = _load_run(args.run)
    seed = int(config["experiment"]["seed"])
    device = torch.device(config["experiment"].get("device", "cpu"))
    model = build_lab3_model(config, seed=seed)
    checkpoint_path = run_dir / "checkpoints" / "last.pt"
    load_checkpoint(checkpoint_path, model, device=device, restore_rng=False)
    model.to(device)
    model.eval()

    manifest = load_dataset_manifest(config)
    lengths = args.lengths if args.lengths is not None else [int(x) for x in config["lab3"].get("test_lengths", manifest["test_lengths"])]
    metrics = {}
    reference = None
    for length in lengths:
        name = f"test_{length}"
        if name not in manifest["files"]:
            metrics[str(length)] = {"status": "not_prepared"}
            continue
        try:
            batch = load_split(config, name)
            result = evaluate_dataset(model, batch, device=device, batch_size=args.batch_size)
        except (RuntimeError, MemoryError) as error:
            metrics[str(length)] = {"status": "failed", "error": str(error)}
            continue
        if int(length) == int(config["lab3"]["train_max"]):
            reference = result["accuracy"]
        metrics[str(length)] = {
            "status": "evaluated",
            "accuracy": result["accuracy"],
            "loss": result["loss"],
            "count": result["count"],
            "n_sequences": int(batch["tokens"].shape[0]),
            "er": None,
        }
    if reference is not None:
        for length, row in metrics.items():
            if row.get("status") != "evaluated":
                continue
            row["er"] = row["accuracy"] / (reference + 1e-8)
            row["er_valid"] = int(length) == int(config["lab3"]["train_max"]) or reference > (1.0 / 64.0 + 0.05)

    p1 = None
    if str(model.position_mode) == "learned":
        target = 2 * int(config["lab3"]["train_max"])
        name = f"test_{target}"
        if name in manifest["files"]:
            original_rule = model.position.rule
            model.position.rule = "P1"
            try:
                batch = load_split(config, name)
                result = evaluate_dataset(model, batch, device=device, batch_size=args.batch_size)
            except (RuntimeError, MemoryError) as error:
                p1 = {"length": target, "rule": "P1", "status": "failed", "error": str(error)}
            else:
                p1 = {"length": target, "rule": "P1", "status": "evaluated", "accuracy": result["accuracy"], "loss": result["loss"], "count": result["count"]}
            finally:
                model.position.rule = original_rule

    diagnostics = None
    if args.diagnostics:
        diagnostic_lengths = [int(config["lab3"]["train_max"]), 2 * int(config["lab3"]["train_max"])]
        diagnostics = []
        for length in diagnostic_lengths:
            name = f"test_{length}"
            if name not in manifest["files"]:
                continue
            try:
                batch = load_split(config, name)
                subset = {key: value[: args.diagnostic_count] for key, value in batch.items() if torch.is_tensor(value)}
                subset["task"] = batch["task"]
                subset["length"] = batch["length"]
                result = evaluate_dataset(
                    model,
                    subset,
                    device=device,
                    batch_size=args.diagnostic_batch_size,
                    return_attention=True,
                )
                summary_attention = summarize_attention(
                    result["attention"],
                    result["answer_positions"],
                    result["source_positions"],
                    window=16,
                )
            except (RuntimeError, MemoryError) as error:
                diagnostics.append({"length": int(length), "status": "failed", "error": str(error)})
                continue
            diagnostics.append(
                {
                    "length": int(length),
                    "status": "evaluated",
                    "n_sequences": int(subset["tokens"].shape[0]),
                    "attention_backend": model.attention_backend,
                    "summary": summary_attention,
                }
            )

    record = {
        "stage": "Lab 3 evaluation",
        "run_id": summary["run_id"],
        "checkpoint": relative_path(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "position_mode": model.position_mode,
        "position_rule": model.position_rule,
        "attention_backend": model.attention_backend,
        "seed": seed,
        "task": config["lab3"]["task"],
        "train_max": int(config["lab3"]["train_max"]),
        "test_lengths": [int(x) for x in lengths],
        "metrics": metrics,
        "p1": p1,
        "diagnostics": diagnostics,
        "data_fingerprint": summary["data"]["data_fingerprint"],
        "git": summary["git"],
    }
    out = resolve_project_path(args.out) if args.out else run_dir / "evaluation.json"
    save_json(out, record)
    if diagnostics is not None:
        save_json(run_dir / "attention_diagnostics.json", {"run_id": summary["run_id"], "diagnostics": diagnostics})
    print(json.dumps({"run_id": summary["run_id"], "metrics": metrics, "p1": p1, "out": str(out)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
