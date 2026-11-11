# -*- coding: utf-8 -*-
"""Read-only realism checks for the Lab 3 E1 negative result."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from .data.synthetic_sequence import (
    CONTENT_SIZE,
    NEEDLE,
    QUERY,
    generate_batch,
    generate_sequences,
)
from .engine.checkpoint import load_checkpoint
from .lab3_common import (
    build_lab3_model,
    evaluate_dataset,
    load_dataset_manifest,
    load_split,
    validate_lab3_config,
)
from .utils import get_git_state, load_yaml, relative_path, resolve_project_path, save_json


def generator_checks(task: str, train_max: int, seed: int) -> dict:
    record = generate_sequences(task, train_max, 256, seed)
    tokens = record["tokens"]
    targets = record["targets"]
    answer = record["answer_positions"]
    source = record["source_positions"]
    rows = torch.arange(tokens.shape[0])
    needle_counts = (tokens == NEEDLE).sum(dim=1)
    checks = {
        "target_equals_source_token": bool((targets[rows, answer] == tokens[rows, source]).all().item()),
        "source_preceded_by_needle": bool((tokens[rows, source - 1] == NEEDLE).all().item()),
        "answer_position_is_query": bool((tokens[rows, answer] == QUERY).all().item()),
        "needle_unique_per_row": bool((needle_counts == 1).all().item()),
        "targets_only_at_answer": bool(((targets != -100).sum(dim=1) == 1).all().item()),
        "answer_positions_are_last": bool((answer == tokens.shape[1] - 1).all().item()),
        "targets_in_content_range": bool(((targets[rows, answer] >= 0) & (targets[rows, answer] < CONTENT_SIZE)).all().item()),
        "source_positions_inside": bool(((source >= 1) & (source < tokens.shape[1] - 1)).all().item()),
        "needle_answer_not_query": bool((tokens[rows, source] != QUERY).all().item()),
        "query_marker_once_per_row": bool(((tokens == QUERY).sum(dim=1) == 1).all().item()),
    }

    generator = torch.Generator().manual_seed(seed + 777)
    batch = generate_batch(task, 64, train_max, generator)
    b_rows = torch.arange(batch.tokens.shape[0])
    checks["train_batch_target_equals_source_token"] = bool(
        (batch.targets[b_rows, batch.answer_positions] == batch.tokens[b_rows, batch.source_positions]).all().item()
    )
    checks["train_batch_needle_unique"] = bool(
        ((batch.tokens == NEEDLE).sum(dim=1) == 1).all().item()
    )
    checks["train_batch_same_length"] = int(batch.tokens.shape[1])
    checks["train_batch_same_task"] = str(batch.task)
    return checks


def prediction_stats(model, batch: dict, device: torch.device, batch_size: int = 32) -> dict:
    tokens = batch["tokens"]
    targets = batch["targets"]
    entropies = []
    predictions = []
    with torch.no_grad():
        for start in range(0, tokens.shape[0], batch_size):
            x = tokens[start : start + batch_size].to(device)
            y = targets[start : start + batch_size].to(device)
            logits = model(x)
            flat_logits = logits.reshape(-1, logits.shape[-1])
            flat_targets = y.reshape(-1)
            mask = flat_targets != -100
            probabilities = torch.softmax(flat_logits[mask], dim=-1)
            entropies.append(-(probabilities * torch.log(probabilities + 1e-12)).sum(dim=-1))
            predictions.append(flat_logits[mask].argmax(dim=-1))
    entropy = torch.cat(entropies)
    prediction = torch.cat(predictions)
    counts = torch.bincount(prediction, minlength=CONTENT_SIZE)
    return {
        "mean_prediction_entropy": float(entropy.mean().item()),
        "uniform_entropy": float(math.log(CONTENT_SIZE)),
        "unique_predicted_classes": int(torch.unique(prediction).numel()),
        "top_predicted_class_share": float(counts.max().item() / prediction.numel()),
        "n_predictions": int(prediction.numel()),
    }


def check_run(run_path: str) -> dict:
    run_dir = resolve_project_path(run_path)
    config = load_yaml(run_dir / "config.resolved.yaml")
    validate_lab3_config(config)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    seed = int(config["experiment"]["seed"])
    train_max = int(config["lab3"]["train_max"])
    task = str(config["lab3"]["task"])
    device = torch.device("cpu")
    model = build_lab3_model(config, seed=seed)
    load_checkpoint(run_dir / "checkpoints" / "last.pt", model, device=device, restore_rng=False)
    model.eval()

    finite_parameters = all(bool(torch.isfinite(p).all().item()) for p in model.parameters())
    parameter_norms = {name: float(p.detach().norm().item()) for name, p in model.named_parameters()}

    manifest = load_dataset_manifest(config)
    splits = {}
    for split in ("val", f"test_{train_max}"):
        if split not in manifest["files"]:
            continue
        batch = load_split(config, split)
        result = evaluate_dataset(model, batch, device=device, batch_size=32)
        stats = prediction_stats(model, batch, device)
        splits[split] = {"loss": result["loss"], "accuracy": result["accuracy"], "count": result["count"], **stats}

    generator = torch.Generator().manual_seed(seed + 999)
    fresh = generate_batch(task, 512, train_max, generator)
    fresh_batch = {
        "tokens": fresh.tokens,
        "targets": fresh.targets,
        "answer_positions": fresh.answer_positions,
        "source_positions": fresh.source_positions,
        "task": fresh.task,
        "length": fresh.length,
    }
    fresh_result = evaluate_dataset(model, fresh_batch, device=device, batch_size=32)
    fresh_stats = prediction_stats(model, fresh_batch, device)
    return {
        "run_dir": relative_path(run_dir),
        "run_id": summary["run_id"],
        "position_mode": model.position_mode,
        "seed": seed,
        "train_max": train_max,
        "num_parameters": int(summary["num_parameters"]),
        "finite_parameters": finite_parameters,
        "parameter_norm_sum": float(sum(parameter_norms.values())),
        "parameter_norms": parameter_norms,
        "splits": splits,
        "fresh_train_distribution": {
            "loss": fresh_result["loss"],
            "accuracy": fresh_result["accuracy"],
            "count": fresh_result["count"],
            **fresh_stats,
        },
        "summary_final_val": {
            "accuracy": summary["final_val_accuracy"],
            "loss": summary["final_val_loss"],
        },
        "generator": generator_checks(task, train_max, seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 3 E1 negative-result realism check")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default="实验结果/实验3/分析/E1_realism_check.json")
    args = parser.parse_args()
    record = {
        "stage": "Lab 3 E1 negative-result realism check",
        "note": "read-only checks: generator-label alignment, checkpoint finiteness, prediction entropy, fresh on-the-fly sample",
        "git": get_git_state(),
        "runs": [check_run(path) for path in args.runs],
    }
    out_path = resolve_project_path(args.out)
    save_json(out_path, record)
    print(json.dumps({"out": str(out_path), "runs": len(record["runs"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
