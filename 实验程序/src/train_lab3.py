# -*- coding: utf-8 -*-
"""Train a Lab 3 sequence model with an explicit RUN_ID and resumable checkpoints."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import config_hash, experiment_conditions_hash
from .engine.checkpoint import load_checkpoint, save_checkpoint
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
    evaluate_dataset,
    load_dataset_manifest,
    load_lab3_config,
    load_split,
)
from .utils import (
    append_jsonl,
    get_git_state,
    load_json,
    relative_path,
    resolve_project_path,
    save_json,
    seed_everything,
    sha256_json,
)


def _indices_by_length(lengths: torch.LongTensor) -> dict[int, torch.LongTensor]:
    result: dict[int, torch.LongTensor] = {}
    for length in sorted(int(x) for x in torch.unique(lengths).tolist()):
        result[length] = torch.nonzero(lengths == length, as_tuple=False).flatten()
    return result


def _resolve_checkpoint(path: str) -> tuple[Path, Path | None]:
    candidate = resolve_project_path(path)
    if candidate.is_dir():
        checkpoint = candidate / "checkpoints" / "last.pt"
        return checkpoint, candidate
    return candidate, candidate.parent.parent if candidate.parent.name == "checkpoints" else candidate.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 3 training run")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--stop-after-step", type=int, default=None)
    args = parser.parse_args()

    config = load_lab3_config(args.config, args.set)
    seed = int(config["experiment"]["seed"])
    seed_everything(
        seed,
        deterministic=bool(config["experiment"].get("deterministic", True)),
        strict=bool(config["experiment"].get("deterministic_strict", False)),
        num_threads=config["experiment"].get("num_threads"),
    )
    device = torch.device(config["experiment"].get("device", "cpu"))

    manifest = load_dataset_manifest(config)
    train_name = f"train_s{seed}"
    train = load_split(config, train_name)
    val = load_split(config, "val")
    tokens = train["tokens"]
    targets = train["targets"]
    lengths = train["lengths"]
    by_length = _indices_by_length(lengths)
    length_values = sorted(by_length)
    batch_size = int(config["train"]["batch_size"])
    steps_target = int(config["train"]["steps"])
    eval_batch_size = int(config["train"].get("eval_batch_size", 32))

    model = build_lab3_model(config, seed=seed)
    model.to(device)
    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["optimizer"]["lr"]),
        weight_decay=float(config["optimizer"].get("weight_decay", 0.01)),
    )
    scheduler_name = str(config.get("scheduler", {}).get("name", "constant")).lower()
    if scheduler_name in {"warmup_constant", "constant_warmup"}:
        warmup_steps = max(1, int(config.get("scheduler", {}).get("warmup_steps", 100)))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            return 1.0

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    elif scheduler_name == "cosine":
        warmup_fraction = float(config.get("scheduler", {}).get("warmup_fraction", 0.05))

        def lr_lambda(step: int) -> float:
            warmup = max(1, int(warmup_fraction * steps_target))
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1, steps_target - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)

    start_step = 0
    data_generator = torch.Generator()
    data_generator.manual_seed(seed + 12345)
    resume_from = None
    if args.resume_from:
        checkpoint_path, source_run_dir = _resolve_checkpoint(args.resume_from)
        payload = load_checkpoint(checkpoint_path, model, optimizer, scheduler, device=device, restore_rng=True)
        start_step = int(payload.get("step", 0))
        if payload.get("data_generator_state") is not None:
            data_generator.set_state(payload["data_generator_state"])
        resume_from = relative_path(source_run_dir) if source_run_dir is not None else str(checkpoint_path)

    cfg_hash = config_hash(config)
    condition_hash = experiment_conditions_hash(config)
    data_info = build_data_info(config, manifest)
    git_state = get_git_state()
    exp_id = build_exp_id(condition_hash, data_info["data_fingerprint"], seed, git_state)
    runs_root = resolve_project_path(config["experiment"]["output_root"])
    run_id, run_dir = create_run_dir(runs_root, exp_id)
    write_resolved_config(run_dir, config)
    manifest_record = build_manifest(
        run_id=run_id,
        exp_id=exp_id,
        config=config,
        config_hash=cfg_hash,
        git_state=git_state,
        data_info=data_info,
        seed=seed,
        device=device,
        num_parameters=num_parameters,
        resume_from=resume_from,
        run_dir=run_dir,
        condition_hash=condition_hash,
    )
    manifest_record["lab3"] = {
        "task": config["lab3"]["task"],
        "train_max": int(config["lab3"]["train_max"]),
        "position": model.position.describe(),
        "attention_backend": model.attention_backend,
        "model": model.describe(),
        "steps_target": steps_target,
        "batch_size": batch_size,
        "lr": float(config["optimizer"]["lr"]),
        "weight_decay": float(config["optimizer"].get("weight_decay", 0.01)),
        "start_step": start_step,
        "resume_from": resume_from,
        "train_file": train_name,
    }
    write_manifest(run_dir, manifest_record)
    write_environment(run_dir, device)
    write_git_artifacts(run_dir, git_state)

    steps_path = run_dir / "train_steps.jsonl"
    metrics_path = run_dir / "metrics.jsonl"
    log_every = int(config["train"].get("log_every_steps", 100))
    checkpoint_every = int(config["train"].get("checkpoint_every_steps", 500))
    stop_at = steps_target if args.stop_after_step is None else min(steps_target, start_step + int(args.stop_after_step))
    model.train()
    start_time = time.perf_counter()
    running_loss = 0.0
    running_correct = 0
    running_count = 0
    interval_loss = 0.0
    interval_correct = 0
    interval_count = 0
    last_metrics = None
    for step in range(start_step, stop_at):
        length = length_values[int(torch.randint(0, len(length_values), (1,), generator=data_generator).item())]
        pool = by_length[length]
        take = min(batch_size, len(pool))
        order = torch.randperm(len(pool), generator=data_generator)[:take]
        batch_indices = pool[order]
        x = tokens[batch_indices, :length].to(device)
        y = targets[batch_indices, :length].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        flat_logits = logits.reshape(-1, logits.shape[-1])
        flat_targets = y.reshape(-1)
        mask = flat_targets != -100
        loss = F.cross_entropy(flat_logits[mask], flat_targets[mask])
        loss.backward()
        optimizer.step()
        scheduler.step()
        step_number = step + 1
        loss_value = float(loss.item())
        if not math.isfinite(loss_value):
            raise RuntimeError(f"non-finite training loss at step {step_number}")
        correct = int((flat_logits[mask].argmax(-1) == flat_targets[mask]).sum().item())
        count = int(mask.sum().item())
        running_loss += loss_value * count
        running_correct += correct
        running_count += count
        interval_loss += loss_value * count
        interval_correct += correct
        interval_count += count
        append_jsonl(
            steps_path,
            {
                "step": step_number,
                "length": int(length),
                "loss": loss_value,
                "lr": float(optimizer.param_groups[0]["lr"]),
            },
        )
        if log_every > 0 and step_number % log_every == 0:
            record = {
                "step": step_number,
                "length": int(length),
                "train_loss": interval_loss / max(1, interval_count),
                "train_accuracy": interval_correct / max(1, interval_count),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            append_jsonl(metrics_path, record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            interval_loss = 0.0
            interval_correct = 0
            interval_count = 0
        if checkpoint_every > 0 and step_number % checkpoint_every == 0:
            save_checkpoint(
                run_dir / "checkpoints" / "last.pt",
                model,
                optimizer,
                scheduler,
                epoch=0,
                global_step=step_number,
                extra={
                    "step": step_number,
                    "run_id": run_id,
                    "config_hash": cfg_hash,
                    "condition_hash": condition_hash,
                    "seed": seed,
                    "task": config["lab3"]["task"],
                    "position_mode": model.position_mode,
                    "attention_backend": model.attention_backend,
                    "data_generator_state": data_generator.get_state(),
                },
            )

    train_time = time.perf_counter() - start_time
    val_result = evaluate_dataset(model, val, device=device, batch_size=eval_batch_size)
    final_metrics = {
        "step": stop_at,
        "train_loss": running_loss / max(1, running_count),
        "train_accuracy": running_correct / max(1, running_count),
        "val_loss": val_result["loss"],
        "val_accuracy": val_result["accuracy"],
        "val_count": val_result["count"],
    }
    append_jsonl(metrics_path, final_metrics)
    save_checkpoint(
        run_dir / "checkpoints" / "last.pt",
        model,
        optimizer,
        scheduler,
        epoch=0,
        global_step=stop_at,
        extra={
            "step": stop_at,
            "run_id": run_id,
            "config_hash": cfg_hash,
            "condition_hash": condition_hash,
            "seed": seed,
            "task": config["lab3"]["task"],
            "position_mode": model.position_mode,
            "attention_backend": model.attention_backend,
            "data_generator_state": data_generator.get_state(),
            "val_accuracy": val_result["accuracy"],
            "val_loss": val_result["loss"],
        },
    )
    status = "completed" if stop_at >= steps_target else "stopped"
    summary = {
        "status": status,
        "kind": "lab3_train",
        "run_id": run_id,
        "exp_id": exp_id,
        "profile": config.get("profile", {}),
        "seed": seed,
        "task": config["lab3"]["task"],
        "train_max": int(config["lab3"]["train_max"]),
        "model": model.describe(),
        "position_mode": model.position_mode,
        "position_rule": model.position_rule,
        "attention_backend": model.attention_backend,
        "num_parameters": int(num_parameters),
        "steps": int(steps_target),
        "steps_completed": int(stop_at - start_step),
        "start_step": int(start_step),
        "stop_step": int(stop_at),
        "batch_size": int(batch_size),
        "lr": float(config["optimizer"]["lr"]),
        "weight_decay": float(config["optimizer"].get("weight_decay", 0.01)),
        "scheduler": str(config.get("scheduler", {}).get("name", "constant")),
        "train_loss": final_metrics["train_loss"],
        "train_accuracy": final_metrics["train_accuracy"],
        "final_val_accuracy": val_result["accuracy"],
        "final_val_loss": val_result["loss"],
        "val_count": val_result["count"],
        "train_time_sec": float(train_time),
        "data": data_info,
        "git": {
            "commit": git_state.get("commit"),
            "dirty": bool(git_state.get("dirty")),
            "code_fingerprint": git_state.get("code_fingerprint"),
        },
        "config_hash": cfg_hash,
        "condition_hash": condition_hash,
        "resume_from": resume_from,
        "run_dir": relative_path(run_dir),
        "checkpoints": {"last": "checkpoints/last.pt"},
        "evidence": {
            "metrics": relative_path(metrics_path),
            "train_steps": relative_path(steps_path),
        },
    }
    save_json(run_dir / "summary.json", summary)
    print(json.dumps({"run_id": run_id, "summary": summary}, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
