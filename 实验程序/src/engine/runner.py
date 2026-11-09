from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from torch import nn

from ..config import config_hash, experiment_conditions_hash
from ..data.cifar10 import build_loaders, load_datasets
from ..models import build_model
from ..utils import (
    append_jsonl,
    get_git_state,
    iso_now,
    normalize_output_root,
    relative_path,
    resolve_device,
    resolve_project_path,
    resolve_run_path,
    save_json,
    seed_everything,
)
from .checkpoint import inherit_best_checkpoint, load_checkpoint, save_checkpoint
from .manifest import (
    build_exp_id,
    build_manifest,
    create_run_dir,
    write_environment,
    write_git_artifacts,
    write_manifest,
    write_resolved_config,
)
from .metrics import evaluate_model, test_summary_fields, train_one_epoch


def _build_optimizer(config: dict, model: nn.Module) -> torch.optim.Optimizer:
    opt_cfg = config["optimizer"]
    name = str(opt_cfg["name"]).lower()
    kwargs = {
        "lr": float(opt_cfg["lr"]),
        "weight_decay": float(opt_cfg.get("weight_decay", 0.0)),
    }
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), **kwargs)
    if name == "sgd":
        kwargs["momentum"] = float(opt_cfg.get("momentum", 0.9))
        return torch.optim.SGD(model.parameters(), **kwargs)
    raise ValueError(f"unknown optimizer: {opt_cfg['name']}")


def _build_scheduler(config: dict, optimizer: torch.optim.Optimizer):
    sched_cfg = config["scheduler"]
    name = str(sched_cfg["name"]).lower()
    epochs = int(config["train"]["epochs"])
    warmup = int(sched_cfg.get("warmup_epochs", 0))
    if name == "cosine":
        if warmup > 0 and epochs > warmup:
            warm = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.1, total_iters=warmup
            )
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs - warmup)
            )
            return torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warm, cosine], milestones=[warmup]
            )
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs)
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(sched_cfg.get("step_size", 3)),
            gamma=float(sched_cfg.get("gamma", 0.1)),
        )
    raise ValueError(f"unknown scheduler: {sched_cfg['name']}")


def _save_loss_plot(path: Path, records: list[dict]) -> None:
    if not records:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [r["epoch"] for r in records]
    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, [r["train_loss"] for r in records], label="train")
    plt.plot(epochs, [r["val_loss"] for r in records], label="val")
    plt.xlabel("epoch")
    plt.ylabel("cross-entropy loss")
    plt.legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=120)
    plt.close()


def run_training(
    config: dict,
    *,
    config_path: str | None = None,
    overrides: list[str] | None = None,
    resume: str | None = None,
    resume_model_only: str | None = None,
    start_epoch_override: int | None = None,
    start_global_step_override: int | None = None,
    stop_after_epoch: int | None = None,
) -> dict:
    seed = int(config["experiment"]["seed"])
    deterministic = bool(config["experiment"].get("deterministic", True))
    strict = bool(config["experiment"].get("deterministic_strict", False))
    num_threads = config["experiment"].get("num_threads")
    seed_everything(seed, deterministic=deterministic, strict=strict, num_threads=num_threads)
    device = resolve_device(config["experiment"].get("device", "auto"))
    evaluate_test = bool(config["train"].get("evaluate_test", False))

    datasets, data_info = load_datasets(config, include_test=evaluate_test)
    loaders = build_loaders(config, datasets, include_test=evaluate_test)
    model = build_model(config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = _build_optimizer(config, model)
    scheduler = _build_scheduler(config, optimizer)
    amp = bool(config["train"].get("amp", False))
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True)
        if amp and device.type == "cuda"
        else None
    )

    git_state = get_git_state()
    cfg_hash = config_hash(config)
    condition_hash = experiment_conditions_hash(config)
    data_fingerprint = data_info["data_fingerprint"]
    exp_id = build_exp_id(condition_hash, data_fingerprint, seed, git_state)
    runs_root = resolve_project_path(
        normalize_output_root(config["experiment"].get("output_root", "实验结果/实验0"))
    )
    run_id, run_dir = create_run_dir(runs_root, exp_id)
    best_source = "current_run"
    best_source_run_id = run_id
    write_resolved_config(run_dir, config)
    manifest = build_manifest(
        run_id=run_id,
        exp_id=exp_id,
        config=config,
        config_hash=cfg_hash,
        git_state=git_state,
        data_info=data_info,
        seed=seed,
        device=device,
        num_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        resume_from=(
            relative_path(resolve_run_path(resume))
            if resume
            else relative_path(resolve_run_path(resume_model_only))
            if resume_model_only
            else None
        ),
        run_dir=run_dir,
        condition_hash=condition_hash,
    )
    manifest["config_path"] = config_path
    manifest["overrides"] = overrides or []
    manifest["execution"] = {
        "stop_after_epoch": stop_after_epoch,
        "resume_model_only": bool(resume_model_only),
        "start_epoch_override": start_epoch_override,
        "start_global_step_override": start_global_step_override,
    }
    write_manifest(run_dir, manifest)
    write_environment(run_dir, device)
    write_git_artifacts(run_dir, git_state)

    metrics_path = run_dir / "metrics.jsonl"
    start_epoch = 1
    global_step = 0
    best_val_accuracy = -1.0
    best_val_loss = None
    best_epoch = 0
    best_global_step = 0
    last_epoch = 0
    last_global_step = 0
    last_val_loss = None
    last_val_accuracy = None
    checkpoint_path = run_dir / "checkpoints" / "last.pt"
    best_path = run_dir / "checkpoints" / "best.pt"

    if resume and resume_model_only:
        raise ValueError("resume and resume_model_only are mutually exclusive")
    if resume_model_only:
        if start_epoch_override is None or start_global_step_override is None:
            raise ValueError(
                "resume_model_only requires --start-epoch and --start-global-step"
            )
        resume_path = resolve_run_path(resume_model_only)
        payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        if "model" not in payload:
            raise ValueError("model-only checkpoint must contain 'model'")
        model.load_state_dict(payload["model"])
        start_epoch = int(start_epoch_override)
        global_step = int(start_global_step_override)
        last_epoch = start_epoch - 1
        last_global_step = global_step
        append_jsonl(
            metrics_path,
            {
                "type": "resume_model_only",
                "timestamp": iso_now(),
                "resume_from": relative_path(resume_path),
                "epoch": last_epoch,
                "global_step": global_step,
                "omitted_state": [
                    "optimizer",
                    "scheduler",
                    "python_rng",
                    "numpy_rng",
                    "torch_rng",
                    "data_generator_state",
                ],
            },
        )
    elif resume:
        resume_path = resolve_run_path(resume)
        payload = load_checkpoint(
            resume_path, model, optimizer, scheduler, device=device, scaler=scaler
        )
        start_epoch = int(payload.get("epoch", 0)) + 1
        global_step = int(payload.get("global_step", 0))
        last_epoch = int(payload.get("epoch", 0))
        last_global_step = int(payload.get("global_step", 0))
        last_val_loss = payload.get("last_val_loss")
        last_val_accuracy = payload.get("last_val_accuracy")
        best_info = inherit_best_checkpoint(resume_path, run_dir, payload)
        best_val_accuracy = (
            float(best_info["val_accuracy"]) if best_info["val_accuracy"] is not None else -1.0
        )
        best_val_loss = best_info["val_loss"]
        best_epoch = int(best_info["epoch"] or 0)
        best_global_step = int(best_info["global_step"] or 0)
        best_source = best_info["source"]
        best_source_run_id = best_info["source_run_id"]
        if payload.get("data_generator_state") is not None:
            loaders["train_generator"].set_state(payload["data_generator_state"])
        append_jsonl(
            metrics_path,
            {
                "type": "resume",
                "timestamp": iso_now(),
                "resume_from": relative_path(resume_path),
                "epoch": start_epoch - 1,
                "global_step": global_step,
            },
        )

    epochs = int(config["train"]["epochs"])
    if resume_model_only and not (2 <= start_epoch <= epochs):
        raise ValueError(
            f"resume_model_only start_epoch must be in [2, {epochs}], got {start_epoch}"
        )
    if resume_model_only and int(global_step) < 0:
        raise ValueError("resume_model_only start_global_step must be non-negative")
    if stop_after_epoch is not None and not (start_epoch <= stop_after_epoch < epochs):
        raise ValueError(
            f"stop_after_epoch must be in [{start_epoch}, {epochs - 1}], got {stop_after_epoch}"
        )
    stopped = False
    records: list[dict] = []
    steps_path = run_dir / "train_steps.jsonl"
    first_batch_path = run_dir / "first_batch.json"
    total_start = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.perf_counter()
        train_metrics, global_step = train_one_epoch(
            model,
            loaders["train"],
            optimizer,
            criterion,
            device,
            global_step=global_step,
            amp=amp,
            scaler=scaler,
            log_every=int(config["train"].get("log_every", 0)),
            epoch=epoch,
            step_log_path=steps_path,
            batch_checksum_path=first_batch_path,
        )
        val_metrics = evaluate_model(model, loaders["val"], device, criterion)
        lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        epoch_time = time.perf_counter() - epoch_start
        record = {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "train_loss": float(train_metrics["loss"]),
            "train_accuracy": float(train_metrics["accuracy"]),
            "val_loss": float(val_metrics["loss"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "lr": lr,
            "epoch_time_sec": float(epoch_time),
            "timestamp": iso_now(),
        }
        append_jsonl(metrics_path, record)
        records.append(record)
        last_epoch = int(epoch)
        last_global_step = int(global_step)
        last_val_loss = float(val_metrics["loss"])
        last_val_accuracy = float(val_metrics["accuracy"])

        improved = val_metrics["accuracy"] > best_val_accuracy
        if improved:
            best_val_accuracy = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_epoch = int(epoch)
            best_global_step = int(global_step)
            best_source = "current_run"
            best_source_run_id = run_id
        extra = {
            "best_val_accuracy": best_val_accuracy,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "best_global_step": best_global_step,
            "last_val_loss": last_val_loss,
            "last_val_accuracy": last_val_accuracy,
            "config_hash": cfg_hash,
            "condition_hash": condition_hash,
            "exp_id": exp_id,
            "run_id": run_id,
            "data_generator_state": loaders["train_generator"].get_state(),
        }
        save_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            scheduler,
            epoch,
            global_step,
            extra=extra,
            scaler=scaler,
        )
        if improved:
            save_checkpoint(
                best_path,
                model,
                optimizer,
                scheduler,
                epoch,
                global_step,
                extra=extra,
                scaler=scaler,
            )
        print(
            f"epoch {epoch}/{epochs} train_loss={train_metrics['loss']:.4f} "
            f"train_acc={train_metrics['accuracy']:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} lr={lr:.6g} time={epoch_time:.1f}s",
            flush=True,
        )
        if stop_after_epoch is not None and epoch >= stop_after_epoch:
            stopped = True
            break

    if evaluate_test:
        if best_path.is_file():
            load_checkpoint(best_path, model, device=device, restore_rng=False)
        test_metrics = evaluate_model(model, loaders["test"], device, criterion)
    else:
        test_metrics = None
    test_fields = test_summary_fields(evaluate_test, test_metrics)

    if records:
        final_val = {
            "loss": records[-1]["val_loss"],
            "accuracy": records[-1]["val_accuracy"],
        }
    else:
        final_val = evaluate_model(model, loaders["val"], device, criterion)
        last_val_loss = float(final_val["loss"])
        last_val_accuracy = float(final_val["accuracy"])
    total_time = time.perf_counter() - total_start

    checkpoints = {
        "best": {
            "path": "checkpoints/best.pt" if best_path.is_file() else None,
            "epoch": best_epoch,
            "global_step": best_global_step,
            "val_loss": best_val_loss,
            "val_accuracy": best_val_accuracy,
            "source": best_source,
            "source_run_id": best_source_run_id,
        },
        "last": {
            "path": "checkpoints/last.pt" if checkpoint_path.is_file() else None,
            "epoch": last_epoch,
            "global_step": last_global_step,
            "val_loss": last_val_loss,
            "val_accuracy": last_val_accuracy,
        },
    }
    summary = {
        "status": "stopped" if stopped else "completed",
        "stop_after_epoch": stop_after_epoch,
        "stopped_after_epoch": last_epoch if stopped else None,
        "run_id": run_id,
        "exp_id": exp_id,
        "profile": config.get("profile", {}),
        "seed": seed,
        "epochs_requested": epochs,
        "epochs_completed": last_epoch,
        "epochs_completed_this_run": len(records),
        "epochs_completed_total": last_epoch,
        "start_epoch": start_epoch,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "best_val_loss": best_val_loss,
        "final_val_accuracy": float(final_val["accuracy"]),
        "final_val_loss": float(final_val["loss"]),
        "checkpoints": checkpoints,
        **test_fields,
        "test_checkpoint": "checkpoints/best.pt" if evaluate_test and best_path.is_file() else None,
        "test_checkpoint_epoch": best_epoch if evaluate_test and best_path.is_file() else None,
        "test_checkpoint_global_step": best_global_step if evaluate_test and best_path.is_file() else None,
        "num_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "train_time_sec": float(total_time),
        "data": data_info,
        "config_hash": cfg_hash,
        "condition_hash": condition_hash,
        "git": {
            "commit": git_state.get("commit"),
            "dirty": bool(git_state.get("dirty")),
            "code_fingerprint": git_state.get("code_fingerprint"),
        },
        "run_dir": relative_path(run_dir),
        "summary_path": relative_path(run_dir / "summary.json"),
        "evidence": {
            "train_steps": relative_path(steps_path),
            "first_batch": relative_path(first_batch_path),
        },
    }
    save_json(run_dir / "summary.json", summary)
    _save_loss_plot(run_dir / "plots" / "loss_curve.png", records)
    print(json.dumps({"run_id": run_id, "run_dir": str(run_dir), "summary": summary}, ensure_ascii=False), flush=True)
    return summary
