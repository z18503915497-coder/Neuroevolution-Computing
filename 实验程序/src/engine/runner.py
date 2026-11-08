from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from torch import nn

from ..config import config_hash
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
from .checkpoint import load_checkpoint, save_checkpoint
from .manifest import (
    build_exp_id,
    build_manifest,
    create_run_dir,
    write_environment,
    write_git_artifacts,
    write_manifest,
    write_resolved_config,
)
from .metrics import evaluate_model, train_one_epoch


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
) -> dict:
    seed = int(config["experiment"]["seed"])
    deterministic = bool(config["experiment"].get("deterministic", True))
    strict = bool(config["experiment"].get("deterministic_strict", False))
    num_threads = config["experiment"].get("num_threads")
    seed_everything(seed, deterministic=deterministic, strict=strict, num_threads=num_threads)
    device = resolve_device(config["experiment"].get("device", "auto"))

    datasets, data_info = load_datasets(config)
    loaders = build_loaders(config, datasets)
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
    data_fingerprint = data_info["data_fingerprint"]
    exp_id = build_exp_id(cfg_hash, data_fingerprint, seed, git_state)
    runs_root = resolve_project_path(
        normalize_output_root(config["experiment"].get("output_root", "实验结果/实验0"))
    )
    run_id, run_dir = create_run_dir(runs_root, exp_id)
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
        resume_from=relative_path(resolve_run_path(resume)) if resume else None,
        run_dir=run_dir,
    )
    manifest["config_path"] = config_path
    manifest["overrides"] = overrides or []
    write_manifest(run_dir, manifest)
    write_environment(run_dir, device)
    write_git_artifacts(run_dir, git_state)

    metrics_path = run_dir / "metrics.jsonl"
    start_epoch = 1
    global_step = 0
    best_val_accuracy = -1.0
    best_val_loss = None
    best_epoch = 0
    checkpoint_path = run_dir / "checkpoints" / "last.pt"
    best_path = run_dir / "checkpoints" / "best.pt"

    if resume:
        resume_path = resolve_run_path(resume)
        payload = load_checkpoint(
            resume_path, model, optimizer, scheduler, device=device, scaler=scaler
        )
        start_epoch = int(payload.get("epoch", 0)) + 1
        global_step = int(payload.get("global_step", 0))
        best_val_accuracy = float(payload.get("best_val_accuracy", -1.0))
        best_val_loss = payload.get("best_val_loss")
        best_epoch = int(payload.get("best_epoch", 0))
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
    records: list[dict] = []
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

        improved = val_metrics["accuracy"] > best_val_accuracy
        if improved:
            best_val_accuracy = float(val_metrics["accuracy"])
            best_val_loss = float(val_metrics["loss"])
            best_epoch = int(epoch)
        extra = {
            "best_val_accuracy": best_val_accuracy,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "config_hash": cfg_hash,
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

    if best_path.is_file():
        load_checkpoint(best_path, model, device=device, restore_rng=False)
    test_metrics = evaluate_model(model, loaders["test"], device, criterion)
    if records:
        final_val = {
            "loss": records[-1]["val_loss"],
            "accuracy": records[-1]["val_accuracy"],
        }
    else:
        final_val = evaluate_model(model, loaders["val"], device, criterion)
    total_time = time.perf_counter() - total_start
    summary = {
        "status": "completed",
        "run_id": run_id,
        "exp_id": exp_id,
        "profile": config.get("profile", {}),
        "seed": seed,
        "epochs_requested": epochs,
        "epochs_completed": len(records),
        "start_epoch": start_epoch,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "best_val_loss": best_val_loss,
        "final_val_accuracy": float(final_val["accuracy"]),
        "final_val_loss": float(final_val["loss"]),
        "test_accuracy": float(test_metrics["accuracy"]),
        "test_loss": float(test_metrics["loss"]),
        "num_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "train_time_sec": float(total_time),
        "data": data_info,
        "config_hash": cfg_hash,
        "git": {"commit": git_state.get("commit"), "dirty": bool(git_state.get("dirty"))},
        "run_dir": relative_path(run_dir),
        "summary_path": relative_path(run_dir / "summary.json"),
    }
    save_json(run_dir / "summary.json", summary)
    _save_loss_plot(run_dir / "plots" / "loss_curve.png", records)
    print(json.dumps({"run_id": run_id, "run_dir": str(run_dir), "summary": summary}, ensure_ascii=False), flush=True)
    return summary
