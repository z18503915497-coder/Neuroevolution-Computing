from __future__ import annotations

import random
import shutil
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    global_step: int,
    extra: dict | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "scaler": scaler.state_dict() if scaler is not None and scaler.is_enabled() else None,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return payload


def _checkpoint_metric(payload: dict, names: list[str]):
    for name in names:
        if payload.get(name) is not None:
            return payload[name]
    return None


def inherit_best_checkpoint(
    resume_path: str | Path,
    run_dir: str | Path,
    resume_payload: dict,
) -> dict:
    """Copy the best available historical checkpoint into the new run.

    The historical best model is preferred over the resume checkpoint. If no
    best checkpoint exists, the resume checkpoint itself becomes the available
    best model, and its metrics are used; metrics are never inherited without a
    corresponding model file.
    """
    resume_path = Path(resume_path)
    run_dir = Path(run_dir)
    best_path = run_dir / "checkpoints" / "best.pt"
    best_path.parent.mkdir(parents=True, exist_ok=True)

    if resume_path.parent.name == "checkpoints":
        resume_run_dir = resume_path.parent.parent
    else:
        resume_run_dir = resume_path.parent
    historical_best = resume_run_dir / "checkpoints" / "best.pt"

    if historical_best.is_file():
        source = historical_best
        source_kind = "inherited_best"
    elif resume_path.name == "best.pt":
        source = resume_path
        source_kind = "resume_best"
    else:
        source = resume_path
        source_kind = "resume_checkpoint"

    shutil.copy2(source, best_path)
    source_payload = torch.load(source, map_location="cpu", weights_only=False)
    if source_kind == "resume_checkpoint":
        metric_names = ["last_val_accuracy", "best_val_accuracy"]
        loss_names = ["last_val_loss", "best_val_loss"]
    else:
        metric_names = ["best_val_accuracy", "last_val_accuracy"]
        loss_names = ["best_val_loss", "last_val_loss"]

    val_accuracy = _checkpoint_metric(source_payload, metric_names)
    val_loss = _checkpoint_metric(source_payload, loss_names)
    epoch = _checkpoint_metric(source_payload, ["best_epoch", "epoch"])
    global_step = _checkpoint_metric(source_payload, ["best_global_step", "global_step"])

    return {
        "path": "checkpoints/best.pt",
        "epoch": int(epoch) if epoch is not None else None,
        "global_step": int(global_step) if global_step is not None else None,
        "val_loss": float(val_loss) if val_loss is not None else None,
        "val_accuracy": float(val_accuracy) if val_accuracy is not None else None,
        "source": source_kind,
        "source_run_id": resume_run_dir.name,
    }


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler=None,
    device: torch.device | str = "cpu",
    restore_rng: bool = True,
    scaler: torch.amp.GradScaler | None = None,
) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    if restore_rng:
        if "python_rng" in payload:
            random.setstate(payload["python_rng"])
        if "numpy_rng" in payload:
            np.random.set_state(payload["numpy_rng"])
        if "torch_rng" in payload:
            torch.set_rng_state(payload["torch_rng"])
        if torch.cuda.is_available() and payload.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(payload["cuda_rng"])
    return payload
