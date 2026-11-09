from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader


def _tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def test_summary_fields(evaluate_test: bool, metrics: dict | None = None) -> dict:
    if not evaluate_test:
        return {
            "test_evaluated": False,
            "test_status": "not_evaluated",
            "test_accuracy": None,
            "test_loss": None,
        }
    if metrics is None:
        raise ValueError("test metrics are required when evaluate_test is true")
    return {
        "test_evaluated": True,
        "test_status": "evaluated",
        "test_accuracy": float(metrics["accuracy"]),
        "test_loss": float(metrics["loss"]),
    }


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    if logits.ndim != 2 or targets.ndim != 1:
        raise ValueError("logits must be (N, C) and targets (N,)")
    return (logits.argmax(dim=1) == targets).float().mean().item()


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> dict:
    criterion = criterion or nn.CrossEntropyLoss()
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = criterion(logits, targets)
            batch = targets.numel()
            total_loss += loss.item() * batch
            correct += (logits.argmax(dim=1) == targets).sum().item()
            count += batch
    if count == 0:
        raise RuntimeError("empty evaluation loader")
    return {
        "loss": total_loss / count,
        "accuracy": correct / count,
        "count": count,
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    global_step: int = 0,
    amp: bool = False,
    scaler: torch.amp.GradScaler | None = None,
    log_every: int = 0,
    epoch: int | None = None,
    step_log_path: str | Path | None = None,
    batch_checksum_path: str | Path | None = None,
) -> tuple[dict, int]:
    model.train()
    total_loss = 0.0
    correct = 0
    count = 0
    start = time.perf_counter()
    step_log = None
    if step_log_path is not None:
        step_log_path = Path(step_log_path)
        step_log_path.parent.mkdir(parents=True, exist_ok=True)
        step_log = step_log_path.open("a", encoding="utf-8")
    checksum_path = Path(batch_checksum_path) if batch_checksum_path is not None else None
    try:
        for batch_index, (inputs, targets) in enumerate(loader, start=1):
            if batch_index == 1 and checksum_path is not None and not checksum_path.exists():
                checksum = {
                    "epoch": int(epoch) if epoch is not None else None,
                    "batch_index": 1,
                    "global_step": int(global_step) + 1,
                    "input_sha256": _tensor_sha256(inputs),
                    "target_sha256": _tensor_sha256(targets),
                    "input_shape": list(inputs.shape),
                    "target_shape": list(targets.shape),
                    "input_dtype": str(inputs.dtype),
                    "target_dtype": str(targets.dtype),
                    "batch_size": int(targets.numel()),
                }
                checksum_path.parent.mkdir(parents=True, exist_ok=True)
                checksum_path.write_text(
                    json.dumps(checksum, ensure_ascii=False) + "\n", encoding="utf-8"
                )
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                logits = model(inputs)
                loss = criterion(logits, targets)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            global_step += 1
            batch = targets.numel()
            total_loss += loss.item() * batch
            correct += (logits.argmax(dim=1) == targets).sum().item()
            count += batch
            if step_log is not None:
                step_log.write(
                    json.dumps(
                        {
                            "epoch": int(epoch) if epoch is not None else None,
                            "batch_index": int(batch_index),
                            "global_step": int(global_step),
                            "loss": float(loss.item()),
                            "lr": float(optimizer.param_groups[0]["lr"]),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            if log_every and batch_index % log_every == 0:
                print(
                    f"  step {global_step} loss={loss.item():.4f} "
                    f"acc={correct / max(1, count):.4f}",
                    flush=True,
                )
    finally:
        if step_log is not None:
            step_log.close()
    if count == 0:
        raise RuntimeError("empty training loader")
    return (
        {
            "loss": total_loss / count,
            "accuracy": correct / count,
            "count": count,
            "batches": len(loader),
            "time_sec": time.perf_counter() - start,
        },
        global_step,
    )
