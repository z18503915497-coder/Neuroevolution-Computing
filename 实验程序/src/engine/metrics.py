from __future__ import annotations

import time

import torch
from torch import nn
from torch.utils.data import DataLoader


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
) -> tuple[dict, int]:
    model.train()
    total_loss = 0.0
    correct = 0
    count = 0
    start = time.perf_counter()
    for batch_index, (inputs, targets) in enumerate(loader, start=1):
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
        if log_every and batch_index % log_every == 0:
            print(
                f"  step {global_step} loss={loss.item():.4f} "
                f"acc={correct / max(1, count):.4f}",
                flush=True,
            )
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
