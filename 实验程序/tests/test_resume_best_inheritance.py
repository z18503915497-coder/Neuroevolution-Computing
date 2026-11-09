from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.engine.checkpoint import inherit_best_checkpoint, load_checkpoint, save_checkpoint
from src.engine.metrics import evaluate_model


def test_resume_below_historical_best_inherits_best_model(tmp_path: Path):
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    y = torch.tensor([0, 1, 0, 1])
    dataset = TensorDataset(x, y)
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    criterion = nn.CrossEntropyLoss()

    best_model = nn.Linear(2, 2)
    with torch.no_grad():
        best_model.weight.copy_(torch.eye(2))
        best_model.bias.zero_()
    last_model = nn.Linear(2, 2)
    with torch.no_grad():
        last_model.weight.copy_(torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
        last_model.bias.zero_()

    best_metrics = evaluate_model(best_model, loader, torch.device("cpu"), criterion)
    last_metrics = evaluate_model(last_model, loader, torch.device("cpu"), criterion)
    assert best_metrics["accuracy"] > last_metrics["accuracy"]

    old_run = tmp_path / "历史运行"
    old_checkpoints = old_run / "checkpoints"
    best_path = old_checkpoints / "best.pt"
    last_path = old_checkpoints / "last.pt"
    optimizer = torch.optim.SGD(best_model.parameters(), lr=0.1)
    save_checkpoint(
        best_path,
        best_model,
        optimizer,
        None,
        epoch=2,
        global_step=8,
        extra={
            "best_val_accuracy": best_metrics["accuracy"],
            "best_val_loss": best_metrics["loss"],
            "best_epoch": 2,
            "best_global_step": 8,
        },
    )
    save_checkpoint(
        last_path,
        last_model,
        optimizer,
        None,
        epoch=3,
        global_step=12,
        extra={
            "best_val_accuracy": best_metrics["accuracy"],
            "best_val_loss": best_metrics["loss"],
            "best_epoch": 2,
            "best_global_step": 8,
            "last_val_accuracy": last_metrics["accuracy"],
            "last_val_loss": last_metrics["loss"],
        },
    )

    new_run = tmp_path / "新运行"
    new_run.mkdir()
    payload = torch.load(last_path, map_location="cpu", weights_only=False)
    inherited = inherit_best_checkpoint(last_path, new_run, payload)

    assert inherited["path"] == "checkpoints/best.pt"
    assert inherited["source"] == "inherited_best"
    assert inherited["source_run_id"] == old_run.name
    assert inherited["val_accuracy"] == best_metrics["accuracy"]
    assert inherited["val_loss"] == best_metrics["loss"]
    assert inherited["epoch"] == 2
    assert inherited["global_step"] == 8
    assert (new_run / "checkpoints" / "best.pt").is_file()

    restored = nn.Linear(2, 2)
    load_checkpoint(new_run / "checkpoints" / "best.pt", restored, device="cpu")
    restored_metrics = evaluate_model(restored, loader, torch.device("cpu"), criterion)
    assert restored_metrics["accuracy"] == best_metrics["accuracy"]
    assert restored_metrics["loss"] == best_metrics["loss"]
    assert restored_metrics["accuracy"] > last_metrics["accuracy"]
