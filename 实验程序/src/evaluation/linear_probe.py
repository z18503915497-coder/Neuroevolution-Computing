# -*- coding: utf-8 -*-
"""Linear probe on frozen features (Lab 4 equation 4.10)."""
from __future__ import annotations

import copy

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def _accuracy(model: nn.Module, features: torch.Tensor, labels: torch.Tensor, batch_size: int) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            logits = model(features[start : start + batch_size])
            predictions = logits.argmax(dim=-1)
            correct += int((predictions == labels[start : start + batch_size]).sum().item())
            total += int(labels[start : start + batch_size].numel())
    return correct / max(1, total)


def train_linear_probe(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    *,
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 0.1,
    weight_decay_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2),
    seed: int = 0,
    device: torch.device | None = None,
) -> dict:
    device = device or torch.device("cpu")
    train_features = train_features.to(device)
    train_labels = train_labels.to(device)
    val_features = val_features.to(device)
    val_labels = val_labels.to(device)
    test_features = test_features.to(device)
    test_labels = test_labels.to(device)
    num_classes = int(train_labels.max().item()) + 1
    feature_dim = int(train_features.shape[1])
    generator = torch.Generator().manual_seed(int(seed))

    best = None
    for index, weight_decay in enumerate(weight_decay_grid):
        torch.manual_seed(int(seed) + index)
        model = nn.Linear(feature_dim, num_classes).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        dataset = TensorDataset(train_features, train_labels)
        loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=True, generator=generator)
        for _epoch in range(int(epochs)):
            model.train()
            for features, labels in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(features), labels)
                loss.backward()
                optimizer.step()
        val_accuracy = _accuracy(model, val_features, val_labels, batch_size)
        record = {
            "weight_decay": float(weight_decay),
            "val_accuracy": float(val_accuracy),
            "state_dict": copy.deepcopy(model.state_dict()),
        }
        if best is None or record["val_accuracy"] > best["val_accuracy"]:
            best = record
    model = nn.Linear(feature_dim, num_classes).to(device)
    model.load_state_dict(best["state_dict"])
    test_accuracy = _accuracy(model, test_features, test_labels, batch_size)
    return {
        "test_accuracy": float(test_accuracy),
        "val_accuracy": float(best["val_accuracy"]),
        "weight_decay": float(best["weight_decay"]),
        "epochs": int(epochs),
        "lr": float(lr),
        "batch_size": int(batch_size),
        "num_classes": num_classes,
        "feature_dim": feature_dim,
        "state_dict": best["state_dict"],
    }
