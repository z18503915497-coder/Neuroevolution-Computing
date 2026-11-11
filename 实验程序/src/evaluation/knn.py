# -*- coding: utf-8 -*-
"""Cosine kNN classifier on frozen features (Lab 4 equation 4.11)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def knn_accuracy(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    *,
    k: int = 20,
    tau: float = 0.07,
    batch_size: int = 512,
    device: torch.device | None = None,
) -> dict:
    device = device or torch.device("cpu")
    train_features = F.normalize(train_features.to(device), dim=1)
    test_features = F.normalize(test_features.to(device), dim=1)
    train_labels = train_labels.to(device)
    test_labels = test_labels.to(device)
    num_classes = int(train_labels.max().item()) + 1
    correct = 0
    for start in range(0, test_features.shape[0], batch_size):
        query = test_features[start : start + batch_size]
        similarity = query @ train_features.t()
        top = similarity.topk(min(int(k), train_features.shape[0]), dim=1)
        weights = torch.softmax(top.values / float(tau), dim=1)
        neighbor_labels = train_labels[top.indices]
        votes = torch.zeros(query.shape[0], num_classes, device=device)
        votes.scatter_add_(1, neighbor_labels, weights)
        predictions = votes.argmax(dim=1)
        correct += int((predictions == test_labels[start : start + batch_size]).sum().item())
    return {
        "accuracy": correct / max(1, int(test_labels.numel())),
        "k": int(k),
        "tau": float(tau),
        "count": int(test_labels.numel()),
    }
