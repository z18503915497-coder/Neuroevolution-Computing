# -*- coding: utf-8 -*-
"""Oversmoothing diagnostics from Lab 5 section 5.6 and Task 2.

S(H) is formula (5.15) and the normalized Dirichlet energy is (5.16).
The linear probe is trained on train nodes only and evaluated on val nodes.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from ..graph.stats import canonical_edges, degrees


def _as_float64(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to(torch.float64)


def pair_cosine_similarity(
    hidden: torch.Tensor,
    *,
    num_pairs: int = 20000,
    seed: int = 1,
) -> float | None:
    """Formula (5.15): mean cosine similarity over sampled vertex pairs."""
    hidden = _as_float64(hidden)
    num_nodes = int(hidden.size(0))
    if num_nodes < 2:
        return None
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    pairs = torch.randint(0, num_nodes, (int(num_pairs), 2), generator=generator)
    valid = pairs[:, 0] != pairs[:, 1]
    pairs = pairs[valid]
    if pairs.numel() == 0:
        return None
    left = hidden[pairs[:, 0]]
    right = hidden[pairs[:, 1]]
    denominator = left.norm(dim=1) * right.norm(dim=1)
    values = (left * right).sum(dim=1) / denominator.clamp(min=1e-24)
    return float(values.mean().item())


def dirichlet_energy(
    hidden: torch.Tensor,
    edge_index: torch.Tensor,
    num_nodes: int,
) -> float | None:
    """Formula (5.16): normalized Dirichlet energy, in [0, 2] for non-negative inputs."""
    hidden = _as_float64(hidden)
    denominator = float((hidden * hidden).sum().item())
    if denominator <= 0.0:
        return None
    pairs = canonical_edges(edge_index, int(num_nodes))
    if pairs.numel() == 0:
        return 0.0
    degree = degrees(edge_index, int(num_nodes)).to(torch.float64) + 1.0
    scale = degree.pow(-0.5)
    left = hidden[pairs[0]] * scale[pairs[0]].unsqueeze(1)
    right = hidden[pairs[1]] * scale[pairs[1]].unsqueeze(1)
    numerator = float(((left - right) ** 2).sum().item())
    return numerator / denominator


def normalized_adjacency_mm(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Compute ``A_hat X`` with self-loops exactly as in formula (5.4)."""
    num_nodes = int(num_nodes)
    loops = torch.arange(num_nodes, device=x.device, dtype=torch.long)
    self_loops = torch.stack([loops, loops], dim=0)
    edge = torch.cat([edge_index.to(torch.long), self_loops], dim=1) if edge_index.numel() else self_loops
    degree = torch.bincount(edge[0], minlength=num_nodes).to(x.dtype).clamp(min=1.0)
    norm = degree[edge[0]].pow(-0.5) * degree[edge[1]].pow(-0.5)
    output = torch.zeros_like(x)
    output.index_add_(0, edge[0], x[edge[1]] * norm.unsqueeze(1))
    return output


def propagation_series(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    num_nodes: int,
    max_depth: int,
) -> list[torch.Tensor]:
    """Untrained propagation ``H_l = A_hat^l X`` for ``l = 0..max_depth``."""
    series = [x]
    hidden = x
    for _ in range(int(max_depth)):
        hidden = normalized_adjacency_mm(hidden, edge_index, num_nodes)
        series.append(hidden)
    return series


def linear_probe_accuracy(
    hidden: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    *,
    seed: int = 1,
    steps: int = 400,
    lr: float = 0.05,
    weight_decay: float = 1e-4,
) -> float | None:
    """Logistic regression on frozen layer representations (train -> val)."""
    hidden = hidden.detach().to(torch.float64)
    if not bool(torch.isfinite(hidden).all()):
        return None
    train_index = torch.nonzero(train_mask).view(-1)
    val_index = torch.nonzero(val_mask).view(-1)
    if train_index.numel() == 0 or val_index.numel() == 0:
        return None
    mean = hidden[train_index].mean(dim=0, keepdim=True)
    std = hidden[train_index].std(dim=0, keepdim=True).clamp(min=1e-8)
    features = ((hidden - mean) / std).to(torch.float32)
    features = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    num_classes = int(y.max().item()) + 1
    torch.manual_seed(int(seed))
    probe = nn.Linear(int(features.size(1)), num_classes)
    optimizer = torch.optim.Adam(probe.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    x_train = features[train_index]
    y_train = y[train_index].to(torch.long)
    for _ in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        logits = probe(x_train)
        loss = nn.functional.cross_entropy(logits, y_train)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        predictions = probe(features[val_index]).argmax(dim=1)
        accuracy = (predictions == y[val_index]).to(torch.float64).mean().item()
    return float(accuracy)


def smoothing_report(
    representations: list[torch.Tensor],
    edge_index: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    *,
    num_pairs: int = 20000,
    seed: int = 1,
) -> list[dict]:
    """One record per layer with S, E_hat and linear-probe val accuracy."""
    records = []
    for layer, hidden in enumerate(representations):
        records.append(
            {
                "layer": int(layer),
                "S": pair_cosine_similarity(hidden, num_pairs=num_pairs, seed=seed + layer),
                "E_hat": dirichlet_energy(hidden, edge_index, int(hidden.size(0))),
                "probe_val_accuracy": linear_probe_accuracy(
                    hidden, y, train_mask, val_mask, seed=seed + 1000 + layer
                ),
            }
        )
    return records


def normalized_limit(
    edge_index: torch.Tensor,
    x: torch.Tensor,
    num_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Formula (5.14): limit rows ``sqrt(d_i+1) * v`` and the common vector ``v``."""
    num_nodes = int(num_nodes)
    degree = degrees(edge_index, num_nodes).to(torch.float64) + 1.0
    weights = degree.sqrt()
    v = (weights.unsqueeze(1) * x.to(torch.float64).cpu()).sum(dim=0)
    v = v / float(degree.sum().item())
    rows = weights.unsqueeze(1) * v.unsqueeze(0)
    return rows, v


def summarize_smoothing(records: list[dict]) -> dict:
    valid_energy = [r["E_hat"] for r in records if r.get("E_hat") is not None]
    valid_probe = [r["probe_val_accuracy"] for r in records if r.get("probe_val_accuracy") is not None]
    valid_similarity = [r["S"] for r in records if r.get("S") is not None]
    return {
        "num_layers": len(records),
        "E_hat_first": valid_energy[0] if valid_energy else None,
        "E_hat_last": valid_energy[-1] if valid_energy else None,
        "E_hat_monotone_decreasing": _monotone_decreasing(valid_energy),
        "S_first": valid_similarity[0] if valid_similarity else None,
        "S_last": valid_similarity[-1] if valid_similarity else None,
        "probe_first": valid_probe[0] if valid_probe else None,
        "probe_last": valid_probe[-1] if valid_probe else None,
        "probe_best": max(valid_probe) if valid_probe else None,
        "probe_best_layer": (
            int(max(range(len(valid_probe)), key=lambda index: valid_probe[index]))
            if valid_probe
            else None
        ),
    }


def _monotone_decreasing(values: list[float]) -> bool:
    return all(values[index] >= values[index + 1] - 1e-12 for index in range(len(values) - 1))
