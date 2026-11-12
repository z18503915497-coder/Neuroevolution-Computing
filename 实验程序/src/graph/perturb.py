# -*- coding: utf-8 -*-
"""Edge perturbations from Lab 5 section 8.3 and formulas (5.9)-(5.11)."""
from __future__ import annotations

import math

import torch

from .stats import canonical_edges, graph_stats


def _generator(seed: int) -> torch.Generator:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    return generator


def _build_undirected(pairs: list[tuple[int, int]]) -> torch.Tensor:
    if not pairs:
        return torch.empty((2, 0), dtype=torch.long)
    pairs = sorted(set((min(int(a), int(b)), max(int(a), int(b))) for a, b in pairs if a != b))
    if not pairs:
        return torch.empty((2, 0), dtype=torch.long)
    src = [a for a, _ in pairs]
    dst = [b for _, b in pairs]
    row = torch.tensor(src + dst, dtype=torch.long)
    col = torch.tensor(dst + src, dtype=torch.long)
    return torch.stack([row, col], dim=0)


def delete_edges(
    edge_index: torch.Tensor,
    p: float,
    seed: int,
    *,
    num_nodes: int,
    y: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Delete each undirected edge independently with probability ``p`` (5.9)."""
    p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    pairs = canonical_edges(edge_index, int(num_nodes))
    num_edges = int(pairs.size(1))
    if num_edges:
        generator = _generator(seed)
        keep = torch.rand(num_edges, generator=generator) >= p
        kept_pairs = [(int(pairs[0, i]), int(pairs[1, i])) for i in range(num_edges) if bool(keep[i])]
    else:
        kept_pairs = []
    new_edge_index = _build_undirected(kept_pairs)
    info = {
        "operation": "delete_edges",
        "p": p,
        "seed": int(seed),
        "num_edges_before": num_edges,
        "num_edges_after": int(new_edge_index.size(1) // 2),
        "expected_isolated": expected_isolated(edge_index, p, num_nodes),
    }
    if y is not None:
        info["stats"] = graph_stats(new_edge_index, int(num_nodes), y)
    return new_edge_index, info


def expected_isolated(edge_index: torch.Tensor, p: float, num_nodes: int) -> float:
    """Formula (5.10): expected number of isolated nodes after independent deletion."""
    from .stats import degrees

    deg = degrees(edge_index, int(num_nodes)).to(torch.float64)
    return float((deg.new_tensor([float(p)]) ** deg).sum().item()) if deg.numel() else 0.0


def add_edges(
    edge_index: torch.Tensor,
    p: float,
    seed: int,
    *,
    num_nodes: int,
    y: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Add ``floor(p * |E|)`` random non-edges without self-loops (section 8.3.2)."""
    p = float(p)
    if p < 0:
        raise ValueError("p must be non-negative")
    pairs = canonical_edges(edge_index, int(num_nodes))
    existing = [(int(pairs[0, i]), int(pairs[1, i])) for i in range(int(pairs.size(1)))]
    existing_set = set(existing)
    target = int(math.floor(p * len(existing)))
    max_possible = int(num_nodes) * (int(num_nodes) - 1) // 2
    target = min(target, max_possible - len(existing_set))
    generator = _generator(seed)
    added: list[tuple[int, int]] = []
    attempts = 0
    max_attempts = max(1000, target * 100)
    while len(added) < target and attempts < max_attempts:
        attempts += 1
        draw = torch.randint(0, int(num_nodes), (2,), generator=generator).tolist()
        a, b = int(draw[0]), int(draw[1])
        if a == b:
            continue
        key = (min(a, b), max(a, b))
        if key in existing_set:
            continue
        existing_set.add(key)
        added.append(key)
    info = {
        "operation": "add_edges",
        "p": p,
        "seed": int(seed),
        "num_edges_before": len(existing),
        "num_edges_requested": target,
        "num_edges_added": len(added),
        "num_edges_after": len(existing) + len(added),
        "attempts": attempts,
    }
    new_edge_index = _build_undirected(existing + added)
    if y is not None:
        info["stats"] = graph_stats(new_edge_index, int(num_nodes), y)
    return new_edge_index, info
