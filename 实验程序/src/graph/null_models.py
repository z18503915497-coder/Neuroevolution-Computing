# -*- coding: utf-8 -*-
"""Null models for Lab 5: degree-preserving double swaps and Erdos-Renyi graphs."""
from __future__ import annotations

import math

import torch

from .stats import canonical_edges, graph_stats


def degree_preserving_null(
    edge_index: torch.Tensor,
    Q: int = 10,
    seed: int = 1,
    *,
    num_nodes: int,
    y: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Double edge swaps (5.11), ``Q * |E|`` attempts, degrees preserved exactly."""
    Q = int(Q)
    if Q < 0:
        raise ValueError("Q must be non-negative")
    pairs = canonical_edges(edge_index, int(num_nodes))
    num_edges = int(pairs.size(1))
    if num_edges < 2:
        info = {
            "operation": "degree_preserving_null",
            "Q": Q,
            "seed": int(seed),
            "attempts": 0,
            "successes": 0,
            "success_rate": 0.0,
            "num_edges_before": num_edges,
            "num_edges_after": num_edges,
        }
        if y is not None:
            info["stats"] = graph_stats(edge_index, int(num_nodes), y)
        return edge_index.to(torch.long).clone(), info

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    edge_list = [(int(pairs[0, i]), int(pairs[1, i])) for i in range(num_edges)]
    edge_set = set(edge_list)
    attempts = max(0, Q * num_edges)
    successes = 0

    for _ in range(attempts):
        draw = torch.randint(0, num_edges, (2,), generator=generator).tolist()
        first, second = int(draw[0]), int(draw[1])
        if first == second:
            continue
        a, b = edge_list[first]
        c, d = edge_list[second]
        if bool(torch.rand(1, generator=generator).item() < 0.5):
            c, d = d, c
        new_first = (min(a, d), max(a, d))
        new_second = (min(c, b), max(c, b))
        if a == d or c == b or new_first == new_second:
            continue
        old_first = edge_list[first]
        old_second = edge_list[second]
        if {new_first, new_second} == {old_first, old_second}:
            continue
        if new_first in edge_set and new_first != old_first and new_first != old_second:
            continue
        if new_second in edge_set and new_second != old_first and new_second != old_second:
            continue
        edge_set.remove(old_first)
        edge_set.remove(old_second)
        edge_set.add(new_first)
        edge_set.add(new_second)
        edge_list[first] = new_first
        edge_list[second] = new_second
        successes += 1

    new_edge_index = _build_from_pairs(edge_list)
    info = {
        "operation": "degree_preserving_null",
        "Q": Q,
        "seed": int(seed),
        "attempts": attempts,
        "successes": successes,
        "success_rate": float(successes / attempts) if attempts else 0.0,
        "num_edges_before": num_edges,
        "num_edges_after": int(new_edge_index.size(1) // 2),
    }
    if y is not None:
        info["stats"] = graph_stats(new_edge_index, int(num_nodes), y)
    return new_edge_index, info


def erdos_renyi(
    num_nodes: int,
    num_edges: int,
    seed: int,
    *,
    y: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Erdos-Renyi graph with exactly ``num_edges`` distinct non-loop edges."""
    num_nodes = int(num_nodes)
    num_edges = int(num_edges)
    max_possible = num_nodes * (num_nodes - 1) // 2
    if num_edges < 0 or num_edges > max_possible:
        raise ValueError(f"num_edges must be in [0, {max_possible}]")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    edges: set[tuple[int, int]] = set()
    attempts = 0
    max_attempts = max(1000, num_edges * 100)
    while len(edges) < num_edges and attempts < max_attempts:
        attempts += 1
        draw = torch.randint(0, num_nodes, (2,), generator=generator).tolist()
        a, b = int(draw[0]), int(draw[1])
        if a == b:
            continue
        edges.add((min(a, b), max(a, b)))
    new_edge_index = _build_from_pairs(list(edges))
    info = {
        "operation": "erdos_renyi",
        "seed": int(seed),
        "num_nodes": num_nodes,
        "num_edges_requested": num_edges,
        "num_edges_after": int(new_edge_index.size(1) // 2),
        "attempts": attempts,
        "max_possible_edges": max_possible,
    }
    if y is not None:
        info["stats"] = graph_stats(new_edge_index, num_nodes, y)
    return new_edge_index, info


def _build_from_pairs(pairs: list[tuple[int, int]]) -> torch.Tensor:
    if not pairs:
        return torch.empty((2, 0), dtype=torch.long)
    pairs = sorted(set((min(a, b), max(a, b)) for a, b in pairs if a != b))
    if not pairs:
        return torch.empty((2, 0), dtype=torch.long)
    src = [a for a, _ in pairs]
    dst = [b for _, b in pairs]
    row = torch.tensor(src + dst, dtype=torch.long)
    col = torch.tensor(dst + src, dtype=torch.long)
    return torch.stack([row, col], dim=0)


def degree_vector(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    if edge_index.numel() == 0:
        return torch.zeros(int(num_nodes), dtype=torch.long)
    return torch.bincount(edge_index[0].to(torch.long), minlength=int(num_nodes)).to(torch.long)


def null_model_homophily_target(stats: dict) -> float | None:
    """The degree-preserving null should approach ``h_deg`` (5.8)."""
    value = stats.get("h_degree")
    return None if value is None else float(value)


def relative_gap(value: float | None, target: float | None) -> float | None:
    if value is None or target is None or abs(target) < 1e-12:
        return None
    return abs(float(value) - float(target)) / abs(float(target))


def stochastic_block_model(
    num_nodes: int = 2000,
    num_classes: int = 4,
    mean_degree: float = 10.0,
    h_edge: float = 0.8,
    seed: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Optional Lab 5 task: SBM with equal classes and target edge homophily.

    Kept as a small utility because the optional task is not part of the
    mandatory acceptance matrix.  ``p_in + (C-1) p_out = mean_degree/(N-1)``.
    """
    import math

    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    if not 0.0 < h_edge < 1.0:
        raise ValueError("h_edge must be in (0, 1)")
    num_nodes = int(num_nodes)
    per_class = num_nodes // num_classes
    y = torch.arange(num_nodes, dtype=torch.long) % num_classes
    total_probability = float(mean_degree) / max(1, num_nodes - 1)
    # h_edge = p_in / (p_in + (C-1) p_out)
    p_in = h_edge * total_probability
    p_out = (1.0 - h_edge) * total_probability / (num_classes - 1)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    edges: list[tuple[int, int]] = []
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            probability = p_in if int(y[i]) == int(y[j]) else p_out
            if bool(torch.rand(1, generator=generator).item() < probability):
                edges.append((i, j))
    edge_index = _build_from_pairs(edges)
    stats = graph_stats(edge_index, num_nodes, y)
    info = {
        "num_nodes": num_nodes,
        "num_classes": num_classes,
        "mean_degree_target": float(mean_degree),
        "h_edge_target": float(h_edge),
        "p_in": p_in,
        "p_out": p_out,
        "per_class": per_class,
        "stats": stats,
    }
    return edge_index, y, info
