# -*- coding: utf-8 -*-
"""Graph statistics required by Lab 5, section 8.2 and formulas (5.1), (5.7), (5.8)."""
from __future__ import annotations

import math

import torch


def canonical_edges(edge_index: torch.Tensor, num_nodes: int | None = None) -> torch.Tensor:
    """Return unique undirected edges as a sorted ``[2, M]`` tensor with ``i < j``.

    The input must be an undirected representation: every ``(i, j)`` has its
    ``(j, i)`` counterpart, there are no self-loops and no duplicate directed
    records.
    """
    edge_index = _as_edge_index(edge_index)
    if edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)
    src, dst = edge_index[0], edge_index[1]
    if num_nodes is not None:
        if int(src.min()) < 0 or int(src.max()) >= num_nodes:
            raise ValueError("edge_index contains a node id outside [0, num_nodes)")
    if bool((src == dst).any()):
        raise ValueError("edge_index contains self-loops")
    if num_nodes is None:
        num_nodes = int(edge_index.max()) + 1

    pair_keys = src.to(torch.int64) * int(num_nodes) + dst.to(torch.int64)
    if int(torch.unique(pair_keys).numel()) != int(pair_keys.numel()):
        raise ValueError("edge_index contains duplicate directed edges")
    reverse_keys = dst.to(torch.int64) * int(num_nodes) + src.to(torch.int64)
    if not bool(torch.isin(reverse_keys, pair_keys).all()):
        raise ValueError("edge_index is not symmetric")

    mask = src < dst
    pairs = torch.stack([src[mask], dst[mask]], dim=0)
    order = torch.argsort(pairs[0] * int(num_nodes) + pairs[1])
    return pairs[:, order].contiguous()


def _as_edge_index(edge_index: torch.Tensor) -> torch.Tensor:
    if not isinstance(edge_index, torch.Tensor):
        raise TypeError("edge_index must be a torch.Tensor")
    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, 2M]")
    return edge_index.to(torch.long)


def symmetrize_edge_index(edge_index: torch.Tensor, num_nodes: int) -> tuple[torch.Tensor, dict]:
    """Symmetrize, remove self-loops and duplicate records in one place."""
    edge_index = _as_edge_index(edge_index)
    raw_records = int(edge_index.size(1))
    if raw_records:
        src, dst = edge_index[0], edge_index[1]
        keep = src != dst
        removed_loops = int((~keep).sum())
        edge_index = edge_index[:, keep]
        reverse = torch.stack([edge_index[1], edge_index[0]], dim=0)
        edge_index = torch.cat([edge_index, reverse], dim=1)
        keys = edge_index[0] * int(num_nodes) + edge_index[1]
        # Sort by key and keep the first record of each key; this is the same
        # coalescing convention used by PyG for Planetoid graphs.
        order = torch.argsort(keys)
        sorted_keys = keys[order]
        first = torch.ones_like(sorted_keys, dtype=torch.bool)
        if sorted_keys.numel() > 1:
            first[1:] = sorted_keys[1:] != sorted_keys[:-1]
        unique_records = int(first.sum().item())
        duplicate_records = max(0, int(keys.numel()) - unique_records)
        edge_index = edge_index[:, order[first]]
    else:
        removed_loops = 0
        duplicate_records = 0
    edge_index = edge_index.to(torch.long)
    info = {
        "raw_records": raw_records,
        "removed_self_loops": removed_loops,
        "removed_duplicate_records": max(0, duplicate_records),
        "undirected_edges": int(edge_index.size(1) // 2),
    }
    return edge_index, info


def degrees(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    edge_index = _as_edge_index(edge_index)
    if edge_index.numel() == 0:
        return torch.zeros(int(num_nodes), dtype=torch.long)
    return torch.bincount(edge_index[0], minlength=int(num_nodes)).to(torch.long)


def connected_components(edge_index: torch.Tensor, num_nodes: int) -> tuple[int, torch.Tensor]:
    """Union-find over undirected edges; returns number of components and labels."""
    parent = list(range(int(num_nodes)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pairs = canonical_edges(edge_index, num_nodes)
    for i, j in zip(pairs[0].tolist(), pairs[1].tolist()):
        union(int(i), int(j))
    roots = [find(i) for i in range(int(num_nodes))]
    mapping: dict[int, int] = {}
    labels = torch.empty(int(num_nodes), dtype=torch.long)
    for node, root in enumerate(roots):
        if root not in mapping:
            mapping[root] = len(mapping)
        labels[node] = mapping[root]
    return len(mapping), labels


def graph_stats(
    edge_index: torch.Tensor,
    num_nodes: int,
    y: torch.Tensor | None = None,
    *,
    validate: bool = True,
) -> dict:
    """Compute the Lab 5 graph passport (section 8.2)."""
    num_nodes = int(num_nodes)
    if validate:
        pairs = canonical_edges(edge_index, num_nodes)
        edge_index = _as_edge_index(edge_index)
    else:
        edge_index = _as_edge_index(edge_index)
        pairs = canonical_edges(edge_index, num_nodes)
    num_edges = int(pairs.size(1))
    deg = degrees(edge_index, num_nodes)
    components, component_labels = connected_components(edge_index, num_nodes)
    stats = {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "num_directed_records": int(edge_index.size(1)),
        "degree_mean": float(deg.to(torch.float64).mean().item()) if num_nodes else None,
        "degree_median": float(deg.to(torch.float64).median().item()) if num_nodes else None,
        "degree_max": int(deg.max().item()) if num_nodes else None,
        "num_components": int(components),
        "num_isolated": int((deg == 0).sum().item()),
        "num_self_loops": 0,
        "num_duplicate_records": 0,
    }
    if y is not None:
        y = y.to(torch.long).view(-1)
        if y.numel() != num_nodes:
            raise ValueError("y must contain one label per node")
        classes = int(y.max().item()) + 1 if y.numel() else 0
        class_sizes = torch.bincount(y, minlength=classes).to(torch.long)
        stats["num_classes"] = classes
        stats["class_sizes"] = [int(v) for v in class_sizes.tolist()]
        stats["h_edge"] = _edge_homophily(pairs, y)
        stats["h_random"] = _random_homophily(class_sizes, num_nodes)
        stats["h_degree"] = _degree_homophily(pairs, y, deg, num_edges, classes)
        stats["volumes"] = _class_volumes(y, deg, classes)
    else:
        stats["num_classes"] = None
        stats["class_sizes"] = None
        stats["h_edge"] = None
        stats["h_random"] = None
        stats["h_degree"] = None
        stats["volumes"] = None
    return stats


def _edge_homophily(pairs: torch.Tensor, y: torch.Tensor) -> float | None:
    num_edges = int(pairs.size(1))
    if num_edges == 0:
        return None
    same = y[pairs[0]] == y[pairs[1]]
    return float(same.to(torch.float64).mean().item())


def _random_homophily(class_sizes: torch.Tensor, num_nodes: int) -> float | None:
    if num_nodes <= 0:
        return None
    probabilities = class_sizes.to(torch.float64) / float(num_nodes)
    return float((probabilities * probabilities).sum().item())


def _degree_homophily(
    pairs: torch.Tensor,
    y: torch.Tensor,
    deg: torch.Tensor,
    num_edges: int,
    classes: int,
) -> float | None:
    if num_edges == 0:
        return None
    volumes = _class_volumes(y, deg, classes)
    total = 2.0 * float(num_edges)
    return float(sum((v / total) ** 2 for v in volumes))


def _class_volumes(y: torch.Tensor, deg: torch.Tensor, classes: int) -> list[float]:
    volumes = [0.0] * classes
    deg64 = deg.to(torch.float64)
    for class_id in range(classes):
        volumes[class_id] = float(deg64[y == class_id].sum().item())
    return volumes


def describe_edge_index(edge_index: torch.Tensor, num_nodes: int) -> dict:
    """Cheap structural checks used by tests and run passports."""
    edge_index = _as_edge_index(edge_index)
    if edge_index.numel() == 0:
        return {
            "directed_records": 0,
            "symmetric": True,
            "self_loops": 0,
            "duplicate_records": 0,
        }
    src, dst = edge_index[0], edge_index[1]
    keys = src * int(num_nodes) + dst
    reverse = dst * int(num_nodes) + src
    self_loops = int((src == dst).sum().item())
    duplicates = int(keys.numel() - torch.unique(keys).numel())
    symmetric = bool(torch.isin(reverse, keys).all().item())
    return {
        "directed_records": int(keys.numel()),
        "symmetric": symmetric,
        "self_loops": self_loops,
        "duplicate_records": duplicates,
    }


def finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    return value if math.isfinite(float(value)) else None
