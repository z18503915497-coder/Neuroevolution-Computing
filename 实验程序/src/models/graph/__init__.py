"""Graph models for Lab 5 with a common forward / forward_features interface."""
from __future__ import annotations

from .gat import GAT
from .gcn import GCN
from .mlp import GraphMLP
from .sage import GraphSAGE

MODEL_REGISTRY = {
    "mlp": GraphMLP,
    "gcn": GCN,
    "sage": GraphSAGE,
    "gat": GAT,
}


def build_graph_model(name: str, num_features: int, num_classes: int, **kwargs):
    name = str(name).lower()
    if name not in MODEL_REGISTRY:
        raise ValueError(f"unknown graph model: {name}")
    return MODEL_REGISTRY[name](num_features, num_classes, **kwargs)


__all__ = ["GAT", "GCN", "GraphMLP", "GraphSAGE", "MODEL_REGISTRY", "build_graph_model"]
