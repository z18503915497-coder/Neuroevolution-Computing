# -*- coding: utf-8 -*-
"""Mandatory Lab 5 tests from section 11 and core graph invariants."""
from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import pytest
import torch

from src.diagnostics.oversmoothing import (
    dirichlet_energy,
    normalized_adjacency_mm,
    normalized_limit,
    propagation_series,
)
from src.graph.datasets import load_planetoid, processed_path
from src.graph.null_models import degree_preserving_null, degree_vector, erdos_renyi
from src.graph.perturb import add_edges, delete_edges, expected_isolated
from src.graph.stats import (
    canonical_edges,
    describe_edge_index,
    graph_stats,
    symmetrize_edge_index,
)
from src.lab5_train import restore_rng_from_checkpoint, train_graph_model
from src.models.graph import build_graph_model
from src.utils import seed_everything

CACHE_ROOT = Path(__file__).resolve().parents[2] / "实验数据" / "缓存"


def _cache_tempdir() -> tempfile.TemporaryDirectory:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="lab5_resume_", dir=CACHE_ROOT)


def ring_graph(num_nodes: int = 10) -> torch.Tensor:
    edges = [(index, (index + 1) % num_nodes) for index in range(num_nodes)]
    rows = [a for a, _ in edges] + [b for a, b in edges]
    cols = [b for a, b in edges] + [a for a, b in edges]
    return torch.tensor([rows, cols], dtype=torch.long)


def synthetic_masks(num_nodes: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    train = torch.zeros(num_nodes, dtype=torch.bool)
    train[: num_nodes // 3] = True
    val = torch.zeros(num_nodes, dtype=torch.bool)
    val[num_nodes // 3 : num_nodes // 3 + 2] = True
    test = torch.zeros(num_nodes, dtype=torch.bool)
    test[num_nodes // 3 + 2 :] = True
    return train, val, test


def test_mlp_ignores_edge_index() -> None:
    torch.manual_seed(1)
    model = build_graph_model("mlp", 6, 3, width=8, depth=2, dropout=0.5).eval()
    x = torch.randn(10, 6)
    empty = torch.empty((2, 0), dtype=torch.long)
    random_edges = torch.randint(0, 10, (2, 20))
    random_edges = random_edges[:, random_edges[0] != random_edges[1]]
    with torch.no_grad():
        base = model(x, ring_graph(10))
        blank = model(x, empty)
        noisy = model(x, random_edges)
    assert torch.allclose(base, blank, atol=1e-6)
    assert torch.allclose(base, noisy, atol=1e-6)


def test_gcn_without_edges_equals_mlp_with_same_weights() -> None:
    torch.manual_seed(2)
    gcn = build_graph_model("gcn", 6, 3, width=8, depth=2, dropout=0.5).eval()
    mlp = build_graph_model("mlp", 6, 3, width=8, depth=2, dropout=0.5).eval()
    for index in range(2):
        gcn_layer = getattr(gcn, f"layer_{index}")
        mlp_layer = getattr(mlp, f"layer_{index}")
        mlp_layer.weight.data.copy_(gcn_layer.weight.data.T)
        mlp_layer.bias.data.copy_(gcn_layer.bias.data)
    x = torch.randn(10, 6)
    empty = torch.empty((2, 0), dtype=torch.long)
    with torch.no_grad():
        gcn_output = gcn(x, empty)
        mlp_output = mlp(x, empty)
    assert torch.allclose(gcn_output, mlp_output, atol=1e-6)


def test_edge_invariants_and_perturbation_safety() -> None:
    torch.manual_seed(3)
    num_nodes = 12
    edge_index, cleanup = symmetrize_edge_index(ring_graph(num_nodes), num_nodes)
    description = describe_edge_index(edge_index, num_nodes)
    assert description["symmetric"]
    assert description["self_loops"] == 0
    assert description["duplicate_records"] == 0
    assert cleanup["removed_self_loops"] == 0
    x = torch.randn(num_nodes, 5)
    y = torch.arange(num_nodes) % 3
    masks = synthetic_masks(num_nodes)
    snapshot = (x.clone(), y.clone(), tuple(mask.clone() for mask in masks))

    same, _ = delete_edges(edge_index, 0.0, 5, num_nodes=num_nodes, y=y)
    assert torch.equal(canonical_edges(same, num_nodes), canonical_edges(edge_index, num_nodes))
    empty, _ = delete_edges(edge_index, 1.0, 5, num_nodes=num_nodes, y=y)
    assert empty.numel() == 0
    added, _ = add_edges(edge_index, 0.5, 5, num_nodes=num_nodes, y=y)
    assert canonical_edges(added, num_nodes).size(1) == (
        canonical_edges(edge_index, num_nodes).size(1)
        + int(0.5 * canonical_edges(edge_index, num_nodes).size(1))
    )
    assert torch.equal(x, snapshot[0])
    assert torch.equal(y, snapshot[1])
    assert all(torch.equal(mask, saved) for mask, saved in zip(masks, snapshot[2]))


def test_degree_preserving_null_keeps_degrees_and_edges_clean() -> None:
    torch.manual_seed(4)
    num_nodes = 20
    edge_index = ring_graph(num_nodes)
    y = torch.arange(num_nodes) % 4
    null, info = degree_preserving_null(edge_index, Q=10, seed=7, num_nodes=num_nodes, y=y)
    assert torch.equal(degree_vector(edge_index, num_nodes), degree_vector(null, num_nodes))
    description = describe_edge_index(null, num_nodes)
    assert description["symmetric"]
    assert description["self_loops"] == 0
    assert description["duplicate_records"] == 0
    assert 0.0 <= info["success_rate"] <= 1.0
    erdos, _ = erdos_renyi(num_nodes, canonical_edges(edge_index, num_nodes).size(1), seed=7, y=y)
    assert describe_edge_index(erdos, num_nodes)["symmetric"]
    assert describe_edge_index(erdos, num_nodes)["self_loops"] == 0


def test_normalized_propagation_limit_and_energy() -> None:
    torch.manual_seed(5)
    num_nodes = 10
    edge_index = ring_graph(num_nodes)
    x = torch.randn(num_nodes, 3, dtype=torch.float64)
    hidden = x
    for _ in range(200):
        hidden = normalized_adjacency_mm(hidden, edge_index, num_nodes)
    rows, vector = normalized_limit(edge_index, x, num_nodes)
    assert torch.allclose(hidden, rows, atol=1e-4)
    assert dirichlet_energy(hidden, edge_index, num_nodes) < 1e-8
    scaled_energy = dirichlet_energy(hidden * 7.0, edge_index, num_nodes)
    assert abs(scaled_energy - dirichlet_energy(hidden, edge_index, num_nodes)) < 1e-12
    series = propagation_series(x, edge_index, num_nodes, 5)
    energies = [dirichlet_energy(item, edge_index, num_nodes) for item in series]
    assert all(energies[index] >= energies[index + 1] - 1e-12 for index in range(len(energies) - 1))


def test_seed_controls_model_initialization() -> None:
    seed_everything(123)
    first = build_graph_model("gcn", 6, 3, width=8, depth=2, dropout=0.5)
    seed_everything(123)
    second = build_graph_model("gcn", 6, 3, width=8, depth=2, dropout=0.5)
    for key in first.state_dict():
        assert torch.equal(first.state_dict()[key], second.state_dict()[key])


def test_test_labels_do_not_change_training() -> None:
    torch.manual_seed(6)
    num_nodes = 18
    features = 6
    classes = 3
    x = torch.randn(num_nodes, features)
    y = torch.arange(num_nodes) % classes
    train_mask, val_mask, test_mask = synthetic_masks(num_nodes)
    edge_index = ring_graph(num_nodes)

    def train_with(labels: torch.Tensor) -> dict:
        torch.manual_seed(11)
        model = build_graph_model("gcn", features, classes, width=8, depth=2, dropout=0.5)
        result = train_graph_model(
            model,
            x=x,
            edge_index=edge_index,
            y=labels,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
            epochs=3,
            lr=0.01,
            weight_decay=5e-4,
            num_classes=classes,
        )
        return {
            "state": copy.deepcopy(result["best_state"]),
            "best_epoch": result["best_epoch"],
            "best_val_accuracy": result["best_val_accuracy"],
        }

    first = train_with(y)
    modified = y.clone()
    modified[test_mask] = (modified[test_mask] + 1) % classes
    second = train_with(modified)
    assert first["best_epoch"] == second["best_epoch"]
    assert first["best_val_accuracy"] == second["best_val_accuracy"]
    for key in first["state"]:
        assert torch.equal(first["state"][key], second["state"][key])


def _resume_fixture():
    torch.manual_seed(21)
    num_nodes, features, classes = 18, 6, 3
    x = torch.randn(num_nodes, features)
    y = torch.arange(num_nodes) % classes
    train_mask, val_mask, test_mask = synthetic_masks(num_nodes)
    edge_index = ring_graph(num_nodes)
    return x, y, train_mask, val_mask, test_mask, edge_index


def _train_once(x, y, train_mask, val_mask, test_mask, edge_index, *, epochs, seed, checkpoint_dir=None, start_epoch=0, history=None, resume_payload=None, evaluate_test=True):
    seed_everything(seed)
    model = build_graph_model("gcn", 6, 3, width=8, depth=2, dropout=0.5)
    if resume_payload is not None:
        model.load_state_dict(resume_payload["model"])
        restore_rng_from_checkpoint(resume_payload)
    return train_graph_model(
        model,
        x=x,
        edge_index=edge_index,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        epochs=epochs,
        lr=0.01,
        weight_decay=5e-4,
        num_classes=3,
        checkpoint_dir=checkpoint_dir,
        start_epoch=start_epoch,
        history=history,
        resume_payload=resume_payload,
        evaluate_test=evaluate_test,
    )


def test_continuous_training_equals_interrupted_resume() -> None:
    x, y, train_mask, val_mask, test_mask, edge_index = _resume_fixture()
    continuous = _train_once(
        x, y, train_mask, val_mask, test_mask, edge_index, epochs=6, seed=17
    )
    with _cache_tempdir() as temporary:
        checkpoint_dir = Path(temporary)
        assert checkpoint_dir.is_relative_to(CACHE_ROOT)
        first = _train_once(
            x, y, train_mask, val_mask, test_mask, edge_index,
            epochs=3, seed=17, checkpoint_dir=checkpoint_dir,
        )
        payload = torch.load(checkpoint_dir / "last.pt", map_location="cpu", weights_only=False)
        # Disturb the process RNG; resume must recover the checkpoint state,
        # not the ambient state.
        seed_everything(999)
        resumed = _train_once(
            x, y, train_mask, val_mask, test_mask, edge_index,
            epochs=6, seed=17,
            checkpoint_dir=checkpoint_dir / "resume",
            start_epoch=int(payload["epoch"]) + 1,
            history=payload["history"],
            resume_payload=payload,
        )
    assert first["best_epoch"] >= 0
    assert continuous["best_epoch"] == resumed["best_epoch"]
    assert continuous["best_val_accuracy"] == pytest.approx(resumed["best_val_accuracy"], abs=0.0)
    for key in continuous["best_state"]:
        assert torch.equal(continuous["best_state"][key], resumed["best_state"][key])
    assert len(continuous["history"]) == len(resumed["history"]) == 6
    for expected, actual in zip(continuous["history"], resumed["history"]):
        assert expected["epoch"] == actual["epoch"]
        for key in ("train_loss", "val_loss", "rho_T", "GI"):
            assert expected[key] == pytest.approx(actual[key], abs=1e-12)
        assert expected["train_accuracy"] == actual["train_accuracy"]
        assert expected["val_accuracy"] == actual["val_accuracy"]


def test_resume_accepts_legacy_checkpoint_without_best_state() -> None:
    x, y, train_mask, val_mask, test_mask, edge_index = _resume_fixture()
    with _cache_tempdir() as temporary:
        checkpoint_dir = Path(temporary)
        assert checkpoint_dir.is_relative_to(CACHE_ROOT)
        _train_once(
            x, y, train_mask, val_mask, test_mask, edge_index,
            epochs=2, seed=23, checkpoint_dir=checkpoint_dir,
        )
        payload = torch.load(checkpoint_dir / "last.pt", map_location="cpu", weights_only=False)
        payload.pop("best_state", None)
        resumed = _train_once(
            x, y, train_mask, val_mask, test_mask, edge_index,
            epochs=4, seed=23,
            start_epoch=int(payload["epoch"]) + 1,
            history=payload["history"],
            resume_payload=payload,
        )
    assert resumed["best_epoch"] >= int(payload["epoch"]) + 1
    assert resumed["best_val_accuracy"] is not None


def test_evaluate_test_can_be_disabled() -> None:
    x, y, train_mask, val_mask, test_mask, edge_index = _resume_fixture()
    result = _train_once(
        x, y, train_mask, val_mask, test_mask, edge_index,
        epochs=2, seed=29, evaluate_test=False,
    )
    assert result["final_test"] is None


def test_profile_graph_null_success_rate_when_data_present() -> None:
    root = Path(__file__).resolve().parents[2] / "实验数据/数据集/Planetoid"
    if not processed_path(root, "citeseer").is_file():
        pytest.skip("CiteSeer processed graph is not available yet")
    data = load_planetoid(root, "citeseer")
    null, info = degree_preserving_null(
        data.edge_index, Q=10, seed=1, num_nodes=data.num_nodes, y=data.y
    )
    assert info["success_rate"] >= 0.5
    assert torch.equal(degree_vector(data.edge_index, data.num_nodes), degree_vector(null, data.num_nodes))
