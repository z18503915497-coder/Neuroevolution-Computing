from __future__ import annotations

import torch
from torch.utils.data import TensorDataset

from src.data.cifar10 import build_loaders
from src.engine.metrics import test_summary_fields as make_test_summary_fields


def _config() -> dict:
    return {
        "experiment": {"seed": 1},
        "data": {"num_workers": 0, "eval_batch_size": 4},
        "train": {"batch_size": 4},
    }


def _datasets() -> dict:
    x = torch.randn(8, 3, 4, 4)
    y = torch.randint(0, 2, (8,))
    return {name: TensorDataset(x, y) for name in ["train", "val", "test", "cal"]}


def test_summary_fields_mark_test_not_evaluated():
    fields = make_test_summary_fields(False)
    assert fields == {
        "test_evaluated": False,
        "test_status": "not_evaluated",
        "test_accuracy": None,
        "test_loss": None,
    }


def test_summary_fields_record_evaluated_metrics():
    fields = make_test_summary_fields(True, {"accuracy": 0.5, "loss": 1.25})
    assert fields["test_evaluated"] is True
    assert fields["test_status"] == "evaluated"
    assert fields["test_accuracy"] == 0.5
    assert fields["test_loss"] == 1.25


def test_build_loaders_without_test_does_not_create_test_loader():
    loaders = build_loaders(_config(), _datasets(), include_test=False)
    assert loaders["test"] is None
    assert "cal" not in loaders


def test_build_loaders_with_test_creates_test_loader():
    loaders = build_loaders(_config(), _datasets(), include_test=True)
    assert loaders["test"] is not None
    batch = next(iter(loaders["test"]))
    assert len(batch) == 2
