from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import Dataset

from src.data.fashion_mnist import FASHION_MNIST_FILES, build_loaders, load_datasets
from src.data.splits import build_split_manifest
from src.models.deep_mlp import DeepMLP


def _make_config(root: Path) -> dict:
    return {
        "experiment": {"seed": 7},
        "data": {
            "name": "fashion_mnist",
            "root": str(root),
            "split_dir": str(root / "splits"),
            "download": False,
            "train_fraction": 1.0,
            "num_workers": 0,
            "split_seed": 1729,
            "subset_seed": 1729,
            "val_size": 5000,
            "cal_size": 2000,
            "test_size": 10000,
            "eval_batch_size": 256,
        },
        "train": {"batch_size": 64},
    }


class FakeFashionMNIST(Dataset):
    def __init__(self, root, train=True, download=False, transform=None):
        if download:
            raise AssertionError("tests must never trigger a download")
        self.train = train
        self.count = 60000 if train else 10000
        self.targets = [index % 10 for index in range(self.count)]
        self.transform = transform

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        return torch.zeros(1, 28, 28), self.targets[index]


def _write_dummy_raw_files(root: Path) -> None:
    for relative in FASHION_MNIST_FILES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"dummy-fashion-mnist-bytes")


def test_split_manifest_disjoint_and_reproducible():
    labels = [index % 10 for index in range(60000)]
    first = build_split_manifest(
        dataset_name="fashion_mnist",
        dataset_version="fashion-mnist-idx",
        train_labels=labels,
        test_size=10000,
        split_seed=1729,
        val_size=5000,
        cal_size=2000,
        dataset_size=70000,
    )
    roles = first["roles"]
    assert len(roles["train"]) == 53000
    assert len(roles["val"]) == 5000
    assert len(roles["cal"]) == 2000
    assert len(roles["test"]) == 10000
    train_set, val_set, cal_set = set(roles["train"]), set(roles["val"]), set(roles["cal"])
    assert not (train_set & val_set)
    assert not (train_set & cal_set)
    assert not (val_set & cal_set)
    assert max(train_set | val_set | cal_set) < 60000
    second = build_split_manifest(
        dataset_name="fashion_mnist",
        dataset_version="fashion-mnist-idx",
        train_labels=labels,
        test_size=10000,
        split_seed=1729,
        val_size=5000,
        cal_size=2000,
        dataset_size=70000,
    )
    assert second["fingerprint"] == first["fingerprint"]
    assert second["roles"] == roles


def test_fashion_mnist_pipeline_mock(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.data.fashion_mnist.datasets.FashionMNIST", FakeFashionMNIST
    )
    _write_dummy_raw_files(tmp_path)
    config = _make_config(tmp_path)

    datasets, info = load_datasets(config, include_test=False)
    assert info["dataset"] == "fashion_mnist"
    assert info["test_loaded"] is False
    assert datasets["test"] is None
    assert len(datasets["train"]) == 53000
    assert len(datasets["val"]) == 5000
    assert len(datasets["cal"]) == 2000
    train_ids = set(datasets["train"].indices)
    val_ids = set(datasets["val"].indices)
    cal_ids = set(datasets["cal"].indices)
    assert not (train_ids & val_ids) and not (train_ids & cal_ids) and not (val_ids & cal_ids)
    assert "project-defined" in info["split_policy"]

    loaders = build_loaders(config, datasets, include_test=False)
    assert set(loaders) == {"train", "train_generator", "val", "test"}
    assert loaders["test"] is None
    train_batch = next(iter(loaders["train"]))
    assert train_batch[0].shape[1:] == (1, 28, 28)
    val_batch = next(iter(loaders["val"]))
    assert val_batch[0].shape[1:] == (1, 28, 28)
    assert "cal" not in loaders

    datasets_again, info_again = load_datasets(config, include_test=False)
    assert info_again["data_fingerprint"] == info["data_fingerprint"]
    assert info_again["split_fingerprint"] == info["split_fingerprint"]
    assert info_again["train_subset_fingerprint"] == info["train_subset_fingerprint"]
    assert json.loads(
        (tmp_path / "splits" / "fashionmnist_seed1729.json").read_text(encoding="utf-8")
    )["fingerprint"] == info["split_fingerprint"]


def test_missing_fashion_mnist_files_raise_without_download(tmp_path):
    config = _make_config(tmp_path)
    with pytest.raises(RuntimeError) as excinfo:
        load_datasets(config, include_test=False)
    message = str(excinfo.value)
    assert ("Dataset not found" in message) or ("download" in message.lower())
    downloaded = [path for path in tmp_path.rglob("*") if path.suffix in {".gz", ".zip"}]
    assert downloaded == []


def test_deep_mlp_accepts_28x28_input():
    model = DeepMLP(input_dim=784, num_classes=10, width=32, depth=2, init="he")
    logits = model(torch.zeros(2, 1, 28, 28))
    assert logits.shape == (2, 10)
