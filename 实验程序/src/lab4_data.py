# -*- coding: utf-8 -*-
"""CIFAR-10 split loading for Lab 4."""
from __future__ import annotations

import json
from pathlib import Path

from torchvision import datasets

from .utils import resolve_data_path


def load_cal_split(*_args, **_kwargs):
    raise PermissionError("Lab 4 does not read the cal split")


def load_lab4_datasets(config: dict) -> dict:
    data_cfg = config["data"]
    root = resolve_data_path(data_cfg["root"])
    split_dir = resolve_data_path(data_cfg["split_dir"])
    split_path = split_dir / f"cifar10_seed{int(data_cfg['split_seed'])}.json"
    if not split_path.is_file():
        raise FileNotFoundError(f"CIFAR split manifest not found: {split_path}")
    manifest = json.loads(split_path.read_text(encoding="utf-8"))
    train_full = datasets.CIFAR10(root=str(root), train=True, download=False, transform=None)
    test_full = datasets.CIFAR10(root=str(root), train=False, download=False, transform=None)
    roles = manifest["roles"]
    return {
        "train_full": train_full,
        "test_full": test_full,
        "train_indices": [int(x) for x in roles["train"]],
        "val_indices": [int(x) for x in roles["val"]],
        "test_indices": list(range(len(test_full))),
        "split_manifest": manifest,
        "split_path": str(split_path),
    }
