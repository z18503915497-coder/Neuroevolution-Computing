from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from ..utils import relative_path, resolve_data_path, sha256_json
from .fingerprint import (
    cifar10_raw_data_fingerprint,
    compose_data_fingerprint,
)
from .splits import load_or_create_split, select_train_subset


def _transforms(config: dict) -> transforms.Compose:
    mean = list(config["data"].get("mean", [0.4914, 0.4822, 0.4465]))
    std = list(config["data"].get("std", [0.2023, 0.1994, 0.2010]))
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def _worker_init(worker_id: int) -> None:
    seed = (torch.initial_seed() + worker_id) % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def load_datasets(config: dict, *, include_test: bool = False) -> tuple[dict, dict]:
    data_cfg = config["data"]
    root = resolve_data_path(data_cfg["root"])
    root.mkdir(parents=True, exist_ok=True)
    download = bool(data_cfg.get("download", False))
    transform = _transforms(config)

    train_full = datasets.CIFAR10(
        root=str(root), train=True, download=download, transform=transform
    )
    test_full = (
        datasets.CIFAR10(
            root=str(root), train=False, download=download, transform=transform
        )
        if include_test
        else None
    )
    test_size = len(test_full) if test_full is not None else int(data_cfg.get("test_size", 10000))

    labels = list(train_full.targets)
    split_dir = resolve_data_path(data_cfg.get("split_dir", "实验数据/数据划分"))
    split_dir.mkdir(parents=True, exist_ok=True)
    split_seed = int(data_cfg["split_seed"])
    split_path = split_dir / f"cifar10_seed{split_seed}.json"
    manifest = load_or_create_split(
        path=split_path,
        dataset_name="cifar10",
        dataset_version="cifar10-python",
        train_labels=labels,
        test_size=test_size,
        split_seed=split_seed,
        val_size=int(data_cfg.get("val_size", 5000)),
        cal_size=int(data_cfg.get("cal_size", 2000)),
        dataset_size=len(train_full) + test_size,
    )

    roles = manifest["roles"]
    subset_seed = int(data_cfg.get("subset_seed", split_seed))
    train_indices = select_train_subset(
        roles["train"], labels, float(data_cfg["train_fraction"]), subset_seed
    )
    train_ds = Subset(train_full, train_indices)
    val_ds = Subset(train_full, roles["val"])
    cal_ds = Subset(train_full, roles["cal"])
    test_ds = Subset(test_full, list(range(test_size))) if test_full is not None else None

    raw_fingerprint = cifar10_raw_data_fingerprint(root)
    train_subset_fingerprint = sha256_json(train_indices)
    data_fingerprint = compose_data_fingerprint(
        dataset="cifar10",
        dataset_version="cifar10-python",
        raw_data_fingerprint=raw_fingerprint,
        split_fingerprint=manifest["fingerprint"],
        train_subset_indices=train_indices,
        train_fraction=float(data_cfg["train_fraction"]),
        subset_seed=subset_seed,
    )
    info = {
        "dataset": "cifar10",
        "dataset_version": "cifar10-python",
        "root": relative_path(root),
        "split_manifest": relative_path(split_path),
        "split_fingerprint": manifest["fingerprint"],
        "label_fingerprint": manifest["label_fingerprint"],
        "raw_data_fingerprint": raw_fingerprint,
        "train_subset_fingerprint": train_subset_fingerprint,
        "split_sizes": manifest["sizes"],
        "train_fraction": float(data_cfg["train_fraction"]),
        "train_subset_size": len(train_indices),
        "subset_seed": subset_seed,
        "test_loaded": include_test,
        "data_fingerprint": data_fingerprint,
    }
    datasets_dict = {
        "train": train_ds,
        "val": val_ds,
        "cal": cal_ds,
        "test": test_ds,
        "train_full": train_full,
        "test_full": test_full,
    }
    return datasets_dict, info


def make_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> tuple[DataLoader, torch.Generator]:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        generator=generator,
        worker_init_fn=_worker_init if int(num_workers) > 0 else None,
        pin_memory=False,
        drop_last=False,
        persistent_workers=False,
    )
    return loader, generator


def build_loaders(config: dict, datasets_dict: dict, *, include_test: bool = False) -> dict:
    data_cfg = config["data"]
    seed = int(config["experiment"]["seed"])
    num_workers = int(data_cfg.get("num_workers", 0))
    train_loader, train_generator = make_loader(
        datasets_dict["train"],
        batch_size=int(config["train"]["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        seed=seed,
    )
    eval_batch_size = int(data_cfg.get("eval_batch_size", 256))
    val_loader, _ = make_loader(
        datasets_dict["val"], eval_batch_size, False, num_workers, seed + 1
    )
    test_loader = None
    if include_test and datasets_dict.get("test") is not None:
        test_loader, _ = make_loader(
            datasets_dict["test"], eval_batch_size, False, num_workers, seed + 2
        )
    return {
        "train": train_loader,
        "train_generator": train_generator,
        "val": val_loader,
        "test": test_loader,
    }
