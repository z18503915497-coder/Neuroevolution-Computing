from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from ..utils import iso_now, load_json, save_json, sha256_json


def stratified_split(
    labels: Iterable[int],
    val_size: int,
    cal_size: int,
    seed: int,
) -> dict[str, list[int]]:
    labels = [int(x) for x in labels]
    by_class: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        by_class[label].append(index)

    classes = sorted(by_class)
    if val_size + cal_size > len(labels):
        raise ValueError("val_size + cal_size exceeds number of training examples")

    base_val, rem_val = divmod(int(val_size), len(classes))
    base_cal, rem_cal = divmod(int(cal_size), len(classes))
    rng = random.Random(int(seed))

    train: list[int] = []
    val: list[int] = []
    cal: list[int] = []
    for position, label in enumerate(classes):
        indices = list(by_class[label])
        rng.shuffle(indices)
        n_val = base_val + (1 if position < rem_val else 0)
        n_cal = base_cal + (1 if position < rem_cal else 0)
        if len(indices) < n_val + n_cal:
            raise ValueError(f"class {label} has too few examples for requested val/cal sizes")
        val.extend(indices[:n_val])
        cal.extend(indices[n_val : n_val + n_cal])
        train.extend(indices[n_val + n_cal :])

    if len(val) != val_size or len(cal) != cal_size:
        raise RuntimeError("internal split allocation error")
    return {
        "train": sorted(train),
        "val": sorted(val),
        "cal": sorted(cal),
    }


def select_train_subset(
    train_indices: Iterable[int],
    labels: Iterable[int],
    fraction: float,
    seed: int,
) -> list[int]:
    indices = [int(x) for x in train_indices]
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    if fraction >= 1.0:
        return sorted(indices)

    labels = [int(x) for x in labels]
    by_class: dict[int, list[int]] = defaultdict(list)
    for index in indices:
        by_class[labels[index]].append(index)

    rng = random.Random(int(seed) + 104729)
    selected: list[int] = []
    for label in sorted(by_class):
        group = list(by_class[label])
        rng.shuffle(group)
        take = max(1, int(len(group) * float(fraction)))
        selected.extend(group[:take])
    return sorted(selected)


def build_split_manifest(
    dataset_name: str,
    dataset_version: str,
    train_labels: Iterable[int],
    test_size: int,
    split_seed: int,
    val_size: int,
    cal_size: int,
    dataset_size: int,
) -> dict:
    labels = [int(x) for x in train_labels]
    roles = stratified_split(labels, val_size=val_size, cal_size=cal_size, seed=split_seed)
    roles["test"] = list(range(int(test_size)))
    fingerprint = sha256_json({"dataset": dataset_name, "roles": roles})
    return {
        "dataset": dataset_name,
        "dataset_version": dataset_version,
        "dataset_size": int(dataset_size),
        "split_seed": int(split_seed),
        "val_size": int(val_size),
        "cal_size": int(cal_size),
        "test_size": int(test_size),
        "sizes": {role: len(values) for role, values in roles.items()},
        "roles": roles,
        "label_fingerprint": sha256_json(labels),
        "fingerprint": fingerprint,
        "created_at": iso_now(),
    }


def load_or_create_split(
    path: str | Path,
    dataset_name: str,
    dataset_version: str,
    train_labels: Iterable[int],
    test_size: int,
    split_seed: int,
    val_size: int,
    cal_size: int,
    dataset_size: int,
) -> dict:
    path = Path(path)
    labels = [int(x) for x in train_labels]
    if path.is_file():
        manifest = load_json(path)
        expected = sha256_json({"dataset": dataset_name, "roles": manifest.get("roles", {})})
        if manifest.get("fingerprint") != expected:
            raise RuntimeError(f"split manifest fingerprint mismatch: {path}")
        if manifest.get("label_fingerprint") != sha256_json(labels):
            raise RuntimeError(f"split manifest label fingerprint mismatch: {path}")
        if int(manifest.get("split_seed", -1)) != int(split_seed):
            raise RuntimeError(f"split manifest seed mismatch: {path}")
        return manifest

    manifest = build_split_manifest(
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        train_labels=labels,
        test_size=test_size,
        split_seed=split_seed,
        val_size=val_size,
        cal_size=cal_size,
        dataset_size=dataset_size,
    )
    save_json(path, manifest)
    return manifest
