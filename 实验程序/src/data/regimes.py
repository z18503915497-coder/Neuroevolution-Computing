from __future__ import annotations

import math
import random
from pathlib import Path

from ..utils import load_json, sha256_json


def load_train_role(split_manifest_path: str | Path) -> list[int]:
    manifest = load_json(split_manifest_path)
    return [int(index) for index in manifest["roles"]["train"]]


def build_nested_subsets(
    train_role: list[int],
    labels: list[int],
    fractions: list[float],
    base_seed: int,
) -> tuple[dict[str, list[int]], dict]:
    """Nested per-class subsets: shuffle each class once with the profile base seed."""
    if not fractions:
        raise ValueError("fractions must not be empty")
    fractions = sorted(float(f) for f in fractions)
    if abs(fractions[-1] - 1.0) > 1e-12:
        raise ValueError("the largest fraction must be 1.0")
    by_class: dict[int, list[int]] = {}
    for index in train_role:
        by_class.setdefault(int(labels[index]), []).append(int(index))
    if sorted(by_class) != list(range(10)):
        raise ValueError("expected 10 classes in the train role")
    class_sizes = {label: len(indices) for label, indices in by_class.items()}
    if len(set(class_sizes.values())) != 1:
        raise ValueError(f"unbalanced train role: {class_sizes}")
    per_class = class_sizes[0]

    rng = random.Random(int(base_seed))
    shuffled: dict[int, list[int]] = {}
    for label in sorted(by_class):
        indices = sorted(by_class[label])
        rng.shuffle(indices)
        shuffled[label] = indices

    subsets: dict[str, list[int]] = {}
    for fraction in fractions:
        take = int(math.floor(fraction * per_class))
        selected: list[int] = []
        for label in sorted(shuffled):
            selected.extend(shuffled[label][:take])
        subsets[f"{fraction:g}"] = selected

    keys = [f"{f:g}" for f in fractions]
    for smaller, larger in zip(keys, keys[1:]):
        if not set(subsets[smaller]).issubset(set(subsets[larger])):
            raise RuntimeError("subsets are not nested")
    for key, indices in subsets.items():
        counts = {}
        for index in indices:
            counts[int(labels[index])] = counts.get(int(labels[index]), 0) + 1
        if len(set(counts.values())) != 1:
            raise RuntimeError(f"subset {key} is not class-balanced: {counts}")

    info = {
        "fractions": fractions,
        "base_seed": int(base_seed),
        "per_class_train": per_class,
        "sizes": {key: len(indices) for key, indices in subsets.items()},
        "per_class_sizes": {
            key: len(indices) // 10 for key, indices in subsets.items()
        },
        "fingerprints": {
            key: sha256_json(indices) for key, indices in subsets.items()
        },
        "nested": True,
    }
    return subsets, info
