# -*- coding: utf-8 -*-
"""Stratified nested label subsets for Lab 4 E3."""
from __future__ import annotations

import math
import random
from collections import defaultdict


def build_label_subsets(
    train_indices: list[int],
    labels: list[int],
    fractions: list[float],
    seeds: list[int],
) -> dict:
    by_seed: dict[int, dict[str, list[int]]] = {}
    for seed in seeds:
        rng = random.Random(int(seed) + 20261111)
        per_class: dict[int, list[int]] = defaultdict(list)
        for index in train_indices:
            per_class[int(labels[int(index)])].append(int(index))
        for label in per_class:
            rng.shuffle(per_class[label])
        seed_subsets: dict[str, list[int]] = {}
        for fraction in sorted(float(x) for x in fractions):
            selected: list[int] = []
            for label in sorted(per_class):
                group = per_class[label]
                take = min(len(group), max(1, int(math.ceil(len(group) * fraction))))
                selected.extend(group[:take])
            seed_subsets[f"{fraction:g}"] = sorted(selected)
        by_seed[int(seed)] = seed_subsets
    return {"fractions": sorted(float(x) for x in fractions), "seeds": [int(x) for x in seeds], "subsets": by_seed}


def assert_nested(subsets: dict) -> None:
    fractions = subsets["fractions"]
    for seed, mapping in subsets["subsets"].items():
        previous: set[int] = set()
        for fraction in fractions:
            current = set(mapping[f"{fraction:g}"])
            if not previous.issubset(current):
                raise AssertionError(f"label subsets are not nested for seed {seed} at r={fraction}")
            previous = current
