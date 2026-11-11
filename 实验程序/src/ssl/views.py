# -*- coding: utf-8 -*-
"""Two-view and indexed CIFAR-10 datasets for Lab 4."""
from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import Dataset

from .augmentations import build_eval_transform, build_view_transform


class IndexedDataset(Dataset):
    def __init__(self, base: Dataset, indices: list[int], transform):
        self.base = base
        self.indices = [int(index) for index in indices]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        index = self.indices[position]
        image, label = self.base[index]
        return self.transform(image), int(label), int(index)


class TwoViewDataset(Dataset):
    def __init__(self, base: Dataset, indices: list[int], transform):
        self.base = base
        self.indices = [int(index) for index in indices]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        index = self.indices[position]
        image, label = self.base[index]
        view1 = self.transform(image)
        view2 = self.transform(image)
        return view1, view2, int(label), int(index)


def worker_init(worker_id: int) -> None:
    seed = (torch.initial_seed() + int(worker_id)) % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def make_two_view_dataset(
    base: Dataset,
    indices: list[int],
    specs: list[dict],
    *,
    mean: tuple[float, ...],
    std: tuple[float, ...],
) -> TwoViewDataset:
    return TwoViewDataset(base, indices, build_view_transform(specs, mean=mean, std=std))


def make_eval_dataset(
    base: Dataset,
    indices: list[int],
    *,
    mean: tuple[float, ...],
    std: tuple[float, ...],
) -> IndexedDataset:
    return IndexedDataset(base, indices, build_eval_transform(mean=mean, std=std))
