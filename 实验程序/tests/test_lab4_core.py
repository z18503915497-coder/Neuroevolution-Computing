# -*- coding: utf-8 -*-
"""Mandatory Lab 4 tests: views, NT-Xent, gradient, probe, rank, subsets."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.analysis.label_efficiency import assert_nested, build_label_subsets
from src.diagnostics.representation import effective_rank
from src.evaluation.knn import knn_accuracy
from src.evaluation.linear_probe import train_linear_probe
from src.lab4_data import load_cal_split
from src.ssl.augmentations import build_view_transform
from src.ssl.losses import nt_xent
from src.ssl.simclr import SSLResNet18
from src.ssl.views import TwoViewDataset, make_two_view_dataset, worker_init


class _FakeImages(Dataset):
    def __init__(self, count: int = 16):
        self.count = count
        self.images = []
        rng = np.random.RandomState(0)
        for _ in range(count):
            self.images.append(Image.fromarray(rng.randint(0, 255, (32, 32, 3), dtype=np.uint8)))

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        return self.images[index], index % 10


def test_two_views_shape_and_difference():
    base = _FakeImages()
    identity = build_view_transform([], mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    dataset = TwoViewDataset(base, list(range(len(base))), identity)
    view1, view2, label, index = dataset[0]
    assert view1.shape == (3, 32, 32)
    assert torch.equal(view1, view2)
    assert label == 0 and index == 0

    augmented = make_two_view_dataset(
        base,
        list(range(len(base))),
        [{"name": "random_resized_crop", "p": 1.0, "scale": [0.5, 1.0]}],
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    )
    view1, view2, _, _ = augmented[0]
    assert not torch.equal(view1, view2)

    loader = DataLoader(augmented, batch_size=4, num_workers=2, worker_init_fn=worker_init)
    v1, v2, _, _ = next(iter(loader))
    assert v1.shape == (4, 3, 32, 32)
    assert not torch.equal(v1, v2)


def test_nt_xent_known_values_and_tau_001():
    count = 4
    identical = torch.ones(count, 3)
    loss, negatives, positive, negative = nt_xent(identical, identical, tau=0.5)
    assert negatives == 2 * count - 2
    assert abs(float(loss) - math.log(2 * count - 1)) < 1e-5
    assert abs(float(positive) - 1.0) < 1e-6
    assert abs(float(negative) - 1.0) < 1e-6

    orthogonal = torch.eye(count)
    loss, _, positive, negative = nt_xent(orthogonal, orthogonal, tau=0.5)
    expected = math.log(1.0 + (2 * count - 2) * math.exp(-1.0 / 0.5))
    assert abs(float(loss) - expected) < 1e-5
    assert abs(float(positive) - 1.0) < 1e-6
    assert abs(float(negative) - 0.0) < 1e-6

    small, _, _, _ = nt_xent(orthogonal, orthogonal, tau=0.01)
    assert torch.isfinite(small)


def test_nt_xent_gradient_matches_equation_4_6():
    torch.manual_seed(0)
    count = 4
    dim = 3
    tau = 0.5
    z1 = torch.randn(count, dim)
    z2 = torch.randn(count, dim)
    z = torch.cat([z1, z2], dim=0).requires_grad_(True)
    zhat = F.normalize(z, dim=1)
    zhat.retain_grad()
    logits = zhat @ zhat.t() / tau
    mask = torch.eye(2 * count, dtype=torch.bool)
    logits = logits.masked_fill(mask, float("-inf"))
    targets = (torch.arange(2 * count) + count) % (2 * count)
    log_probabilities = F.log_softmax(logits, dim=1)
    index = 0
    loss_i = -log_probabilities[index, targets[index]]
    loss_i.backward()
    gradient = zhat.grad[index]

    probabilities = F.softmax(logits[index], dim=0)
    target = int(targets[index])
    expected = (probabilities[target] - 1.0) * zhat[target]
    for candidate in range(2 * count):
        if candidate in (index, target):
            continue
        expected = expected + probabilities[candidate] * zhat[candidate]
    expected = expected / tau
    assert torch.allclose(gradient, expected, atol=1e-5)


def test_probe_does_not_change_encoder_and_knn_uses_train_only():
    torch.manual_seed(0)
    encoder = SSLResNet18(width=2)
    encoder.eval()
    before = copy.deepcopy(encoder.state_dict())
    with torch.no_grad():
        features = encoder.forward_features(torch.randn(64, 3, 32, 32))
    labels = torch.arange(64) % 10
    train_linear_probe(
        features[:32],
        labels[:32],
        features[32:48],
        labels[32:48],
        features[48:],
        labels[48:],
        epochs=3,
        batch_size=16,
        weight_decay_grid=(1e-4,),
    )
    after = encoder.state_dict()
    for key in before:
        assert torch.equal(before[key], after[key]), key

    train_features = torch.randn(40, 8)
    train_labels = torch.arange(40) % 10
    test_features = torch.randn(12, 8)
    test_labels = torch.arange(12) % 10
    result = knn_accuracy(train_features, train_labels, test_features, test_labels, k=5, tau=0.07)
    assert result["count"] == 12
    assert 0.0 <= result["accuracy"] <= 1.0


def test_effective_rank_cases_and_identity_4_9():
    vector = torch.arange(1.0, 9.0)
    rank_one = torch.outer(torch.arange(1.0, 21.0), vector)
    stats = effective_rank(rank_one)
    assert abs(stats["effective_rank"] - 1.0) < 1e-4

    torch.manual_seed(0)
    gaussian = torch.randn(4000, 20)
    stats = effective_rank(gaussian)
    assert stats["effective_rank"] >= 0.9 * 20

    identical = torch.ones(50, 10)
    stats = effective_rank(identical)
    assert stats["collapse_scale"] is True
    assert stats["effective_rank"] is None

    z = torch.randn(200, 16)
    zhat = F.normalize(z, dim=1)
    mean = zhat.mean(dim=0, keepdim=True)
    centered = zhat - mean
    trace = float((centered.t() @ centered / (zhat.shape[0] - 1)).trace())
    expected = zhat.shape[0] / (zhat.shape[0] - 1) * (1.0 - float(mean.pow(2).sum()))
    assert abs(trace - expected) < 1e-5


def test_label_subsets_are_stratified_nested_and_cal_is_blocked():
    train_indices = list(range(1000))
    labels = [index % 10 for index in train_indices]
    subsets = build_label_subsets(train_indices, labels, [0.01, 0.1, 1.0], [1, 2, 3])
    assert_nested(subsets)
    for seed in (1, 2, 3):
        small = subsets["subsets"][seed]["0.01"]
        counts = [sum(1 for index in small if labels[index] == label) for label in range(10)]
        assert len(set(counts)) == 1
        assert len(subsets["subsets"][seed]["1"]) == 1000
    with pytest.raises(PermissionError):
        load_cal_split()
