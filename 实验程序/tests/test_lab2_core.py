from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import nn

from src.data.augmentations import A0, A1, build_train_transform, compute_train_stats
from src.data.regimes import build_nested_subsets
from src.diagnostics.corruptions import CORRUPTIONS, apply_corruption
from src.models.vision import ResNet8, ViTTiny
from src.profiling.model_profiler import _conv_macs, profile_model

PROGRAM_ROOT = Path(__file__).resolve().parents[1]


# ---------- PDF test 1: patches, sequence length, reconstruction ----------
def test_patch_count_sequence_and_reconstruction():
    model = ViTTiny()
    images = torch.rand(2, 3, 32, 32)
    patches = model.patchify(images)
    assert patches.shape[1] == (32 // 4) ** 2 == 64
    assert model.sequence_length() == 65
    reconstruct = model.unpatchify(patches)
    assert torch.equal(reconstruct, images)


# ---------- PDF test 2: unified interface, profiler does not change parameters ----------
def test_model_interfaces_and_profiler_preserves_parameters():
    images = torch.rand(2, 3, 32, 32)
    for model in (ResNet8(), ViTTiny()):
        logits = model(images)
        assert logits.shape == (2, 10)
        feats = model.forward_features(images)
        assert feats.ndim == 2 and feats.shape[0] == 2
        feats_inter, layers = model.forward_features(images, return_intermediate=True)
        assert torch.equal(feats_inter, feats)
        assert len(layers) >= 1
        info = profile_model(model, "cpu")
        assert info["parameters_unchanged_by_profiler"] is True
        assert info["cm_relative_error"] <= 0.01
    res = profile_model(ResNet8(), "cpu")
    vit = profile_model(ViTTiny(), "cpu")
    ratio = abs(res["num_parameters"] - vit["num_parameters"]) / res["num_parameters"]
    assert ratio <= 0.20


# ---------- PDF test 3: single conv MACs equals formula (2.6) ----------
def test_single_conv_macs_formula():
    conv = nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1)
    inputs = torch.rand(1, 8, 12, 12)
    with torch.no_grad():
        output = conv(inputs)
    assert output.shape[-2:] == (6, 6)
    expected = 6 * 6 * 16 * 8 * 3 * 3
    assert _conv_macs(conv, output) == expected


# ---------- PDF test 4: nested reproducible balanced subsets, exact S steps ----------
def test_nested_subsets_reproducible_balanced():
    labels = [index % 10 for index in range(43000)]
    indices = list(range(43000))
    fractions = [0.05, 0.1, 0.25, 0.5, 1.0]
    first, info = build_nested_subsets(indices, labels, fractions, 1071358815)
    second, info2 = build_nested_subsets(indices, labels, fractions, 1071358815)
    assert info["fingerprints"] == info2["fingerprints"]
    assert info["sizes"]["0.05"] == 2150
    keys = ["0.05", "0.1", "0.25", "0.5", "1"]
    for smaller, larger in zip(keys, keys[1:]):
        assert set(first[smaller]).issubset(set(first[larger]))
    for key in keys:
        counts = {}
        for index in first[key]:
            counts[labels[index]] = counts.get(labels[index], 0) + 1
        assert len(set(counts.values())) == 1


def test_training_run_makes_exactly_s_steps():
    out_root = "实验数据/缓存/pytest_lab2_runs"
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "src.train_lab2",
        "--config",
        "configs/lab2_e1.yaml",
        "--set",
        "train.steps=4",
        "--set",
        "lab2.fraction=0.05",
        "--set",
        "train.evaluate_test=false",
        "--set",
        "train.log_every_steps=1",
        f"--set",
        f"experiment.output_root={out_root}",
    ]
    result = subprocess.run(cmd, cwd=PROGRAM_ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=240)
    assert result.returncode == 0, result.stderr[-2000:]
    root = PROGRAM_ROOT.parent / out_root
    runs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
    summary = json.loads((runs[-1] / "summary.json").read_text(encoding="utf-8"))
    steps = [json.loads(line) for line in (runs[-1] / "train_steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert summary["steps"] == 4
    assert len(steps) == 4
    assert steps[-1]["step"] == 4


# ---------- PDF test 5: A0 deterministic ----------
def test_a0_policy_deterministic():
    image = Image.fromarray((torch.rand(32, 32, 3).numpy() * 255).astype("uint8"))
    mean, std = [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]
    a0 = build_train_transform(A0, mean, std)
    first = a0(image)
    second = a0(image)
    assert torch.equal(first, second)
    a1 = build_train_transform(A1, mean, std)
    samples = [a1(image) for _ in range(6)]
    assert any(not torch.equal(samples[0], other) for other in samples[1:])


# ---------- PDF test 6: corruptions keep labels, s=0 identity, deterministic seeds ----------
def test_corruptions_identity_labels_and_determinism():
    image = torch.rand(3, 32, 32)
    for name in CORRUPTIONS:
        level0 = apply_corruption(image, name, 0, seed=11, index=3)
        assert torch.equal(level0, image)
        first = apply_corruption(image, name, 2, seed=11, index=3)
        second = apply_corruption(image, name, 2, seed=11, index=3)
        assert torch.equal(first, second)
        assert first.shape == image.shape
        assert float(first.min()) >= 0.0 and float(first.max()) <= 1.0
    different_seed = apply_corruption(image, "gaussian_noise", 2, seed=12, index=3)
    same_seed = apply_corruption(image, "gaussian_noise", 2, seed=11, index=3)
    assert not torch.equal(different_seed, same_seed)


# ---------- Extra leakage/consistency tests ----------
def test_subset_stays_inside_train_role_and_never_overlaps_val():
    labels = [index % 10 for index in range(43000)]
    train_role = list(range(43000))
    subsets, _ = build_nested_subsets(train_role, labels, [0.05, 1.0], 1071358815)
    assert set(subsets["1"]).issubset(set(train_role))
    val_role = set(range(43000, 48000))
    assert not (set(subsets["1"]) & val_role)


def test_vit_patch_grid_matches_tokens():
    model = ViTTiny(patch_size=4)
    assert model.num_patches == 64
    assert model.patchify(torch.rand(1, 3, 32, 32)).shape == (1, 64, 48)
