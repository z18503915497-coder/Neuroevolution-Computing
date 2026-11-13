# -*- coding: utf-8 -*-
"""Six mandatory Lab 9 tests plus boundary checks on synthetic data."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.data.ravdess import (
    assign_roles,
    build_actor_split,
    parse_clip_id,
    validate_clip_roles,
    verify_actor_split,
)
from src.diagnostics.contribution import contribution_summary
from src.diagnostics.metrics import macro_f1
from src.models.audio_cnn import AudioCNN
from src.multimodal.alignment import (
    alignment_windows,
    sequence_mask,
    verify_no_overlap_or_gap,
)
from src.multimodal.corruptions import (
    add_audio_noise,
    apply_video_corruption,
    drop_video_frames,
    measure_snr_db,
    time_mask_spectrogram,
)
from src.multimodal.fusion import (
    EarlyFusion,
    GatedFusion,
    LateFusion,
    head_parameter_count,
    nearest_head_width,
    select_late_lambda,
)
from src.multimodal.modality_mask import (
    apply_modality_mask,
    sample_modality_dropout,
    temporal_mean,
)
from src.multimodal.pairs import (
    assert_metric_defined,
    build_pairs,
    derangement,
    evaluate_protocol_b,
    verify_derangement,
)


def test_1_actor_split_and_clip_roles_are_consistent():
    split = build_actor_split()
    info = verify_actor_split(split["assignment"])
    assert info["actors_total"] == 24
    assert info["actor_counts"] == {"train": 14, "val": 3, "cal": 2, "test": 5}
    assert info["gender"]["train"] == {"male": 7, "female": 7}
    clips = []
    for actor in range(1, 25):
        for index in range(60):
            clips.append({"clip_id": f"01-01-{index % 8 + 1:02d}-01-01-01-{actor:02d}",
                          "actor": actor, "label": index % 8})
    clips = assign_roles(clips, split)
    validated = validate_clip_roles(clips, split)
    assert validated["clip_counts"] == {"train": 840, "val": 180, "cal": 120, "test": 300}
    assert validated["same_actor_same_role"] is True
    parsed = parse_clip_id("01-01-05-02-01-02-12.mp4")
    assert parsed["modality"] == 1 and parsed["vocal_channel"] == 1
    assert parsed["label"] == 4 and parsed["actor"] == 12


def test_2_alignment_windows_and_padding():
    video = np.arange(0, 1.0, 0.2)
    audio = np.arange(0, 1.0, 0.01)
    windows = alignment_windows(video, audio, fs=16000, window_sec=0.2)
    verify_no_overlap_or_gap(windows, len(audio))
    for left, right in zip(windows[:-1], windows[1:]):
        if left.size and right.size:
            assert int(right[0]) == int(left[-1]) + 1
    features = torch.tensor([[[1.0], [2.0], [1000.0]], [[3.0], [5.0], [1000.0]]])
    mask = torch.tensor([[True, True, False], [True, False, False]])
    means = temporal_mean(features, mask)
    assert torch.allclose(means, torch.tensor([[1.5], [3.0]]))
    assert sequence_mask(np.array([3, 1]), max_length=3).tolist() == [
        [True, True, True], [True, False, False]
    ]


def test_3_mask_ignores_missing_input_and_keeps_present_modality():
    torch.manual_seed(0)
    model = EarlyFusion(4, 5, 6, 3).eval()
    visual = torch.randn(2, 3, 4)
    audio = torch.randn(2, 4, 5)
    mask_v = torch.tensor([True, True])
    mask_a = torch.tensor([False, True])
    with torch.no_grad():
        base = model(visual, audio, mask_v, mask_a).logits
        random_audio = model(visual, torch.randn_like(audio), mask_v, mask_a).logits
        changed_visual = model(torch.randn_like(visual), audio, mask_v, mask_a).logits
    assert torch.allclose(base[0], random_audio[0], atol=1e-6)
    assert not torch.allclose(base[0], changed_visual[0], atol=1e-6)
    assert not torch.allclose(base[1], random_audio[1], atol=1e-6)
    with pytest.raises(ValueError):
        apply_modality_mask(visual.mean(1), audio.mean(1),
                            torch.tensor([False]), torch.tensor([False]))


def test_4_gate_and_late_boundaries_match_branches():
    torch.manual_seed(1)
    visual = torch.randn(2, 3, 4)
    audio = torch.randn(2, 4, 5)
    mask_v = torch.ones(2, dtype=torch.bool)
    mask_a = torch.ones(2, dtype=torch.bool)
    model = GatedFusion(4, 5, 6, 7, 3, gate_type="scalar").eval()
    with torch.no_grad():
        model.gate_layer.weight.zero_()
        model.gate_layer.bias.fill_(20.0)
        out_video = model(visual, audio, mask_v, mask_a).logits
        zv = visual.mean(dim=1)
        expected_video = model.head(torch.tanh(model.visual_proj(zv)))
        model.gate_layer.bias.fill_(-20.0)
        out_audio = model(visual, audio, mask_v, mask_a).logits
        za = audio.mean(dim=1)
        expected_audio = model.head(torch.tanh(model.audio_proj(za)))
    assert torch.allclose(out_video, expected_video, atol=1e-5)
    assert torch.allclose(out_audio, expected_audio, atol=1e-5)

    p_v = torch.tensor([[0.8, 0.2], [0.1, 0.9]])
    p_a = torch.tensor([[0.3, 0.7], [0.6, 0.4]])
    late_one = LateFusion(1.0).combine(p_v, p_a, mask_v, mask_a)
    late_zero = LateFusion(0.0).combine(p_v, p_a, mask_v, mask_a)
    late_half = LateFusion(0.5).combine(p_v, p_a, mask_v, mask_a)
    assert torch.allclose(late_one, p_v)
    assert torch.allclose(late_zero, p_a)
    assert torch.allclose(late_half.sum(-1), torch.ones(2))
    selection = select_late_lambda(p_v, p_a, torch.tensor([0, 1]))
    assert any(abs(record["lambda"] - 0.5) < 1e-12 for record in selection["grid"])


def test_5_audio_free_model_has_zero_audio_contribution_and_derangement():
    torch.manual_seed(2)
    dv, da = 4, 5
    model = EarlyFusion(dv, da, 6, 3).eval()
    with torch.no_grad():
        model.head.net[0].weight[:, dv:] = 0.0
    visual = torch.randn(4, 3, dv)
    audio = torch.randn(4, 4, da)
    labels = torch.tensor([0, 1, 2, 0])
    mask_v = torch.ones(4, dtype=torch.bool)
    mask_a = torch.ones(4, dtype=torch.bool)
    with torch.no_grad():
        full = model(visual, audio, mask_v, mask_a).probs
        no_audio = model(visual, audio, mask_v, torch.zeros_like(mask_a)).probs
        no_video = model(visual, audio, torch.zeros_like(mask_v), mask_a).probs
        shuffled = model(visual, torch.roll(audio, 1, 0), mask_v, mask_a).probs
    summary = contribution_summary(full, no_audio, no_video, shuffled, labels)
    assert summary["delta_a_mean"] == pytest.approx(0.0, abs=1e-7)
    assert summary["Ra"] == pytest.approx(0.0, abs=1e-7)
    permutation = derangement(10, seed=3)
    verify_derangement(permutation)
    assert np.all(permutation != np.arange(10))


def test_6_snr_identity_and_forbidden_metrics():
    torch.manual_seed(4)
    waveform = torch.randn(16000)
    clean = add_audio_noise(waveform, None, seed=1)
    assert clean["identity"] and torch.equal(clean["waveform"], waveform)
    noisy = add_audio_noise(waveform, 10.0, seed=1)
    measured = float(noisy["measured_snr_db"])
    assert abs(measured - 10.0) <= 0.1
    spectrogram = torch.randn(64, 100)
    masked = time_mask_spectrogram(spectrogram, num_masks=2, max_width=8, seed=1)
    assert torch.equal(masked["spectrogram"], spectrogram) is False
    identity = time_mask_spectrogram(spectrogram, num_masks=0, max_width=8, seed=1)
    assert identity["identity"] and torch.equal(identity["spectrogram"], spectrogram)
    frames = torch.rand(5, 3, 8, 8)
    dropped, keep = drop_video_frames(frames, drop_prob=0.9, seed=1)
    assert dropped.shape == frames.shape and bool(keep.any())
    corrupted = apply_video_corruption(frames, name="gaussian_blur", severity=0, seed=1)
    assert torch.equal(corrupted["frames"], frames)
    for metric in ("accuracy", "macro_f1", "ece", "risk"):
        with pytest.raises(ValueError):
            assert_metric_defined("b", metric)
    assert_metric_defined("b", "conf")
    rv = evaluate_protocol_b([0, 1], [0, 1], [2, 2],
                             confidence=np.array([0.9, 0.8]), delta=np.array([0.1, 0.2]))
    assert rv["rv"] + rv["ra"] + rv["r0"] == pytest.approx(1.0)


def test_audio_cnn_shape_and_parameter_matching():
    model = AudioCNN(num_classes=8, visual_dim=128).eval()
    waveform = torch.randn(1, 56000)
    with torch.no_grad():
        mel = model.log_mel(waveform)
        features, mask = model.forward_features(waveform)
        logits = model(waveform)
    assert mel.shape == (1, 1, 64, 351)
    assert features.shape[0] == 1 and features.shape[2] == 128
    assert mask.shape == features.shape[:2]
    assert model.feature_step_samples == 640
    assert logits.shape == (1, 8)
    target = head_parameter_count(4, 6, 3)
    nearest = nearest_head_width(target, 4, 3)
    assert nearest["within_one_percent"] is True
    assert nearest["parameters"] == target


def test_pairs_are_cross_actor_and_protocol_b_has_no_accuracy():
    clips = []
    for actor in range(1, 6):
        for label in range(3):
            clips.append({"clip_id": f"c-{actor}-{label}", "actor": actor, "label": label})
    pairs = build_pairs(clips, seed=7, min_pairs=2)
    for pair in pairs["protocol_a"] + pairs["protocol_b"]:
        assert pair["actor_i"] != pair["actor_j"]
    for pair in pairs["protocol_a"]:
        assert pair["label_i"] == pair["label_j"]
    for pair in pairs["protocol_b"]:
        assert pair["label_i"] != pair["label_j"]
    with pytest.raises(ValueError):
        build_pairs(clips[:3], seed=7, min_pairs=2)


def test_macro_f1_and_modality_dropout_distribution():
    labels = np.array([0, 0, 1, 1])
    prediction = np.array([0, 0, 1, 0])
    assert 0.0 <= macro_f1(prediction, labels, num_classes=2) <= 1.0
    rng = np.random.default_rng(0)
    counts = {"both": 0, "video": 0, "audio": 0}
    for _ in range(20000):
        mask_v, mask_a = sample_modality_dropout(rng, 0.5)
        if mask_v and mask_a:
            counts["both"] += 1
        elif mask_v:
            counts["video"] += 1
        else:
            counts["audio"] += 1
    assert abs(counts["both"] / 20000 - 0.5) < 0.03
    assert abs(counts["video"] / 20000 - 0.25) < 0.03
    assert abs(counts["audio"] / 20000 - 0.25) < 0.03
