# -*- coding: utf-8 -*-
"""Regression checks for the Lab 9 E2 shuffle summary."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.diagnostics.metrics import macro_f1

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "实验结果/实验9/分析"
E2 = ANALYSIS / "E2.json"
DETAILS = ANALYSIS / "E2_shuffle_details.json"


def _load():
    if not E2.is_file() or not DETAILS.is_file():
        pytest.skip("Lab 9 E2 artifacts are not available")
    return json.loads(E2.read_text(encoding="utf-8")), json.loads(DETAILS.read_text(encoding="utf-8"))


def test_e2_permutation_is_a_derangement_of_all_test_clips():
    e2, details = _load()
    permutation = np.asarray(e2["shuffle"]["permutation"], dtype=np.int64)
    assert permutation.size == len(e2["shuffle"]["clip_ids"]) == 300
    assert np.array_equal(np.sort(permutation), np.arange(permutation.size))
    assert np.all(permutation != np.arange(permutation.size))
    assert e2["shuffle"]["fixed_points"] == 0
    assert details["permutation"] == e2["shuffle"]["permutation"]


def test_e2_model_level_shuffle_is_not_the_full_data_placeholder():
    e2, _ = _load()
    for name in ("early", "gated", "gated_dropout", "late"):
        model = e2["models"][name]
        assert model["M_shuffled_audio"] != pytest.approx(model["M_AV"], abs=1e-6)
        assert model["delta_shuffle_mean"] > 0.5
        assert 0.0 < model["shuffle_class_change_fraction"] <= 1.0


def test_e2_details_recompute_model_and_global_summaries():
    e2, details = _load()
    for name in ("early", "gated", "gated_dropout", "late"):
        payload = details["models"][name]
        full = np.asarray(payload["full_probs"], dtype=np.float64)
        shuffled = np.asarray(payload["shuffled_probs"], dtype=np.float64)
        labels = np.asarray(payload["labels"], dtype=np.int64)
        assert full.shape == shuffled.shape == (300, 8)
        recomputed_f1 = macro_f1(shuffled.argmax(1), labels, num_classes=8)
        assert recomputed_f1 == pytest.approx(e2["models"][name]["M_shuffled_audio"], abs=1e-6)
        recomputed_delta = float(np.abs(full - shuffled).sum(1).mean())
        assert recomputed_delta == pytest.approx(e2["models"][name]["delta_shuffle_mean"], abs=1e-6)
        changed = float((full.argmax(1) != shuffled.argmax(1)).mean())
        assert changed == pytest.approx(e2["models"][name]["shuffle_class_change_fraction"], abs=1e-6)
    gated = e2["shuffle"]["by_model"]["gated"]
    assert gated["delta_shuffle_mean"] == pytest.approx(e2["shuffle"]["delta_a_mean"], abs=1e-6)
    assert gated["class_change_fraction"] == pytest.approx(e2["shuffle"]["class_change_fraction"], abs=1e-6)


def test_e2_delta_shuffle_arrays_match_means():
    e2, _ = _load()
    for name in ("early", "gated", "gated_dropout", "late"):
        model = e2["models"][name]
        values = np.asarray(model.get("delta_shuffle"), dtype=np.float64)
        assert values.shape == (300,)
        assert np.all(values >= 0.0)
        assert np.any(values > 1e-12)
        assert values.mean() == pytest.approx(model["delta_shuffle_mean"], abs=1e-6)
        assert model["delta_shuffle_array_mean"] == pytest.approx(model["delta_shuffle_mean"], abs=1e-6)
