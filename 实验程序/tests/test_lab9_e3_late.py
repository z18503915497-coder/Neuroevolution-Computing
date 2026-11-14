# -*- coding: utf-8 -*-
"""Regression checks for the Lab 9 E3 late branch at the PDF-required λ=1/2."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.diagnostics.metrics import accuracy, auroc, macro_f1

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "实验结果/实验9/分析"
E3 = ANALYSIS / "E3.json"
PAIRS = ANALYSIS / "E3_pairs.json"
LATE = ANALYSIS / "E3_late_lambda05.json"
CORRECTION = ANALYSIS / "E3_correction.json"


def _load():
    for path in (E3, PAIRS, LATE, CORRECTION):
        if not path.is_file():
            pytest.skip("Lab 9 E3 artifacts are not available")
    return (
        json.loads(E3.read_text(encoding="utf-8")),
        json.loads(PAIRS.read_text(encoding="utf-8")),
        json.loads(LATE.read_text(encoding="utf-8")),
        json.loads(CORRECTION.read_text(encoding="utf-8")),
    )


def test_e3_late_uses_lambda_half_and_is_documented():
    e3, _, late, correction = _load()
    assert e3["late_lambda"] == 0.5
    assert e3["late_lambda_previous"] == 0.1
    assert late["lambda"] == 0.5
    assert correction["no_retraining"] is True
    assert correction["no_pair_resampling"] is True
    assert correction["early_gated_unchanged"] is True


def test_e3_pairs_are_cross_actor_with_required_labels():
    _, pairs, _, _ = _load()
    assert len(pairs["protocol_a"]) == 200
    assert len(pairs["protocol_b"]) == 200
    for pair in pairs["protocol_a"]:
        assert pair["actor_i"] != pair["actor_j"]
        assert pair["label_i"] == pair["label_j"]
    for pair in pairs["protocol_b"]:
        assert pair["actor_i"] != pair["actor_j"]
        assert pair["label_i"] != pair["label_j"]


def test_e3_late_metrics_recompute_from_saved_probabilities():
    e3, pairs, late, _ = _load()
    p_a = np.asarray(late["protocol_a"]["probs"])
    p_b = np.asarray(late["protocol_b"]["probs"])
    original = np.asarray(late["original"]["probs"])
    y_a = np.asarray(late["protocol_a"]["label_i"])
    y_b_i = np.asarray(late["protocol_b"]["label_i"])
    y_b_j = np.asarray(late["protocol_b"]["label_j"])
    index_a = np.asarray([pair["i"] for pair in pairs["protocol_a"]])
    index_b = np.asarray([pair["i"] for pair in pairs["protocol_b"]])
    pred_a = p_a.argmax(1)
    pred_b = p_b.argmax(1)
    conf_a = p_a.max(1)
    conf_b = p_b.max(1)
    delta_a = np.abs(p_a - original[index_a]).sum(1)
    delta_b = np.abs(p_b - original[index_b]).sum(1)
    stored = e3["models"]["late"]
    assert accuracy(pred_a, y_a) == pytest.approx(stored["protocol_a"]["accuracy"], abs=1e-6)
    assert macro_f1(pred_a, y_a, num_classes=8) == pytest.approx(
        stored["protocol_a"]["macro_f1"], abs=1e-6
    )
    assert float((pred_b == y_b_i).mean()) == pytest.approx(stored["protocol_b"]["rv"], abs=1e-6)
    assert float((pred_b == y_b_j).mean()) == pytest.approx(stored["protocol_b"]["ra"], abs=1e-6)
    assert float(conf_b.mean()) == pytest.approx(stored["protocol_b"]["conf"], abs=1e-6)
    assert float(delta_b.mean()) == pytest.approx(stored["protocol_b"]["delta"], abs=1e-6)
    same = np.concatenate([np.zeros(200), np.ones(200)])
    assert auroc(np.concatenate([1 - conf_a, 1 - conf_b]), same) == pytest.approx(
        stored["protocol_c"]["confidence"]["auroc"], abs=1e-6
    )
    assert auroc(np.concatenate([delta_a, delta_b]), same) == pytest.approx(
        stored["protocol_c"]["delta_a"]["auroc"], abs=1e-6
    )
