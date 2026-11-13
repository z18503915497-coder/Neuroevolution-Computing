# -*- coding: utf-8 -*-
"""Mandatory Lab 8 tests from section 11 and core reliability invariants."""
from __future__ import annotations

import inspect
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from src.corruptions.image import CORRUPTIONS, apply_corruption
from src.reliability.calibration import TemperatureScaler
from src.reliability.evaluator import evaluate_classification
from src.reliability.metrics import classification_metrics, ece, softmax
from src.reliability.ood import aupr, auroc, detection_metrics, fpr_at_95
from src.reliability.selective import aurc, oracle_aurc, risk_at_coverage, risk_coverage, selective_risk
from src.reliability.uncertainty import entropy_uncertainty, margin_uncertainty, msp_uncertainty


class _Tiny(nn.Module):
    def __init__(self, in_features: int = 3 * 8 * 8, classes: int = 10):
        super().__init__()
        self.fc = nn.Linear(in_features, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.flatten(1))


def _synthetic_logits(seed: int = 7, n: int = 100_000) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    confidence = 0.2 + 0.8 * torch.rand(n, generator=generator)
    correct = torch.rand(n, generator=generator) < confidence
    classes = 10
    logits = torch.log((1.0 - confidence) / (classes - 1)).unsqueeze(1).repeat(1, classes)
    logits[:, 0] = torch.log(confidence)
    labels = torch.where(correct, torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.long))
    return logits, labels


def test_lab8_softmax_and_temperature_preserve_classes() -> None:
    generator = torch.Generator().manual_seed(11)
    logits = torch.randn(64, 10, generator=generator) * 3
    probs = softmax(logits)
    assert torch.allclose(probs.sum(dim=1), torch.ones(64), atol=1e-5)
    scaler = TemperatureScaler()
    assert torch.allclose(scaler.transform(logits), logits)
    for temperature in (0.5, 2.0, 10.0):
        scaler.log_temperature = math.log(temperature)
        scaled = scaler.transform(logits)
        assert torch.equal(logits.argmax(1), scaled.argmax(1))
        assert torch.allclose(softmax(scaled).sum(dim=1), torch.ones(64), atol=1e-5)


def test_lab8_ece_synthetic_calibration_and_bias() -> None:
    logits, labels = _synthetic_logits()
    calibrated = ece(logits, labels, M=15)
    assert calibrated["value"] <= 0.01
    # Make P(correct) = confidence - 0.1 for the fixed predicted class 0.
    generator = torch.Generator().manual_seed(19)
    confidence = softmax(logits).max(dim=1).values
    correct = torch.rand(labels.numel(), generator=generator) < (confidence - 0.1)
    biased = torch.where(correct, torch.zeros_like(labels), torch.ones_like(labels))
    biased_ece = ece(logits, biased, M=15)
    assert abs(biased_ece["value"] - 0.1) <= 0.01


def test_lab8_ece_reports_empty_bins_and_binning() -> None:
    generator = torch.Generator().manual_seed(23)
    logits = torch.randn(5, 3, generator=generator)
    labels = torch.randint(0, 3, (5,), generator=generator)
    result = ece(logits, labels, M=50)
    assert result["M"] == 50 and result["scheme"] == "equal_width"
    assert result["num_empty_bins"] > 0
    assert sum(bin_["count"] for bin_ in result["bins"]) == 5
    mass = ece(logits, labels, M=3, scheme="equal_mass")
    assert sum(bin_["count"] for bin_ in mass["bins"]) == 5


def test_lab8_calibrator_rejects_non_val_and_ood_metrics() -> None:
    logits, labels = _synthetic_logits(n=200)
    scaler = TemperatureScaler()
    ids = [f"val:{index}" for index in range(200)]
    with pytest.raises(ValueError):
        scaler.fit(logits, labels, [f"test:{index}" for index in range(200)])
    with pytest.raises(ValueError):
        scaler.fit(logits, labels, ids[:199] + ["test:999"])
    with pytest.raises(ValueError):
        scaler.fit(logits, labels, ids, val_ids=ids[:199])
    scaler.fit(logits, labels, ids)
    assert 0.0 < scaler.temperature
    with pytest.raises(ValueError):
        evaluate_classification(logits, labels, ood_flags=[True] + [False] * 199)
    parameters = inspect.signature(detection_metrics).parameters
    assert "labels" not in parameters and "class_labels" not in parameters


def test_lab8_corruptions_identity_determinism_and_range() -> None:
    generator = torch.Generator().manual_seed(29)
    image = torch.rand(3, 32, 32, generator=generator)
    for name in CORRUPTIONS:
        identity = apply_corruption(image, name, 0, seed=123, index=4)
        assert torch.equal(identity, image)
        first = apply_corruption(image, name, 3, seed=123, index=4)
        second = apply_corruption(image, name, 3, seed=123, index=4)
        assert torch.equal(first, second)
        assert first.shape == image.shape
        assert float(first.min()) >= 0.0 and float(first.max()) <= 1.0


def test_lab8_attacks_project_and_do_not_change_parameters() -> None:
    from src.attacks.fgsm import fgsm_attack
    from src.attacks.pgd import pgd_attack, project_ball_and_box

    generator = torch.Generator().manual_seed(31)
    model = _Tiny()
    model.eval()
    images = torch.rand(4, 3, 8, 8, generator=generator)
    labels = torch.randint(0, 10, (4,), generator=generator)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    adv, info = fgsm_attack(model, images, labels, 8)
    assert info["within_eps"] and info["in_unit_interval"]
    assert model.training is False
    adv_pgd, info_pgd = pgd_attack(model, images, labels, 8, steps=3, restarts=2, seed=5)
    assert info_pgd["within_eps"] and info_pgd["in_unit_interval"]
    assert model.training is False
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name]), name
    zero, zero_info = fgsm_attack(model, images, labels, 0)
    assert torch.equal(zero, images) and zero_info["within_eps"]
    random_values = torch.randn_like(images) * 2.0
    projected = project_ball_and_box(random_values, images, 8 / 255)
    difference = (projected - images).abs().flatten(1).max(dim=1).values
    assert bool((difference <= 8 / 255 + 1e-6).all())
    assert float(projected.min()) >= 0.0 and float(projected.max()) <= 1.0


def test_lab8_selective_coverage_aurc_and_oracle() -> None:
    generator = torch.Generator().manual_seed(37)
    uncertainty = torch.rand(200, generator=generator)
    correct = torch.rand(200, generator=generator) < 0.7
    curve = risk_coverage(uncertainty, correct)
    assert abs(curve["risks"][-1] - curve["error_rate"]) < 1e-12
    assert risk_at_coverage(uncertainty, correct, 0.0) is None
    assert abs(risk_at_coverage(uncertainty, correct, 1.0) - curve["error_rate"]) < 1e-12
    assert selective_risk(torch.zeros(200, dtype=torch.long), torch.zeros(200, dtype=torch.long),
                          torch.zeros(200, dtype=torch.bool)) is None
    assert oracle_aurc(correct) <= aurc(uncertainty, correct) + 1e-12
    for measure in (msp_uncertainty, entropy_uncertainty, margin_uncertainty):
        logits = torch.randn(50, 10, generator=generator)
        values = measure(logits)
        assert values.shape == (50,) and bool((values >= 0).all())


def test_lab8_ood_metrics_and_monotone_invariance() -> None:
    assert auroc(torch.zeros(10), torch.ones(10)) == 1.0
    assert auroc(torch.ones(10), torch.zeros(10)) == 0.0
    assert auroc(torch.ones(1), torch.ones(1)) == 0.5
    generator = torch.Generator().manual_seed(41)
    id_scores = torch.randn(100, generator=generator)
    ood_scores = torch.randn(100, generator=generator) + 1.5
    base = auroc(id_scores, ood_scores)
    transformed = auroc(torch.exp(id_scores), torch.exp(ood_scores))
    assert abs(base - transformed) < 1e-12
    assert aupr(torch.zeros(10), torch.ones(10)) == 1.0
    assert fpr_at_95(torch.zeros(10), torch.ones(10)) == 0.0
    result = detection_metrics(torch.cat([id_scores, ood_scores]),
                               [False] * 100 + [True] * 100)
    assert 0.0 <= result["auroc"] <= 1.0


def test_lab8_fpr95_threshold_reaches_target_tpr() -> None:
    from src.reliability.ood import fpr_at_95_details

    id_scores = torch.linspace(0.0, 1.0, 101)
    ood_scores = torch.linspace(0.5, 1.5, 101)
    details = fpr_at_95_details(id_scores, ood_scores)
    assert details["ood_tpr"] >= 0.95
    assert abs(details["threshold"] - 0.55) < 1e-6
    assert abs(details["id_fpr"] - 46.0 / 101.0) < 1e-12
    assert abs(details["ood_tpr"] - 96.0 / 101.0) < 1e-12

    tied = fpr_at_95_details(
        torch.tensor([0.1, 0.5, 0.5]), torch.tensor([0.5, 0.5, 0.5])
    )
    assert tied["threshold"] == 0.5
    assert tied["ood_tpr"] == 1.0
    assert abs(tied["id_fpr"] - 2.0 / 3.0) < 1e-12

    reversed_details = fpr_at_95_details(
        torch.tensor([1.0, 1.0]), torch.tensor([0.0, 0.0])
    )
    assert reversed_details["ood_tpr"] == 1.0
    assert reversed_details["id_fpr"] == 1.0
    constant = fpr_at_95_details(torch.tensor([0.5]), torch.tensor([0.5]))
    assert constant["ood_tpr"] == 1.0 and constant["id_fpr"] == 1.0


def test_lab8_ood_threshold_and_direction_boundaries() -> None:
    id_scores = torch.tensor([0.1, 0.9])
    ood_scores = torch.tensor([0.5, 0.6])
    assert auroc(id_scores, ood_scores) == 0.5
    assert abs(fpr_at_95(id_scores, ood_scores) - 0.5) < 1e-12
    assert auroc(torch.tensor([0.0, 0.1]), torch.tensor([0.9, 1.0])) == 1.0
    assert auroc(torch.tensor([0.9, 1.0]), torch.tensor([0.0, 0.1])) == 0.0
    assert aupr(torch.tensor([0.0, 0.0]), torch.tensor([1.0, 1.0])) == 1.0
    reversed_aupr = aupr(torch.tensor([1.0, 1.0]), torch.tensor([0.0, 0.0]))
    assert 0.0 < reversed_aupr < 1.0
    with pytest.raises(ValueError):
        detection_metrics(torch.tensor([0.5]), torch.tensor([False]))
    result = detection_metrics(torch.tensor([0.1, 0.9]), torch.tensor([False, True]))
    assert result["id_count"] == 1 and result["ood_count"] == 1


def test_lab8_svhn_loader_contract() -> None:
    from src.lab8_common import load_lab8_config, load_svhn_test

    config = load_lab8_config("configs/lab8_profile.yaml")
    loaded = load_svhn_test(config)
    if not loaded["available"]:
        pytest.skip("SVHN npz is not present in this checkout")
    assert len(loaded["dataset"]) == 26032
    image, label = loaded["dataset"][0]
    assert image.shape == (3, 32, 32)
    assert float(image.min()) >= 0.0 and float(image.max()) <= 1.0
    assert label == -1
    assert loaded["info"]["md5"] == "eb5a983be6a315427106f1b164d9cef3"


def test_lab8_profile_contains_undefined_for_unavailable_ood() -> None:
    from src.analysis.reliability_profile import build_reliability_profile

    generator = torch.Generator().manual_seed(43)
    val_logits = torch.randn(60, 10, generator=generator)
    test_logits = torch.randn(80, 10, generator=generator)
    val_labels = torch.randint(0, 10, (60,), generator=generator)
    test_labels = torch.randint(0, 10, (80,), generator=generator)
    corruption = {severity: {"logits": test_logits, "labels": test_labels} for severity in range(6)}
    profile = build_reliability_profile(
        model={"run_id": "test"},
        clean_val={"logits": val_logits, "labels": val_labels},
        clean_test={"logits": test_logits, "labels": test_labels},
        corruption_t1=corruption,
        corruption_tstar=corruption,
        ood={"svhn": {"available": False}},
        temperature=1.5,
    )
    assert profile["undefined"]
    assert any(entry["data"] == "svhn" for entry in profile["undefined"])
    assert profile["clean"]["test_t1"]["ece"]["M"] == 15
    assert "risk_at_coverage" in profile["selective"]["test_t1"]["umsp"]


def test_lab8_checkpoint_uses_lab2_train_stats() -> None:
    import json

    from src.lab8_common import load_lab2_model

    run_id = "8bed57afbba4df1d1f3702cd7051a6712005633d9d93149dc11fb0ec1fe3a5a3_20261110T200742Z_ae128960"
    run_dir = Path(__file__).resolve().parents[2] / "实验结果/实验2" / run_id
    if not (run_dir / "checkpoints" / "last.pt").is_file():
        pytest.skip("Lab 2 checkpoint is not present in this checkout")
    model, meta, _ = load_lab2_model(run_id)
    stats = json.loads(
        (Path(__file__).resolve().parents[2] / "实验数据/缓存/lab2_train_stats.json").read_text(encoding="utf-8")
    )
    assert meta["arch"] == "resnet8" and meta["seed"] == 1
    assert torch.allclose(model.mean.flatten(), torch.tensor(stats["mean"], dtype=torch.float32), atol=1e-6)
    assert torch.allclose(model.std.flatten(), torch.tensor(stats["std"], dtype=torch.float32), atol=1e-6)
    assert abs(stats["std"][0] - 0.24713151178941806) < 1e-12


def test_lab8_normalized_model_matches_manual_normalization() -> None:
    from src.lab8_common import CIFAR_MEAN, CIFAR_STD, NormalizedModel

    model = _Tiny()
    wrapper = NormalizedModel(model)
    generator = torch.Generator().manual_seed(47)
    images = torch.rand(2, 3, 8, 8, generator=generator)
    mean = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)
    assert torch.allclose(wrapper(images), model((images - mean) / std))
