from __future__ import annotations

import copy
import hashlib
import math
import sys

import pytest
import torch
from torch import nn

from src.diagnostics.activations import ActivationMonitor
from src.diagnostics.gradients import GradientMonitor
from src.diagnostics.trainability import (
    activation_variation,
    build_trainability_summary,
    chi_estimates,
    gradient_imbalance,
    measure_forward_backward,
    rho_T,
)
from src.models.deep_mlp import DeepMLP, init_linear, theoretical_chi
from src.models.residual_mlp import ResidualBlock, ResidualMLP
from src.profile_gen import _read_student_id_interactive, generate_lab1_profile, lab_pick


# ---------- PDF test 1: activation monitor does not change the model output ----------

def test_activation_monitor_does_not_change_output():
    torch.manual_seed(0)
    model = DeepMLP(input_dim=32, width=16, depth=3, init="he")
    model.eval()
    inputs = torch.randn(8, 32)
    with torch.no_grad():
        plain = model(inputs)
    monitor = ActivationMonitor(model).attach()
    try:
        with torch.no_grad():
            watched = model(inputs)
    finally:
        monitor.detach()
    assert torch.equal(plain, watched)


# ---------- PDF test 2: gradient monitor does not change gradients ----------

def test_gradient_monitor_does_not_change_gradients():
    torch.manual_seed(0)
    inputs = torch.randn(16, 32)
    targets = torch.randint(0, 10, (16,))
    reference_model = DeepMLP(input_dim=32, width=16, depth=2, init="he")
    watched_model = DeepMLP(input_dim=32, width=16, depth=2, init="he")
    watched_model.load_state_dict(reference_model.state_dict())

    reference_model.zero_grad(set_to_none=True)
    nn.functional.cross_entropy(reference_model(inputs), targets).backward()
    reference = {name: p.grad.clone() for name, p in reference_model.named_parameters()}

    monitor = GradientMonitor(watched_model).attach()
    try:
        loss = nn.functional.cross_entropy(watched_model(inputs), targets)
        loss.backward()
        monitor.capture_parameter_grads()
    finally:
        monitor.detach()
    watched = {name: p.grad.clone() for name, p in watched_model.named_parameters()}
    assert reference.keys() == watched.keys()
    for name in reference:
        assert torch.equal(reference[name], watched[name]), name


# ---------- PDF test 3: weight variance after explicit initialization ----------

@pytest.mark.parametrize(
    "scheme,sigma,target",
    [
        ("he", None, 2.0 / 128.0),
        ("xavier", None, 2.0 / (128.0 + 128.0)),
        ("gaussian", 0.05, 0.05**2),
    ],
)
def test_init_weight_variance_matches_target(scheme, sigma, target):
    torch.manual_seed(0)
    linear = nn.Linear(128, 128)
    init_linear(linear, scheme, sigma)
    sample_variance = float(linear.weight.detach().var(unbiased=True))
    assert abs(sample_variance - target) / target <= 0.10, (scheme, sample_variance, target)
    assert torch.equal(linear.bias.detach(), torch.zeros_like(linear.bias))


# ---------- PDF test 4: zero residual branch returns the input ----------

def test_zero_residual_branch_returns_input():
    torch.manual_seed(0)
    block = ResidualBlock(width=32, activation="relu", norm="none", alpha=1.0)
    with torch.no_grad():
        for parameter in block.branch.parameters():
            parameter.zero_()
    h = torch.randn(8, 32)
    out = block(h)
    assert float((out - h).detach().abs().max()) <= 1e-6


def test_zero_residual_branches_in_full_model_preserve_features():
    torch.manual_seed(0)
    model = ResidualMLP(input_dim=32, width=16, depth=3, init="he", residual_alpha="inv_sqrt")
    with torch.no_grad():
        for block in model.blocks:
            for parameter in block.branch.parameters():
                parameter.zero_()
    inputs = torch.randn(8, 32)
    stem_features = model.stem(inputs)
    assert float((model.forward_features(inputs) - stem_features).detach().abs().max()) <= 1e-6


# ---------- PDF test 5: numerical failure flag on NaN/Inf ----------

def test_trainability_flags_nan():
    torch.manual_seed(0)
    model = DeepMLP(input_dim=16, width=8, depth=2, init="he")
    inputs = torch.randn(4, 16)
    measurement = measure_forward_backward(model, inputs, probe_seed=1)
    healthy = build_trainability_summary(measurement)
    assert healthy["numerical_failure"] is False

    with torch.no_grad():
        model.blocks[0][0].weight[0, 0] = float("nan")
    broken = measure_forward_backward(model, inputs, probe_seed=1)
    flagged = build_trainability_summary(broken)
    assert flagged["numerical_failure"] is True


def test_trainability_flags_inf_and_nonfinite_loss():
    torch.manual_seed(0)
    model = DeepMLP(input_dim=16, width=8, depth=2, init="he")
    measurement = measure_forward_backward(model, torch.randn(4, 16), probe_seed=1)

    inf_delta = copy.deepcopy(measurement)
    first_layer = next(iter(inf_delta["delta"]))
    inf_delta["delta"][first_layer]["nonfinite"] = True
    assert build_trainability_summary(inf_delta)["numerical_failure"] is True

    nan_loss = copy.deepcopy(measurement)
    assert build_trainability_summary(nan_loss, loss_T=float("nan"))["numerical_failure"] is True


# ---------- Profile: lab_pick rule and privacy ----------

def test_lab_pick_matches_pdf_formula():
    sid = "TEST-0001"
    hk = hashlib.sha256(f"{sid}:lab1".encode("utf-8")).hexdigest()
    depths_options = [[4, 16, 32, 64], [8, 24, 48, 96]]
    sigma_options = [0.02, 0.05, 0.10]
    optimizer_options = ["sgd_momentum", "adamw"]
    assert lab_pick(sid, 1, 0, 2, depths_options) == depths_options[int(hk[0:2], 16) % 2]
    assert lab_pick(sid, 1, 2, 4, sigma_options) == sigma_options[int(hk[2:4], 16) % 3]
    assert lab_pick(sid, 1, 4, 6, optimizer_options) == optimizer_options[int(hk[4:6], 16) % 2]


def test_lab1_profile_fields_and_privacy():
    sid = "TEST-PRIVACY-0001"
    profile = generate_lab1_profile(sid)["profile"]
    assert profile["lab"] == 1
    assert profile["id"].startswith("P") and len(profile["id"]) == 7
    assert profile["student_id_hash"] == hashlib.sha256(sid.encode("utf-8")).hexdigest()
    assert sid not in repr(profile)
    assert profile["lab1_depths"] in [[4, 16, 32, 64], [8, 24, 48, 96]]
    assert profile["lab1_bad_sigma"] in [0.02, 0.05, 0.10]
    assert profile["lab1_optimizer"] in ["sgd_momentum", "adamw"]
    assert 0 <= profile["base_seed"] < 2**31


def test_lab1_profile_independent_from_lab0_profile():
    from src.profile_gen import generate_profile

    sid = "TEST-INDEPENDENCE-0001"
    lab0 = generate_profile(sid)["profile"]
    lab1 = generate_lab1_profile(sid)["profile"]
    assert lab0["base_seed"] != lab1["base_seed"]
    assert lab0["id"] != lab1["id"]


def test_interactive_reader_refuses_without_tty():
    # pytest replaces sys.stdin with a non-tty object
    with pytest.raises(SystemExit):
        _read_student_id_interactive()


# ---------- Models: depth definitions, norms, theoretical chi ----------

def test_linear_layer_counts_documented():
    plain = DeepMLP(input_dim=784, width=32, depth=4)
    residual = ResidualMLP(input_dim=784, width=32, depth=4)
    assert plain.linear_layer_count() == 5
    assert residual.linear_layer_count() == 1 + 2 * 4 + 1
    assert len(list(plain.hidden_layers())) == 4
    assert len(list(residual.hidden_layers())) == 1 + 4


def test_gaussian_theory_matches_pdf_examples():
    assert theoretical_chi("he", 256, 256, None) == 1.0
    assert theoretical_chi("xavier", 256, 256, None) == 0.5
    assert abs(theoretical_chi("gaussian", 256, 256, 0.02) - 256 * 0.02**2 / 2) < 1e-12
    assert abs(theoretical_chi("gaussian", 256, 256, 0.05) - 0.32) < 1e-12
    assert abs(theoretical_chi("gaussian", 256, 256, 0.10) - 1.28) < 1e-12


@pytest.mark.parametrize("norm", ["none", "batchnorm", "layernorm"])
def test_norm_modes_forward_and_backward(norm):
    torch.manual_seed(0)
    model = DeepMLP(input_dim=32, width=16, depth=3, norm=norm, init="he")
    model.train()
    inputs = torch.randn(8, 32)
    logits = model(inputs)
    assert logits.shape == (8, 10)
    nn.functional.cross_entropy(logits, torch.randint(0, 10, (8,))).backward()


def test_probe_measurement_records_layers_and_chi():
    torch.manual_seed(0)
    model = DeepMLP(input_dim=32, width=64, depth=4, init="he")
    measurement = measure_forward_backward(model, torch.randn(64, 32), probe_seed=7)
    assert set(measurement["activations"]) == {"h1", "h2", "h3", "h4"}
    assert set(measurement["params"]) >= {"h1", "h2", "h3", "h4"}
    chi = chi_estimates(measurement["activations"], measurement["delta"])
    assert chi["layers_used"] == 4
    assert chi["chi_fwd"] is not None and math.isfinite(chi["chi_fwd"])
    assert 0.3 < chi["chi_fwd"] < 3.0
    assert chi["chi_bwd"] is not None and math.isfinite(chi["chi_bwd"])
    summary = build_trainability_summary(measurement)
    assert summary["GI"] is not None
    assert summary["AVD"] is not None
    assert summary["probe"]["batch_size"] == 64


# ---------- Trainability definitions ----------

def test_trainability_definitions():
    assert abs(rho_T(math.log(10) * 0.5) - 0.5) < 1e-12
    assert abs(gradient_imbalance({"a": 1.0, "b": 10.0}) - 1.0) < 1e-9
    assert abs(activation_variation({"a": 1.0, "b": 100.0}) - 2.0) < 1e-9


def test_compare_prints_trainability_columns(tmp_path, monkeypatch, capsys):
    import json

    import src.compare as compare

    run_dir = tmp_path / "RUN1"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "exp_id": "E1",
                "seed": 1,
                "best_val_accuracy": 0.5,
                "trainability": {"rho_T": 0.4, "GI": 0.8, "AVD": 0.3, "numerical_failure": False},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "manifest.json").write_text(json.dumps({"exp_id": "E1"}), encoding="utf-8")
    monkeypatch.setattr(compare, "find_run_dir_any", lambda run_id: run_dir)
    monkeypatch.setattr(sys, "argv", ["compare", "--runs", "RUN1"])
    compare.main()
    out = capsys.readouterr().out
    assert "rho_T" in out and "GI" in out and "AVD" in out


def test_lab1_profile_applies_and_keeps_configured_width(tmp_path):
    from src.config import load_config
    from src.utils import save_yaml

    profile = generate_lab1_profile("TEST-APPLY-0001")
    profile_path = tmp_path / "lab1_profile.yaml"
    save_yaml(profile_path, profile)
    config = load_config(
        "configs/lab1_e1.yaml",
        [f"profile.path={profile_path.as_posix()}", "experiment.seed=7"],
    )
    assert config["profile"]["lab"] == 1
    assert config["profile"]["lab1_depths"] == profile["profile"]["lab1_depths"]
    assert config["profile"]["lab1_bad_sigma"] == profile["profile"]["lab1_bad_sigma"]
    assert config["profile"]["lab1_optimizer"] == profile["profile"]["lab1_optimizer"]
    assert int(config["model"]["width"]) == 256
    assert int(config["model"]["depth"]) == 8


def test_gaussian_underflow_is_excluded_from_chi_tail():
    activation_stats = {
        "h1": {"msq": 1.0, "var": 1.0, "zero_fraction": 0.0, "saturated_fraction": None},
        "h2": {"msq": 1e-40, "var": 1e-40, "zero_fraction": 0.0, "saturated_fraction": None},
        "h3": {"msq": 1e-80, "var": 1e-80, "zero_fraction": 0.0, "saturated_fraction": None},
    }
    delta_stats = {
        "h1": {"msq_delta": 1.0},
        "h2": {"msq_delta": 1e-40},
        "h3": {"msq_delta": 1e-80},
    }
    chi = chi_estimates(activation_stats, delta_stats)
    assert chi["layers_used"] == 1
    assert chi["chi_fwd"] is None and chi["chi_bwd"] is None
