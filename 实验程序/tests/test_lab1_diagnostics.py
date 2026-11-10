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
    measure_loss_gradient,
    measure_residual_growth,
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
    assert config["optimizer"]["name"] == profile["profile"]["lab1_optimizer"]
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
    assert chi["layers_excluded"] == 2
    assert chi["reason"] == "insufficient_valid_layers"
    assert chi["chi_fwd"] is None and chi["chi_bwd"] is None


# ---------- Numerical failure invalidates derived metrics ----------

def test_numerical_failure_invalidates_gi_avd():
    torch.manual_seed(0)
    model = DeepMLP(input_dim=16, width=8, depth=2, init="he")
    inputs = torch.randn(8, 16)
    targets = torch.randint(0, 10, (8,))
    with torch.no_grad():
        model.blocks[0][0].weight[0, 0] = float("nan")
    measurement = measure_loss_gradient(model, inputs, targets)
    summary = build_trainability_summary(measurement, loss_T=1.0)
    assert summary["numerical_failure"] is True
    assert summary["invalid_reason"] == "numerical_failure"
    assert summary["GI"] is None
    assert summary["AVD"] is None
    assert summary["max_zero_fraction"] is None
    nan_loss = build_trainability_summary(measurement, loss_T=float("nan"))
    assert nan_loss["rho_T"] is None


def test_chi_numerical_failure_returns_none_with_reason():
    activation_stats = {
        "h1": {"msq": 1.0, "var": 1.0, "zero_fraction": 0.0, "nonfinite_fraction": 0.5},
        "h2": {"msq": 1.0, "var": 1.0, "zero_fraction": 0.0, "nonfinite_fraction": 0.0},
    }
    delta_stats = {"h1": {"msq_delta": 1.0, "nonfinite": True}, "h2": {"msq_delta": 1.0, "nonfinite": False}}
    chi = chi_estimates(activation_stats, delta_stats)
    assert chi["chi_fwd"] is None and chi["chi_bwd"] is None
    assert chi["reason"] == "numerical_failure"
    assert chi["layers_used"] == 0 and chi["layers_excluded"] == 2


# ---------- Metric provenance: probe vs real training loss ----------

def test_training_loss_gradient_source_and_rho():
    torch.manual_seed(0)
    model = DeepMLP(input_dim=32, width=16, depth=2, init="he")
    inputs = torch.randn(8, 32)
    targets = torch.randint(0, 10, (8,))
    measurement = measure_loss_gradient(model, inputs, targets)
    assert measurement["gradient_source"] == "train_loss_fixed_batch"
    assert measurement["loss_info"]["kind"] == "train_loss_fixed_batch"
    summary = build_trainability_summary(measurement, loss_T=math.log(10) * 0.3)
    assert summary["gradient_source"] == "train_loss_fixed_batch"
    assert abs(summary["rho_T"] - 0.3) < 1e-12
    probe = measure_forward_backward(model, inputs, probe_seed=1)
    probe_summary = build_trainability_summary(probe)
    assert probe_summary["gradient_source"] == "label_free_probe"
    assert probe_summary["rho_T"] is None


def test_aggregate_invalidates_metrics_on_numerical_failure():
    from src.engine.runner import _aggregate_trainability

    pre = {"numerical_failure": False}
    epoch_failed = [
        {
            "GI": 1.0,
            "AVD": 0.5,
            "max_zero_fraction": 0.1,
            "max_saturated_fraction": None,
            "numerical_failure": True,
        }
    ]
    aggregated = _aggregate_trainability(pre, epoch_failed, float("nan"), 10)
    assert aggregated["numerical_failure"] is True
    assert aggregated["GI"] is None and aggregated["AVD"] is None
    assert aggregated["max_zero_fraction"] is None
    assert aggregated["rho_T"] is None

    healthy = [
        {
            "GI": 1.0,
            "AVD": 0.5,
            "max_zero_fraction": 0.1,
            "max_saturated_fraction": None,
            "numerical_failure": False,
            "layer_g_l": {"h1": 1.0, "h2": 10.0},
        }
    ]
    ok = _aggregate_trainability(pre, healthy, math.log(10), 10)
    assert ok["numerical_failure"] is False
    assert ok["GI"] == pytest.approx(1.0)
    assert ok["GI_method"] == "layer_median_then_GI"
    assert ok["AVD"] == 0.5
    assert ok["rho_T"] == pytest.approx(1.0)
    assert ok["gradient_source"] == "train_loss_fixed_batch"


def test_gi_uses_layer_medians_not_epoch_gi_median():
    from src.engine.runner import _aggregate_trainability

    pre = {"numerical_failure": False}
    epochs = [
        {
            "GI": 2.0,
            "AVD": 0.5,
            "max_zero_fraction": 0.1,
            "max_saturated_fraction": None,
            "numerical_failure": False,
            "layer_g_l": {"h1": 1.0, "h2": 100.0},
        },
        {
            "GI": 2.0,
            "AVD": 0.6,
            "max_zero_fraction": 0.2,
            "max_saturated_fraction": None,
            "numerical_failure": False,
            "layer_g_l": {"h1": 100.0, "h2": 1.0},
        },
    ]
    aggregated = _aggregate_trainability(pre, epochs, math.log(10), 10)
    # Per-layer medians: h1 = h2 = 50.5 -> GI = 0; median(epoch GI) = 2.
    assert aggregated["GI"] == pytest.approx(0.0, abs=1e-9)
    assert aggregated["GI_method"] == "layer_median_then_GI"
    assert aggregated["GI_per_epoch_median"] == pytest.approx(2.0)
    assert aggregated["GI_layer_medians"] == {"h1": pytest.approx(50.5), "h2": pytest.approx(50.5)}


def test_gi_missing_layer_g_l_returns_null_with_reason():
    from src.engine.runner import _aggregate_trainability

    epochs = [
        {
            "GI": 1.0,
            "AVD": 0.5,
            "max_zero_fraction": 0.1,
            "max_saturated_fraction": None,
            "numerical_failure": False,
        }
    ]
    aggregated = _aggregate_trainability({"numerical_failure": False}, epochs, math.log(10), 10)
    assert aggregated["GI"] is None
    assert aggregated["GI_method"] == "unavailable_missing_layer_g_l"
    assert aggregated["GI_unavailable_reason"]
    assert aggregated["GI_per_epoch_median"] == 1.0


def test_boundary_report_reads_training_settings_from_run_config(tmp_path):
    import json as jsonlib

    from src.e1_report import boundary_report
    from src.utils import save_yaml

    run_id = "RUN-BOUNDARY-TEST"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    chi = {
        "chi_fwd": 1.0,
        "chi_bwd": 1.0,
        "layers_total": 2,
        "layers_used": 2,
        "layers_excluded": 0,
        "reason": None,
    }
    summary = {
        "run_id": run_id,
        "git": {"dirty": False},
        "epochs_completed": 1,
        "final_val_accuracy": 0.4,
        "final_val_loss": 1.5,
        "trainability": {"rho_T": 0.7, "numerical_failure": False},
        "probe_pre_training": {"chi": chi},
        "probe_post_training": {"chi": chi},
        "chi_comparison": {"chi_fwd_pre": 1.0, "chi_fwd_post": 1.0},
    }
    (run_dir / "summary.json").write_text(jsonlib.dumps(summary), encoding="utf-8")
    save_yaml(
        run_dir / "config.resolved.yaml",
        {
            "optimizer": {"name": "sgd_momentum", "lr": 0.003, "weight_decay": 0.0001, "momentum": 0.9},
            "train": {"batch_size": 64, "epochs": 1},
            "experiment": {"seed": 7, "num_threads": 2},
            "data": {"num_workers": 0},
        },
    )
    measurement = {"activations": {"h1": {"msq": 1.0}, "h2": {"msq": 2.0}}}
    (run_dir / "trainability_pre.json").write_text(
        jsonlib.dumps({"measurement": measurement}), encoding="utf-8"
    )
    (run_dir / "probe_post_training.json").write_text(
        jsonlib.dumps({"measurement": measurement}), encoding="utf-8"
    )
    record = boundary_report(run_id, tmp_path, tmp_path / "analysis")
    training = record["training"]
    assert training["optimizer"] == "sgd_momentum"
    assert training["lr"] == 0.003
    assert training["batch_size"] == 64
    assert training["epochs"] == 1
    assert training["seed"] == 7
    assert training["num_threads"] == 2
    assert training["source"] == "run config.resolved.yaml"
    assert (tmp_path / "analysis" / "E1_boundary.json").is_file()


def test_q3_diagnostic_evidence_reflects_measured_truth():
    import json as jsonlib
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "实验结果/实验1/分析/Q3_gradient_diagnostic.json"
    if not path.is_file():
        pytest.skip("Q3 diagnostic evidence not generated in this checkout")
    data = jsonlib.loads(path.read_text(encoding="utf-8"))
    xavier = data["summary"]["xavier"]
    gaussian = data["summary"]["gaussian"]
    assert xavier["delta_first"] < xavier["delta_last"]
    assert xavier["delta_first_over_last"] < 1e-20
    assert xavier["g_l_weight_only_max_hidden2"] < 1e-10
    assert xavier["bias_share_last"] > 0.99
    assert xavier["g_l_total_hidden_ratio"] > 1e6
    assert gaussian["delta_first"] > gaussian["delta_last"]
    assert gaussian["g_l_total_hidden_ratio"] < 20
    assert gaussian["bias_share_last"] < 0.01


def test_q1_extrapolation_uses_formula_1_4():
    from src.q1_q5_answers import extrapolate_ratio

    assert extrapolate_ratio(1.0, 256) == 1.0
    chi = 0.9966
    assert abs(extrapolate_ratio(chi, 256) - chi ** 255) < 1e-15
    assert abs(extrapolate_ratio(chi, 16) - chi ** 15) < 1e-15


def test_q4_distinguishes_root_growth_from_whole_network_ratio():
    from src.q1_q5_answers import q4_row

    row = q4_row(depth=24, q0=0.9586, qL=4.05e11, c=1.7704)
    assert abs(row["root_growth_theory"] - 2.7704) < 1e-12
    assert row["root_relative_error"] <= 0.2
    assert row["pdf_acceptance_root_20pct"] is True
    assert row["whole_network_relative_error"] > 1.0


def test_e2_growth_discussion_reflects_partial_acceptance():
    from src.e2_report import growth_acceptance_sentence, growth_discussion_sentence

    summary = {
        "alpha_one": {"passed": 4, "total": 4},
        "inv_sqrt": {"passed": 3, "total": 4},
        "overall": {"passed": 7, "total": 8},
        "failures": [
            {"arch": "residual_inv_sqrt", "depth": 8, "q_ratio": 6.3578, "threshold": 5.5605}
        ],
    }
    acceptance = growth_acceptance_sentence(summary)
    discussion = growth_discussion_sentence(summary)
    assert "7/8" in acceptance
    assert "3/4" in acceptance
    assert "depth=8" in discussion
    assert "7/8" in discussion
    assert "alpha=1：4/4" in discussion
    assert "alpha=1/sqrt(L)：3/4" in discussion
    assert "四个深度均满足" not in discussion
    assert "均满足" not in discussion


def test_e3_decision_rule():
    from src.e3_report import e3_decision

    established = e3_decision([0.10, 0.12, 0.11])
    assert established["established"] is True
    assert established["conclusion"] == "差异已确立"
    assert established["same_sign"] is True

    noisy = e3_decision([0.30, 0.02, 0.15])
    assert noisy["established"] is False
    assert noisy["conclusion"] == "差异未确立"

    mixed_sign = e3_decision([0.10, -0.10, 0.20])
    assert mixed_sign["same_sign"] is False
    assert mixed_sign["established"] is False

    missing = e3_decision([0.10, None, 0.20])
    assert missing["established"] is False
    assert "无法判定" in missing["conclusion"]


def test_e2_report_preserves_boolean_growth_fields(tmp_path):
    import json as jsonlib

    from src.e2_report import run_record

    run_dir = tmp_path / "RUN"
    run_dir.mkdir()
    (run_dir / "residual_growth.json").write_text(
        jsonlib.dumps(
            {
                "growth": {
                    "pass": True,
                    "numerical_failure": False,
                    "q0": 1.0,
                    "qL": 2.0,
                    "q_ratio": 2.0,
                    "c": 1.0,
                    "alpha": 0.5,
                    "alpha_mode": "inv_sqrt",
                    "depth_blocks": 8,
                    "mode": "eval",
                }
            }
        ),
        encoding="utf-8",
    )
    summary = {
        "trainability": {
            "rho_T": 0.2,
            "GI": 1.0,
            "AVD": 0.3,
            "numerical_failure": False,
            "gradient_source": "train_loss_fixed_batch",
        },
        "seed": 1,
        "final_val_accuracy": 0.5,
        "data": {"data_fingerprint": "x"},
        "git": {"commit": "c", "dirty": False},
        "run_id": "RUN",
    }
    record = run_record(
        {
            "run_dir": run_dir,
            "summary": summary,
            "config": {"optimizer": {"lr": 0.001}},
            "arch": "residual_inv_sqrt",
            "depth": 8,
            "lr": 0.001,
        }
    )
    growth = record["residual_growth"]
    assert growth["pass"] is True
    assert growth["numerical_failure"] is False
    assert isinstance(growth["pass"], bool)
    assert isinstance(growth["numerical_failure"], bool)


def test_e2_verify_fixed_conditions_detects_seed_mismatch():
    from src.e2_report import ARCH_SPECS, DEPTHS, EXPECTED_CONDITIONS, verify_fixed_conditions

    records = [{"arch": arch, "depth": depth} for arch, _, _ in ARCH_SPECS for depth in DEPTHS]
    config = {
        "profile": {"id": "P0de9b5"},
        "optimizer": {"name": "adamw", "lr": 0.001},
        "model": {
            "name": "deep_mlp",
            "width": 256,
            "activation": "relu",
            "norm": "none",
            "init": "he",
            "input_dim": 784,
            "num_classes": 10,
        },
        "train": {"batch_size": 128, "epochs": 3, "evaluate_test": False, "amp": False},
        "data": {"num_workers": 0, "name": "fashion_mnist", "train_fraction": 1.0},
        "experiment": {"deterministic": True, "seed": 999},
        "scheduler": {"name": "constant"},
        "diagnostics": {"enabled": True},
    }
    manifest = {
        "profile": {"id": "P0de9b5"},
        "git": {"commit": "c", "dirty": False},
        "seed": 1355489063,
        "data_fingerprint": EXPECTED_CONDITIONS["data_fingerprint"],
        "num_parameters": 664074,
    }
    summary = {
        "seed": 1355489063,
        "data": {
            "data_fingerprint": EXPECTED_CONDITIONS["data_fingerprint"],
            "split_fingerprint": EXPECTED_CONDITIONS["split_fingerprint"],
            "split_sizes": EXPECTED_CONDITIONS["split_sizes"],
        },
        "epochs_completed": 3,
        "status": "completed",
        "git": {"commit": "c", "dirty": False},
        "num_parameters": 664074,
        "trainability": {"gradient_source": "train_loss_fixed_batch"},
    }
    run = {
        "arch": "plain",
        "depth": 8,
        "config": config,
        "manifest": manifest,
        "summary": summary,
    }
    problems = verify_fixed_conditions([run], records, EXPECTED_CONDITIONS)
    assert any("config.experiment.seed" in problem for problem in problems)


def test_chi_comparison_reports_pre_post_and_computability():
    from src.engine.runner import _chi_comparison

    pre = {"chi_fwd": 1.0, "chi_bwd": 0.9, "reason": None}
    post = {"chi_fwd": 1.2, "chi_bwd": None, "reason": "delta_values_unavailable_or_nonpositive"}
    comparison = _chi_comparison(pre, post)
    assert comparison["chi_fwd_pre"] == 1.0 and comparison["chi_fwd_post"] == 1.2
    assert comparison["rel_change_fwd"] == pytest.approx(0.2)
    assert comparison["chi_bwd_pre"] == 0.9 and comparison["chi_bwd_post"] is None
    assert comparison["rel_change_bwd"] is None
    assert comparison["computable_pre"] is True
    assert comparison["computable_post"] is False
    assert comparison["reason_post"] == "delta_values_unavailable_or_nonpositive"


def test_fixed_subset_ce_reads_only_the_given_dataset():
    from src.engine.runner import _fixed_subset_ce

    class CountingDataset(torch.utils.data.Dataset):
        def __init__(self, n=64):
            self.n = n
            self.accessed = 0

        def __len__(self):
            return self.n

        def __getitem__(self, index):
            self.accessed += 1
            return torch.zeros(1, 28, 28), index % 10

    model = DeepMLP(input_dim=784, width=8, depth=1, init="he")
    dataset = CountingDataset(64)
    loss = _fixed_subset_ce(
        model, dataset, torch.device("cpu"), nn.CrossEntropyLoss(), max_samples=10, batch_size=256
    )
    assert math.isfinite(loss)
    assert dataset.accessed == 10


# ---------- E2 residual growth measurement ----------

def test_residual_growth_alpha_one():
    torch.manual_seed(0)
    model = ResidualMLP(input_dim=784, num_classes=10, width=64, depth=4, init="he", residual_alpha="one")
    growth = measure_residual_growth(model, torch.randn(64, 1, 28, 28))
    assert growth["mode"] == "eval"
    assert growth["depth_blocks"] == 4
    assert growth["alpha"] == 1.0
    assert growth["alpha_mode"] == "one"
    assert growth["numerical_failure"] is False
    assert growth["q0"] is not None and growth["qL"] is not None
    assert growth["c"] is not None and growth["c"] > 0
    assert growth["growth_per_block"] is not None
    assert growth["theory_1_plus_c"] == pytest.approx(1.0 + growth["c"])
    assert growth["rel_err"] is not None and growth["rel_err"] <= 0.2
    assert growth["pass"] is True
    assert growth["threshold"] == 0.2


def test_residual_growth_inv_sqrt():
    torch.manual_seed(0)
    model = ResidualMLP(
        input_dim=784, num_classes=10, width=64, depth=4, init="he", residual_alpha="inv_sqrt"
    )
    growth = measure_residual_growth(model, torch.randn(64, 1, 28, 28))
    assert growth["alpha"] == pytest.approx(0.5)
    assert growth["alpha_mode"] == "inv_sqrt"
    assert growth["q_ratio"] is not None
    assert growth["threshold"] == pytest.approx(1.2 * math.exp(growth["c"]))
    assert growth["q_ratio"] <= growth["threshold"]
    assert growth["pass"] is True


def test_residual_growth_nan_is_recorded_not_faked():
    torch.manual_seed(0)
    model = ResidualMLP(input_dim=784, num_classes=10, width=32, depth=2, init="he", residual_alpha="one")
    with torch.no_grad():
        model.blocks[0].branch[0].weight[0, 0] = float("nan")
    growth = measure_residual_growth(model, torch.randn(16, 1, 28, 28))
    assert growth["numerical_failure"] is True
    assert growth["reason"] == "non_finite_activation"
    assert growth["q0"] is None and growth["qL"] is None and growth["c"] is None
    assert growth["pass"] is None


def test_residual_growth_requires_residual_model():
    model = DeepMLP(input_dim=784, width=16, depth=2)
    with pytest.raises(TypeError):
        measure_residual_growth(model, torch.randn(8, 1, 28, 28))
