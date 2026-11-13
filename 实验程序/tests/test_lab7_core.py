# -*- coding: utf-8 -*-
"""Mandatory Lab 7 tests from section 11 and core diffusion invariants."""
from __future__ import annotations

import math

import pytest
import torch

from src.data.gmm2d import GMM2DTarget, Standardizer, make_datasets
from src.diagnostics.sample_quality import gmm_sample_quality
from src.diffusion.forward import q_sample
from src.diffusion.parameterizations import EpsilonParameterization, ExactEpsilonPredictor
from src.diffusion.samplers import ddim_sample, ddim_taus, ddpm_sample
from src.diffusion.schedules import make_schedule
from src.models.diffusion.mlp_eps import EpsilonMLP
from src.models.diffusion.time_embedding import TimeEmbedding, sinusoidal_embedding
from src.utils import seed_everything


def _zero_eps(x, t):
    return torch.zeros_like(x)


def _small_model_eps(x, t):
    return 0.1 * x


def test_schedule_properties() -> None:
    for kind in ("linear", "cosine"):
        schedule = make_schedule(kind, 500, 1e-4, 0.04)
        assert schedule.beta.shape == (501,)
        assert schedule.alpha_bar.shape == (501,)
        assert float(schedule.alpha_bar[0]) == 1.0
        assert bool(torch.all(schedule.beta[1:] > 0))
        assert bool(torch.all(schedule.beta[1:] < 1))
        assert bool(torch.all(schedule.alpha_bar[1:] < schedule.alpha_bar[:-1]))
        assert float(schedule.posterior_var[1]) == 0.0
        assert float(schedule.alpha_bar[-1]) <= 1e-3
        assert float(schedule.snr[1]) > float(schedule.snr[2])
        assert float(schedule.log_snr[1]) > float(schedule.log_snr[2])
    with pytest.raises(ValueError):
        make_schedule("linear", 50, 1e-4, 0.04, alpha_bar_max=1e-3)


def test_q_sample_moments_and_broadcasting() -> None:
    schedule = make_schedule("linear", 500, 1e-4, 0.04)
    x0 = torch.tensor([[0.7, -0.4]], dtype=torch.float64)
    t = torch.tensor([250])
    n = 10000
    generator = torch.Generator().manual_seed(11)
    x_t, noise = q_sample(x0, t, schedule, generator=generator)
    assert x_t.shape == (1, 2)
    # repeat x0 n times and compare moments
    x0_batch = x0.repeat(n, 1)
    t_batch = torch.full((n,), 250, dtype=torch.long)
    samples, _ = q_sample(x0_batch, t_batch, schedule, generator=iterator_generator(11))
    alpha_bar = float(schedule.alpha_bar[250])
    mean = samples.mean(dim=0)
    variance = samples.var(dim=0, unbiased=False)
    mean_bound = 4.0 * math.sqrt((1.0 - alpha_bar) / n)
    var_bound = 4.0 * math.sqrt(2.0 / n)
    assert torch.all((mean - alpha_bar**0.5 * x0[0]).abs() <= mean_bound)
    assert torch.all(((variance / (1.0 - alpha_bar)) - 1.0).abs() <= var_bound)

    x0_images = torch.randn(3, 2, 4, 4)
    t_images = torch.tensor([1, 10, 500])
    fixed = torch.randn_like(x0_images)
    output, returned = q_sample(x0_images, t_images, schedule, noise=fixed)
    coefficient = schedule.alpha_bar[t_images].to(x0_images.dtype).reshape(3, 1, 1, 1)
    expected = coefficient.sqrt() * x0_images + (1 - coefficient).sqrt() * fixed
    assert output.shape == (3, 2, 4, 4)
    assert torch.allclose(output, expected)
    assert torch.equal(returned, fixed)


def iterator_generator(seed):
    return torch.Generator().manual_seed(seed)


def test_float64_recovery_identity_and_exact_score() -> None:
    schedule = make_schedule("linear", 50, 1e-4, 0.04, alpha_bar_max=1.0)
    parameterization = EpsilonParameterization()
    x0 = torch.randn(16, 2, dtype=torch.float64)
    noise = torch.randn_like(x0)
    grid = [1, 5, 25, 50]
    for t in grid:
        t_tensor = torch.full((16,), t)
        x_t, _ = q_sample(x0, t_tensor, schedule, noise=noise)
        x0_hat = parameterization.to_x0(noise, x_t, t_tensor, schedule)
        assert torch.all((x0 - x0_hat).abs() < 1e-8)
        e_eps = ((noise - noise) ** 2).mean()
        e_x0 = ((x0 - x0_hat) ** 2).mean()
        assert abs(float(e_x0) - float(e_eps) / float(schedule.snr[t])) < 1e-10

    target = GMM2DTarget(num_modes=4, rho=0.2, rare_weight=0.1)
    standardizer = Standardizer(mean=0.0, std=1.0)
    point = torch.tensor([[0.3, -0.2], [-0.4, 0.1]], dtype=torch.float64)
    alpha_bar = torch.tensor([0.5, 0.5], dtype=torch.float64)
    exact = target.exact_score_standardized(point, alpha_bar, standardizer)
    step = 1e-4
    finite = torch.zeros_like(point)
    for dimension in range(2):
        plus = point.clone()
        minus = point.clone()
        plus[:, dimension] += step
        minus[:, dimension] -= step
        log_plus = target._log_pt_standardized(plus, alpha_bar, standardizer)
        log_minus = target._log_pt_standardized(minus, alpha_bar, standardizer)
        finite[:, dimension] = (log_plus - log_minus) / (2.0 * step)
    relative = (exact - finite).abs() / (finite.abs() + 1e-8)
    assert float(relative.max()) < 1e-4


def test_samplers_equivalence_and_properties() -> None:
    schedule = make_schedule("linear", 20, 1e-4, 0.04, alpha_bar_max=1.0)
    x_T = torch.randn(4, 2, dtype=torch.float64)
    z = torch.randn(20, 4, 2, dtype=torch.float64)
    final_ddpm, info_ddpm = ddpm_sample(
        _small_model_eps, schedule, x_T, z=z, sigma_mode="beta_tilde"
    )
    final_ddim, info_ddim = ddim_sample(
        _small_model_eps, schedule, x_T, K=20, eta=1.0, z=z
    )
    assert torch.allclose(final_ddpm, final_ddim, atol=1e-6, rtol=0.0)
    assert info_ddpm["NFE"] == 20
    assert info_ddim["NFE"] == 20

    final_a, _ = ddim_sample(_small_model_eps, schedule, x_T, K=5, eta=0.0)
    final_b, _ = ddim_sample(_small_model_eps, schedule, x_T, K=5, eta=0.0)
    assert torch.equal(final_a, final_b)

    model = EpsilonMLP(width=8, depth=1, embed_dim=8).double()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    final, info = ddpm_sample(model, schedule, x_T.float().double(), keep=[20, 10])
    for saved, parameter in zip(before, model.parameters()):
        assert torch.equal(saved, parameter)
    assert not final.requires_grad
    assert set(info["saved"].keys()) == {20, 10}

    final_k1, info_k1 = ddim_sample(_small_model_eps, schedule, x_T, K=1, eta=0.0)
    alpha_bar = float(schedule.alpha_bar[20])
    expected = (x_T - math.sqrt(1.0 - alpha_bar) * _small_model_eps(x_T, None)) / math.sqrt(alpha_bar)
    assert torch.allclose(final_k1, expected)
    assert info_k1["NFE"] == 1


def test_tau_grid() -> None:
    taus = ddim_taus(500, 5)
    assert taus == sorted(set(taus))
    assert taus[-1] == 500
    assert all(1 <= value <= 500 for value in taus)
    taus_many = ddim_taus(20, 100)
    assert taus_many[-1] == 20
    assert all(1 <= value <= 20 for value in taus_many)
    assert len(taus_many) == len(set(taus_many))


def test_time_embedding_deterministic_and_injective() -> None:
    times = torch.arange(1, 501)
    embedding = sinusoidal_embedding(times, 128)
    assert torch.equal(embedding, sinusoidal_embedding(times, 128))
    first = embedding[0]
    for index in (1, 10, 100, 499):
        assert not torch.allclose(first, embedding[index])
    module = TimeEmbedding(128, 32)
    module.eval()
    with torch.no_grad():
        assert torch.equal(module(times[:4]), module(times[:4]))


def test_gmm_target_and_standardizer() -> None:
    target = GMM2DTarget(num_modes=8, rho=0.08, rare_weight=0.02)
    assert abs(float(target.weights.sum()) - 1.0) < 1e-12
    assert abs(float(target.weights[0]) - 0.02) < 1e-12
    data = make_datasets(target)
    assert data["splits"]["train"].shape == (20000, 2)
    assert data["splits"]["val"].shape == (5000, 2)
    assert data["splits"]["test"].shape == (5000, 2)
    standardizer = data["standardizer"]
    restored = standardizer.unstandardize(standardizer.standardize(data["splits"]["train"]))
    assert torch.allclose(restored, data["splits"]["train"])
    labels = target.mode_id(target.centers)
    assert labels.tolist() == list(range(8))
    assert target.mode_id(torch.tensor([[10.0, 10.0]], dtype=torch.float64)).item() == 8
    batch = target.sample(1000, torch.Generator().manual_seed(3))
    quality = gmm_sample_quality(target, batch, batch, 0.3)
    assert quality["cov"] == 1.0
    assert quality["dmode"] < 1e-12


def test_parameterization_roundtrip() -> None:
    schedule = make_schedule("linear", 50, 1e-4, 0.04, alpha_bar_max=1.0)
    parameterization = EpsilonParameterization()
    x0 = torch.randn(8, 2, dtype=torch.float64)
    noise = torch.randn_like(x0)
    t = torch.full((8,), 17)
    x_t, _ = q_sample(x0, t, schedule, noise=noise)
    x0_hat = parameterization.to_x0(parameterization.to_epsilon(noise, x_t, t, schedule), x_t, t, schedule)
    assert torch.allclose(x0_hat, x0, atol=1e-12)
    score = parameterization.score(noise, t, schedule)
    assert torch.allclose(score, -noise / math.sqrt(1.0 - float(schedule.alpha_bar[17])))


def test_dkl_stable_for_tiny_alpha_bar() -> None:
    from src.diffusion.forward import gaussian_dkl_to_standard_normal

    for alpha_bar in (1e-12, 1e-30, 1e-45):
        value = float(
            gaussian_dkl_to_standard_normal(
                alpha_bar, torch.tensor([2.0, 2.0], dtype=torch.float64), d=2
            ).mean()
        )
        assert value > 0.0
        assert abs(value / alpha_bar - 1.0) < 1e-6
    # The naive log(1-alpha_bar) form loses the leading term below ~1e-16.
    alpha_bar = 1e-45
    naive = 0.5 * (alpha_bar * 2.0 - 2.0 * alpha_bar - 2.0 * math.log(1.0 - alpha_bar))
    assert naive == 0.0


def _optimizer_state_equal(left, right) -> bool:
    left_state = left.state_dict()
    right_state = right.state_dict()
    if left_state["param_groups"] != right_state["param_groups"]:
        return False
    for key in left_state["state"]:
        for name, value in left_state["state"][key].items():
            other = right_state["state"][key][name]
            if torch.is_tensor(value):
                if not torch.equal(value, other):
                    return False
            elif value != other:
                return False
    return True


def test_lab7_resume_equivalence(tmp_path=None) -> None:
    import tempfile
    from pathlib import Path

    from src.train_lab7 import check_resume_compatibility, restore_checkpoint, train_steps

    cache = Path(__file__).resolve().parents[2] / "实验数据" / "缓存"
    cache.mkdir(parents=True, exist_ok=True)
    schedule = make_schedule("linear", 20, 1e-4, 0.04, alpha_bar_max=1.0)
    train_x = torch.randn(64, 2)
    model_meta = {"width": 16, "depth": 1, "time_embed_dim": 8}
    meta = {
        "schedule": schedule.to_dict(),
        "model": model_meta,
        "data_fingerprint": "synthetic",
        "condition_hash": "test",
        "num_parameters": 0,
    }
    seed_everything(0)
    continuous = EpsilonMLP(2, 16, 1, 8)
    optimizer = torch.optim.Adam(continuous.parameters(), lr=1e-3)
    train_steps(
        continuous, optimizer, schedule, train_x,
        steps=10, batch_size=32, log_every=1000, checkpoint_every=1000,
    )
    with tempfile.TemporaryDirectory(prefix="lab7_resume_", dir=cache) as temporary:
        seed_everything(0)
        first = EpsilonMLP(2, 16, 1, 8)
        first_optimizer = torch.optim.Adam(first.parameters(), lr=1e-3)
        train_steps(
            first, first_optimizer, schedule, train_x,
            steps=5, batch_size=32, log_every=1000, checkpoint_every=5,
            checkpoint_dir=Path(temporary), meta=meta,
        )
        payload = torch.load(Path(temporary) / "last.pt", map_location="cpu", weights_only=False)
        check_resume_compatibility(payload, meta)
        resumed = EpsilonMLP(2, 16, 1, 8)
        resumed_optimizer = torch.optim.Adam(resumed.parameters(), lr=1e-3)
        resumed.load_state_dict(payload["model"])
        resumed_optimizer.load_state_dict(payload["optimizer"])
        restore_checkpoint(payload)
        train_steps(
            resumed, resumed_optimizer, schedule, train_x,
            steps=10, batch_size=32, start_step=5, log_every=1000, checkpoint_every=1000,
        )
    for name, value in continuous.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[name]), name
    assert _optimizer_state_equal(optimizer, resumed_optimizer)


def test_lab7_resume_rejects_mismatch_and_legacy() -> None:
    from src.train_lab7 import check_resume_compatibility

    meta = {
        "schedule": {"kind": "linear", "T": 20},
        "model": {"width": 16},
        "data_fingerprint": "a",
        "condition_hash": "b",
    }
    payload = {"meta": dict(meta)}
    assert check_resume_compatibility(payload, meta)["status"] == "ok"
    other = dict(meta)
    other["schedule"] = {"kind": "cosine", "T": 20}
    with pytest.raises(RuntimeError):
        check_resume_compatibility(payload, other)
    with pytest.raises(RuntimeError):
        check_resume_compatibility({}, meta)
    assert check_resume_compatibility({}, meta, allow_legacy=True)["status"] == "legacy_no_meta"


def test_lab7_rejects_unsupported_optimizer_and_scheduler() -> None:
    from src.train_lab7 import load_lab7_config
    from src.utils import resolve_program_path

    with pytest.raises(ValueError):
        load_lab7_config(resolve_program_path("configs/lab7_e1.yaml"), overrides=["optimizer.name=sgd"])
    with pytest.raises(ValueError):
        load_lab7_config(resolve_program_path("configs/lab7_e1.yaml"), overrides=["scheduler.name=cosine"])


def test_lab7_uniform_t_protocol_matches_training_distribution() -> None:
    from src.lab7_full_val_audit import DRAWS_PER_POINT, uniform_t_draws

    T = 500
    draws = uniform_t_draws(5000, DRAWS_PER_POINT, T)
    assert draws.shape == (5000, DRAWS_PER_POINT)
    assert int(draws.min()) >= 1 and int(draws.max()) <= T
    assert torch.equal(draws, uniform_t_draws(5000, DRAWS_PER_POINT, T))
    assert bool((draws[:, 1:] != draws[:, :-1]).any())
    assert abs(float(draws.float().mean()) - (T + 1) / 2.0) < 5.0


def test_lab7_legacy_log_grid_is_low_t_weighted() -> None:
    from src.lab7_full_val_audit import legacy_t_grid

    grid_500 = legacy_t_grid(500)
    assert len(grid_500) == 17
    assert len(set(grid_500)) == len(grid_500)
    assert abs(sum(grid_500) / len(grid_500) - 95.9) < 1.0
    assert sum(grid_500) / len(grid_500) < 0.45 * (500 + 1) / 2.0
    grid_5000 = legacy_t_grid(5000)
    assert len(grid_5000) == 18
    assert len(set(grid_5000)) == len(grid_5000)


def test_lab7_two_level_standard_error() -> None:
    from src.lab7_full_val_audit import two_level_standard_error

    point_means = torch.tensor([1.0, 2.0, 3.0, 4.0])
    point_vars = torch.full((4,), 0.5)
    result = two_level_standard_error(point_means, point_vars, draws=10)
    expected_val = float(point_means.std(unbiased=True)) / 2.0
    expected_draw = math.sqrt(0.5 / 10.0) / 2.0
    assert abs(result["se_val_points"] - expected_val) < 1e-6
    assert abs(result["se_timestep_draws"] - expected_draw) < 1e-6
    assert abs(result["standard_error"] - math.hypot(expected_val, expected_draw)) < 1e-6


def test_lab7_uniform_validation_batches_deterministically() -> None:
    from src.lab7_full_val_audit import uniform_protocol

    generator = torch.Generator().manual_seed(123)
    val = torch.randn(16, 2, generator=generator)
    schedule = make_schedule("linear", 20, 1e-4, 0.04, alpha_bar_max=1.0)
    model = EpsilonMLP(input_dim=2, width=8, depth=2, embed_dim=4)
    model.eval()
    first = uniform_protocol(model, val, schedule, draws=4, batch_size=7)
    second = uniform_protocol(model, val, schedule, draws=4, batch_size=7)
    assert first == second
    assert first["num_val_points"] == 16
    assert first["draws_per_point"] == 4
    assert first["num_evaluations"] == 64
    assert first["t_distribution"] == "Uniform{1,...,T}"
    assert 1.0 <= first["mean_sampled_t"] <= 20.0
    assert math.isfinite(first["lsimple"]) and first["lsimple"] > 0
    assert first["standard_error"] > 0
