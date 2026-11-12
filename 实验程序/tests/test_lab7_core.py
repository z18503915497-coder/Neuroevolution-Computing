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
