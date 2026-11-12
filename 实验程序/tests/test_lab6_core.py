# -*- coding: utf-8 -*-
"""Mandatory Lab 6 tests from section 12 and core generative invariants."""
from __future__ import annotations

import inspect
import math

import pytest
import torch

from src.analysis.generative_comparison import paired_difference, verdict
from src.diagnostics.density_metrics import (
    dmode,
    median_bandwidth,
    mmd2_rbf,
    mode_proportions,
    sample_quality,
)
from src.diagnostics.invertibility import invertibility_error, logdet_check
from src.diagnostics.mcmc import quadratic_chain_variance, quadratic_stationary_variance
from src.generative.density import GridDensityEstimator
from src.generative.distributions import get_target, make_datasets, midpoint_log_prob
from src.generative.ebm import EnergyModel, energy_loss, tail_bound
from src.generative.flows import CouplingLayer, NormalizingFlow, Swap
from src.generative.samplers import ReplayBuffer, langevin_sample, reflect_into_domain
from src.lab6_energy_limits import analyze_case
from src.utils import seed_everything


def _norm_bounded_points(count: int, max_norm: float, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    direction = torch.randn((count, 2), generator=generator, dtype=torch.float64)
    direction = direction / direction.norm(dim=-1, keepdim=True)
    radius = torch.rand((count, 1), generator=generator, dtype=torch.float64) * max_norm
    return direction * radius


# --- Mandatory test 1 -------------------------------------------------------
def test_energy_scalar_and_lower_bound() -> None:
    seed_everything(1)
    model = EnergyModel(width=32, hidden_layers=2)
    x = torch.randn(128, 2) * 6.0
    energy = model(x)
    assert energy.shape == (128,)
    quadratic = model.quadratic(x)
    residual = model.residual(x)
    assert torch.allclose(energy, quadratic + residual)
    assert torch.all(residual > -1.0) and torch.all(residual < 1.0)
    assert torch.all(energy >= quadratic - 1.0 - 1e-5)
    assert abs(tail_bound(3.0, -1.0, 14.0) - 0.002866) < 1e-5


# --- Mandatory test 2 -------------------------------------------------------
def test_noise_scaling_and_quadratic_variance() -> None:
    parameters = inspect.signature(langevin_sample).parameters
    assert "sigma" not in parameters
    assert "eta" in parameters and "temperature" in parameters
    result = quadratic_chain_variance(
        0.05, 1.0, chains=8, steps=200000, burn=10000, seed=7
    )
    assert result["relative_error"] <= 0.05
    assert result["within_5_percent"]
    assert abs(result["predicted_variance"] - 1.025641) < 1e-5


# --- Mandatory test 3 -------------------------------------------------------
def test_sampler_does_not_change_theta_and_loss_gradient() -> None:
    seed_everything(2)
    model = EnergyModel(width=16, hidden_layers=2)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    x0 = torch.randn(32, 2)
    x_neg, _ = langevin_sample(model, x0, 0.05, 1.0, 4, boundary=None)
    for saved, parameter in zip(before, model.parameters()):
        assert torch.equal(saved, parameter)

    x_pos = torch.randn(32, 2)
    model.zero_grad(set_to_none=True)
    energy_loss(model, x_pos, x_neg).backward()
    gradient_loss = [parameter.grad.detach().clone() for parameter in model.parameters()]

    model.zero_grad(set_to_none=True)
    (model(x_pos).mean() - model(x_neg.detach()).mean()).backward()
    gradient_reference = [parameter.grad.detach().clone() for parameter in model.parameters()]
    for loss_grad, reference_grad in zip(gradient_loss, gradient_reference):
        assert torch.allclose(loss_grad, reference_grad, atol=1e-5, rtol=1e-5)

    model.zero_grad(set_to_none=True)
    (model(x_pos).mean() - model(x_neg.detach()).mean().detach()).backward()
    gradient_bad = [parameter.grad.detach().clone() for parameter in model.parameters()]
    max_difference = max(
        float((bad - reference).abs().max().item())
        for bad, reference in zip(gradient_bad, gradient_reference)
    )
    assert max_difference > 1e-3


# --- Mandatory test 4 -------------------------------------------------------
def test_invertibility_and_logdet_match_autograd() -> None:
    points = _norm_bounded_points(64, 5.0, seed=11)
    fixed_flow = NormalizingFlow(num_layers=1, width=16).double()
    fixed_flow.modules_list[0] = CouplingLayer(fixed_s=-1.0, fixed_t=0.0).double()
    logdet = logdet_check(fixed_flow, points)
    assert logdet["max_abs_difference"] <= 1e-5
    assert all(abs(value + 1.0) <= 1e-6 for value in logdet["autograd"])

    seed_everything(3)
    random_flow = NormalizingFlow(num_layers=2, width=16, scale_limit=4.0).double()
    random_check = logdet_check(random_flow, points[:16])
    assert random_check["max_abs_difference"] <= 1e-5
    assert any(abs(value) > 1e-3 for value in random_check["analytic"])

    inv = invertibility_error(random_flow, points)
    assert inv["median"] <= 1e-5
    assert inv["passed"]


# --- Mandatory test 5 -------------------------------------------------------
def test_identity_swap_and_single_layer_log_prob() -> None:
    x = torch.randn(20, 2)
    identity = CouplingLayer(fixed_s=0.0, fixed_t=0.0)
    y, logdet = identity(x)
    assert torch.allclose(y, x, atol=1e-6)
    assert torch.allclose(logdet, torch.zeros(20), atol=1e-6)
    restored, _ = identity.inverse(y)
    assert torch.allclose(restored, x, atol=1e-6)

    swap = Swap(2)
    swapped, logdet_swap = swap(x)
    assert torch.equal(swapped, x[:, [1, 0]])
    assert torch.allclose(logdet_swap, torch.zeros(20))
    back, _ = swap.inverse(swapped)
    assert torch.allclose(back, x)

    flow = NormalizingFlow(num_layers=1, width=8)
    flow.modules_list[0] = CouplingLayer(fixed_s=-1.0, fixed_t=0.0)
    log_prob = flow.log_prob(x)
    z, _ = flow.forward_transform(x)
    base = flow.base_distribution(z).log_prob(z)
    assert torch.allclose(log_prob, base - 1.0, atol=1e-6)
    assert torch.allclose(flow.log_prob(x[0]), log_prob[0])


# --- Mandatory test 6 -------------------------------------------------------
def test_estimator_flag_and_buffer_checkpoint(tmp_path=None) -> None:
    model = EnergyModel(width=8, hidden_layers=1)
    x = torch.zeros(1, 2)
    with pytest.raises(RuntimeError):
        model.log_prob(x)
    estimator = GridDensityEstimator()
    value = model.log_prob(x, estimator=estimator)
    assert torch.isfinite(value).all()
    assert estimator.normalized_on_omega is True
    assert estimator.exact_log_prob is False

    buffer = ReplayBuffer(capacity=100, seed=5)
    buffer.push(torch.randn(37, 2))
    state = buffer.state_dict()
    clone = ReplayBuffer(capacity=100, seed=9)
    clone.load_state_dict(state)
    assert torch.equal(buffer.points, clone.points)
    assert buffer.size == clone.size
    assert torch.equal(buffer.generator.get_state(), clone.generator.get_state())
    assert torch.equal(buffer.sample_initial(16), clone.sample_initial(16))


# --- Core invariants --------------------------------------------------------
def test_targets_midpoint_modes_and_reproducibility() -> None:
    target = get_target("two_blobs")
    midpoint = midpoint_log_prob(target)
    assert abs(midpoint["log_p"] - (-21.65)) <= 0.01
    assert target.mode_id(target.centers).tolist() == [0, 1]
    assert target.mode_id(torch.tensor([[100.0, 100.0]], dtype=torch.float64)).item() == -1

    first = make_datasets(target)
    second = make_datasets(target)
    for role in ("train", "val", "test"):
        assert torch.equal(first["splits"][role], second["splits"][role])
    assert first["meta"]["data_fingerprint"] == second["meta"]["data_fingerprint"]
    assert first["splits"]["train"].shape == (20000, 2)
    assert first["splits"]["val"].shape == (5000, 2)
    assert first["splits"]["test"].shape == (5000, 2)


def test_other_targets_geometry() -> None:
    eight = get_target("eight_gaussians")
    assert eight.num_modes == 8
    assert abs(float(eight.centers.norm(dim=-1).mean()) - 3.0) < 1e-6
    corners = get_target("four_corners")
    assert corners.num_modes == 4
    assert set(map(tuple, corners.centers.tolist())) == {
        (-2.5, -2.5),
        (-2.5, 2.5),
        (2.5, -2.5),
        (2.5, 2.5),
    }
    three = get_target("three_blobs")
    assert three.sigma == 0.25 and three.num_modes == 3


def test_reflection_stays_in_domain() -> None:
    x = torch.tensor([[-40.0, 40.0], [-15.0, 15.0], [0.0, 0.0]])
    reflected = reflect_into_domain(x, (-15.0, 15.0))
    assert torch.all(reflected >= -15.0) and torch.all(reflected <= 15.0)
    assert torch.allclose(reflected[2], torch.zeros(2))


def test_mmd_and_mode_metrics() -> None:
    target = get_target("two_blobs")
    data = make_datasets(target)
    bandwidth = median_bandwidth(data["splits"]["train"])["h"]
    assert 0.3 < bandwidth < 10.0
    x = data["splits"]["test"][:300]
    assert abs(mmd2_rbf(x, x, bandwidth)) < 5e-3
    y = data["splits"]["test"][300:600]
    assert mmd2_rbf(x, y, bandwidth) > 0.0

    labels = torch.tensor([0, 0, 1, 1, -1])
    proportions = mode_proportions(labels, 2)
    assert torch.allclose(proportions, torch.tensor([0.4, 0.4, 0.2], dtype=torch.float64))
    assert abs(dmode(proportions, proportions)) < 1e-12
    quality = sample_quality(target, data["splits"]["test"], data["splits"]["test"], bandwidth)
    assert quality["cov"] == 1.0
    assert quality["dmode"] < 1e-12


def test_quadratic_control_temperature() -> None:
    control = quadratic_chain_variance(
        0.5, 1.0, chains=8, steps=200000, burn=10000, sigma=0.2, seed=13
    )
    assert abs(control["effective_temperature"] - 0.04) < 1e-12
    assert control["relative_error"] <= 0.05
    assert abs(control["predicted_variance"] - 0.04 / (1.0 - 0.25)) < 1e-12


def test_stationary_variance_formula() -> None:
    assert abs(quadratic_stationary_variance(0.05) - 1.0 / (1.0 - 0.025)) < 1e-12
    assert abs(quadratic_stationary_variance(0.1, 0.01) - 0.01 / (0.2 - 0.01)) < 1e-12


def test_paired_difference_and_verdict() -> None:
    difference = paired_difference([1.0, 1.1, 1.2], [0.5, 0.6, 0.7])
    assert difference["deltas"] == pytest.approx([0.5, 0.5, 0.5])
    assert difference["same_sign"]
    assert difference["magnitude_at_least_two_std"]
    decision = verdict(difference, noise_level=0.01)
    assert decision["established"]
    weaker = paired_difference([1.0, -1.0, 1.0], [0.0, 0.0, 0.0])
    assert not weaker["same_sign"]
    assert not verdict(weaker)["established"]
    below_noise = verdict(paired_difference([0.02, 0.02, 0.02], [0.0, 0.0, 0.0]), 0.05)
    assert not below_noise["established"]


def test_energy_bound_matches_structure() -> None:
    two = analyze_case("two_blobs", torch.tensor([-2.0, 0.0]), torch.zeros(2))
    assert abs(two.true_log_ratio - 21.5291) < 0.01
    assert abs(two.max_energy_contrast - 1.7778) < 1e-4
    assert two.deficit_nats > 19.0
    four = analyze_case(
        "four_corners", torch.tensor([-2.5, -2.5]), torch.tensor([-2.5, 0.0])
    )
    assert abs(four.true_log_ratio - 34.0291) < 0.01
    assert abs(four.max_energy_contrast - 1.6528) < 1e-4
    assert four.deficit_nats > 32.0


def test_energy_penalty_carries_gradient() -> None:
    seed_everything(5)
    model = EnergyModel(width=8, hidden_layers=1)
    x_pos = torch.randn(16, 2)
    x_neg = torch.randn(16, 2)
    model.zero_grad(set_to_none=True)
    energy_loss(model, x_pos, x_neg).backward()
    base_grad = [parameter.grad.detach().clone() for parameter in model.parameters()]
    model.zero_grad(set_to_none=True)
    penalty = 0.5 * (
        model(x_pos).pow(2).mean() + model(x_neg.detach()).pow(2).mean()
    )
    (energy_loss(model, x_pos, x_neg) + penalty).backward()
    penalized_grad = [parameter.grad.detach().clone() for parameter in model.parameters()]
    assert any(
        not torch.allclose(a, b)
        for a, b in zip(base_grad, penalized_grad)
    )


def test_record_trajectory_flag() -> None:
    seed_everything(6)
    model = EnergyModel(width=8, hidden_layers=1)
    x0 = torch.randn(8, 2)
    generator_full = torch.Generator().manual_seed(123)
    final_full, trajectory_full = langevin_sample(
        model, x0, 0.05, 1.0, 5, boundary=None, generator=generator_full, record_trajectory=True
    )
    generator_short = torch.Generator().manual_seed(123)
    final_short, trajectory_short = langevin_sample(
        model, x0, 0.05, 1.0, 5, boundary=None, generator=generator_short, record_trajectory=False
    )
    assert torch.equal(final_full, final_short)
    assert len(trajectory_full) == 6
    assert trajectory_short == []


def test_flow_sampling_shapes_and_parameters() -> None:
    seed_everything(4)
    flow = NormalizingFlow(num_layers=2, width=8)
    samples = flow.sample(10)
    assert samples.shape == (10, 2)
    assert flow.num_parameters() > 0
    single = flow.log_prob(samples[0])
    batch = flow.log_prob(samples)
    assert torch.allclose(single, batch[0], atol=1e-6)
    energy = EnergyModel(width=8, hidden_layers=1)
    assert energy.num_parameters() == 2 * 8 + 8 + 8 * 1 + 1
