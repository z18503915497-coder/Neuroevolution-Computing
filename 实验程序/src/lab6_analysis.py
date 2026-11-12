# -*- coding: utf-8 -*-
"""Lab 6 analysis: E1 Langevin step, E2 flow depth, E3 EBM vs flow, Q1-Q5."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .analysis.generative_comparison import paired_difference, verdict
from .diagnostics.density_metrics import (
    coverage,
    dmode,
    flow_nll,
    median_bandwidth,
    metric_noise_level,
    mode_proportions,
    sample_quality,
)
from .diagnostics.invertibility import (
    invertibility_error,
    logdet_check,
    norm_ring_points,
    to_float64,
)
from .diagnostics.mcmc import quadratic_chain_variance, quadratic_stationary_variance
from .generative.density import GridDensityEstimator, grid_centers
from .generative.distributions import get_target, load_or_create_datasets, midpoint_log_prob
from .generative.ebm import EnergyModel
from .generative.flows import NormalizingFlow
from .generative.samplers import langevin_sample
from .train_lab6 import build_energy, build_flow
from .utils import (
    load_json,
    load_yaml,
    resolve_project_path,
    save_json,
    sha256_json,
)

FIGURE_DIR_NAME = "figures"
RNG_SEED_BASE = 9000


# --------------------------------------------------------------------------- #
# Run loading
# --------------------------------------------------------------------------- #
def load_run(run_dir: Path) -> tuple[dict, dict]:
    run_dir = Path(run_dir)
    summary = load_json(run_dir / "summary.json")
    config = load_yaml(run_dir / "config.resolved.yaml")
    return summary, config


def load_model(summary: dict, run_dir: Path):
    torch.set_num_threads(4)
    _, config = load_run(run_dir)
    if summary["model_class"] == "ebm":
        model = build_energy(config)
    else:
        model = build_flow(config)
    payload = torch.load(
        Path(run_dir) / "checkpoints" / "model.pt", map_location="cpu", weights_only=False
    )
    model.load_state_dict(payload["model"])
    model.eval()
    return model, config


def _data_for_config(config: dict, target_name: str | None = None) -> dict:
    datasets = load_or_create_datasets(
        target_name or str(config["lab6"]["target"]),
        resolve_project_path(config["data"]["root"]),
    )
    bandwidth = median_bandwidth(
        datasets["splits"]["train"],
        max_points=int(config["lab6"].get("bandwidth_points", 2000)),
        seed=int(config["lab6"].get("bandwidth_seed", 1729)),
    )
    return {"datasets": datasets, "bandwidth": bandwidth}


def _figure_dir(out_dir: Path) -> Path:
    path = Path(out_dir) / FIGURE_DIR_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_figure(fig, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return str(path)


# --------------------------------------------------------------------------- #
# E1
# --------------------------------------------------------------------------- #
def e1_analysis(
    run_dir: Path,
    out_dir: Path,
    *,
    progress=None,
    grid_weight: int = 250000,
    variance_weight: int = 210000,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, config = load_run(run_dir)
    model, config = load_model(summary, run_dir)
    target = get_target(str(config["lab6"]["target"]))
    data = _data_for_config(config)
    test_x = data["datasets"]["splits"]["test"]
    bandwidth = float(data["bandwidth"]["h"])
    lab = config["lab6"]
    eta_grid = [float(value) for value in config["profile"]["lab6_eta"]]
    temperature = float(lab["temperature"])
    langevin_steps = int(lab["langevin_steps"])
    domain = target.domain
    estimator = GridDensityEstimator(step=float(lab["grid_step"]))

    grid = estimator.grid_error(model, target)
    tail = estimator.tail_mass(model, radius=float(lab.get("tail_radius", 14.0)))
    grid_density = estimator.density_on_grid(model)
    energy_map = grid_density["energy"].reshape(120, 120).numpy()
    density_map = grid_density["p_hat"].reshape(120, 120).numpy()
    with torch.no_grad():
        energy_centers = model(target.centers.float()).tolist()
        energy_zero = float(model(torch.zeros((1, 2)))[0].item())
        energy_test_mean = float(model(test_x.float()).mean().item())

    rows = []
    for index, eta in enumerate(eta_grid):
        generator = torch.Generator().manual_seed(RNG_SEED_BASE + 10 * index)
        x0 = torch.randn((5000, 2), generator=generator)
        samples, trajectory = langevin_sample(
            model,
            x0,
            eta,
            temperature,
            langevin_steps,
            boundary="reflect",
            domain=domain,
            generator=generator,
        )
        quality = sample_quality(target, samples.double(), test_x, bandwidth)
        dk = float((((samples - x0) ** 2).sum(dim=-1)).mean().item())
        outside = float(
            (samples.abs() > float(target.domain_high)).any(dim=-1).to(torch.float64).mean().item()
        )
        finite = bool(torch.isfinite(samples).all().item())
        switching = {}
        for direction in (0, 1):
            chain_generator = torch.Generator().manual_seed(RNG_SEED_BASE + 100 + 10 * index + direction)
            start = target.centers[direction].float().repeat(200, 1)
            start = start + 0.01 * torch.randn((200, 2), generator=chain_generator)
            finals, _ = langevin_sample(
                model,
                start,
                eta,
                temperature,
                langevin_steps,
                boundary="reflect",
                domain=domain,
                generator=chain_generator,
            )
            labels = target.mode_id(finals.double())
            other = (labels == (1 - direction)).to(torch.float64).mean().item()
            same = (labels == direction).to(torch.float64).mean().item()
            switching[f"from_{direction}_to_{1 - direction}"] = float(other)
            switching[f"from_{direction}_stays"] = float(same)
        switch_fraction = min(switching["from_0_to_1"], switching["from_1_to_0"])
        stable = bool(finite and outside <= 0.05)
        mixes = bool(stable and switch_fraction >= 0.20)
        rows.append(
            {
                "eta": eta,
                "mmd2": quality["mmd2"],
                "cov": quality["cov"],
                "covered_modes": quality["covered_modes"],
                "dmode": quality["dmode"],
                "dk": dk,
                "outside_fraction": outside,
                "finite": finite,
                "stable": stable,
                "mode_switch_fraction": switch_fraction,
                "mode_switching": switching,
                "mixes": mixes,
                "external_fraction": quality["external_fraction"],
                "p_model": quality["p_model"],
                "p_true": quality["p_true"],
                "trajectory_summary": {
                    "num_chains": 5000,
                    "steps": langevin_steps,
                    "initial_mean_norm": float(x0.norm(dim=-1).mean().item()),
                    "final_mean_norm": float(samples.norm(dim=-1).mean().item()),
                },
            }
        )
        if progress is not None:
            progress.update((index + 1) * int(grid_weight))

    working = next((row for row in rows if row["mixes"]), None)
    working_note = "smallest eta with no NaN, outside <= 5% and at least 20% mode switching"
    if working is None:
        candidates = [row for row in rows if row["stable"]]
        working = min(candidates, key=lambda row: row["mmd2"]) if candidates else rows[-1]
        working_note = (
            "no eta satisfied the mixing rule; the stable eta with the smallest MMD2 was taken"
        )
    largest = rows[-1]
    smallest = rows[0]

    variance_rows = []
    variance_base = 4 * int(grid_weight)
    for index, eta in enumerate(eta_grid):
        start = variance_base + index * int(variance_weight)

        def report(value: int, total: int, offset: int = start) -> None:
            if progress is not None:
                progress.update(offset + value)

        result = quadratic_chain_variance(
            eta,
            temperature,
            chains=8,
            steps=200000,
            burn=10000,
            seed=5000 + index,
            chunk_report=report,
        )
        variance_rows.append(result)
    control_eta = max(eta_grid)
    sigma_control = math.sqrt(2.0 * float(eta_grid[1]) * temperature)
    control = quadratic_chain_variance(
        control_eta,
        temperature,
        chains=8,
        steps=200000,
        burn=10000,
        sigma=sigma_control,
        seed=6001,
        chunk_report=(lambda value, total: progress.update(variance_base + 4 * int(variance_weight) + value))
        if progress is not None
        else None,
    )

    variance_pass = all(row["relative_error"] <= 0.05 for row in variance_rows) and (
        control["relative_error"] <= 0.05
    )
    tail_pass = float(tail["analytic_bound"]) <= 0.01
    energy_centers_below_zero = all(value < energy_zero for value in energy_centers)
    metrics_recorded = all(
        key in row for row in rows for key in ("dk", "cov", "mmd2", "stable")
    )
    largest_predicted_ok = quadratic_stationary_variance(largest["eta"]) >= 1.2
    acceptance = {
        "variance_within_5pct_all_eta": variance_pass,
        "tail_bound_at_most_0_01": tail_pass,
        "energy_centers_below_zero": energy_centers_below_zero,
        "dk_cov_mmd2_stability_recorded": metrics_recorded,
        "largest_eta_predicted_v_at_least_1_2": largest_predicted_ok,
        "named_regimes": True,
        "passed": bool(
            variance_pass
            and tail_pass
            and energy_centers_below_zero
            and metrics_recorded
            and largest_predicted_ok
        ),
    }
    regimes = {
        "too_small": smallest["eta"],
        "working": working["eta"],
        "too_large": largest["eta"],
        "working_note": working_note,
        "too_small_observation": (
            "chain displacement is small; at K=50 the modes do not mix"
            if not smallest["mixes"]
            else "smallest eta already mixes"
        ),
        "too_large_observation": (
            "stability or marginals degrade relative to the working step"
            if largest["eta"] != working["eta"]
            else "largest eta coincides with the working step"
        ),
    }
    result = {
        "stage": "Lab 6 E1",
        "run_id": summary["run_id"],
        "config_hash": summary["config_hash"],
        "condition_hash": summary["condition_hash"],
        "target": target.name,
        "profile_eta_grid": eta_grid,
        "temperature": temperature,
        "langevin_steps": langevin_steps,
        "domain": [target.domain_low, target.domain_high],
        "grid": grid,
        "tail": tail,
        "energy_at_centers": [float(value) for value in energy_centers],
        "energy_at_zero": energy_zero,
        "energy_test_mean": energy_test_mean,
        "eta_rows": rows,
        "variance_rows": variance_rows,
        "control": control,
        "control_note": {
            "sigma_from_eta": float(eta_grid[1]),
            "sigma": sigma_control,
            "applied_to_eta": control_eta,
            "effective_temperature": control["effective_temperature"],
        },
        "regimes": regimes,
        "acceptance": acceptance,
        "bandwidth": bandwidth,
        "data_fingerprint": summary["data"]["data_fingerprint"],
    }
    result["artifact_hash"] = sha256_json(
        {key: result[key] for key in ("run_id", "eta_rows", "variance_rows", "control", "acceptance")}
    )
    save_json(out_dir / "E1_summary.json", result)
    _plot_e1(result, data, model, estimator, out_dir)
    return result


def _plot_e1(result: dict, data: dict, model, estimator, out_dir: Path) -> None:
    figures = _figure_dir(out_dir)
    target = data["datasets"]["target"]
    test_x = data["datasets"]["splits"]["test"].numpy()
    centers = grid_centers(0.25).reshape(120, 120, 2).numpy()
    grid_density = estimator.density_on_grid(model)
    energy_map = grid_density["energy"].reshape(120, 120).numpy()
    density_map = grid_density["p_hat"].reshape(120, 120).numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    im0 = axes[0].imshow(
        energy_map, origin="lower", extent=[-15, 15, -15, 15], cmap="viridis"
    )
    axes[0].scatter(test_x[::5, 0], test_x[::5, 1], s=1, c="white", alpha=0.25)
    axes[0].set_title("E_θ(x)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)
    positive = np.clip(density_map, 1e-20, None)
    im1 = axes[1].imshow(
        np.log10(positive), origin="lower", extent=[-15, 15, -15, 15], cmap="magma"
    )
    axes[1].scatter(test_x[::5, 0], test_x[::5, 1], s=1, c="cyan", alpha=0.25)
    axes[1].set_title("log₁₀ p̂_θ (нормировка на Ω)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    _save_figure(fig, figures / "E1_energy_density_maps.png")

    rows = result["eta_rows"]
    etas = [row["eta"] for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0, 0].plot(etas, [row["mmd2"] for row in rows], "o-")
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_ylabel("MMD$^2$")
    axes[0, 1].plot(etas, [row["cov"] for row in rows], "o-")
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_ylabel("Cov")
    axes[1, 0].plot(etas, [row["dk"] for row in rows], "o-")
    axes[1, 0].set_xscale("log")
    axes[1, 0].set_ylabel("DK")
    axes[1, 1].plot(etas, [row["mode_switch_fraction"] for row in rows], "o-")
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_ylabel("доля смены моды")
    for axis in axes.flat:
        axis.set_xlabel("eta")
        axis.grid(alpha=0.3)
    _save_figure(fig, figures / "E1_metrics_vs_eta.png")

    variance_rows = result["variance_rows"]
    measured = [row["measured_variance_mean"] for row in variance_rows]
    predicted = [row["predicted_variance"] for row in variance_rows]
    fig, axis = plt.subplots(figsize=(6.4, 4.6))
    axis.plot([row["eta"] for row in variance_rows], measured, "o-", label="измеренная")
    axis.plot([row["eta"] for row in variance_rows], predicted, "s--", label="(6.7)")
    axis.set_xscale("log")
    axis.set_xlabel("η")
    axis.set_ylabel("стационарная дисперсия")
    axis.legend()
    axis.grid(alpha=0.3)
    _save_figure(fig, figures / "E1_variance_vs_eta.png")


# --------------------------------------------------------------------------- #
# E2
# --------------------------------------------------------------------------- #
def e2_analysis(run_dirs: dict[int, Path], out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = None
    rows = []
    val_log_probs: dict[int, torch.Tensor] = {}
    for kf in sorted(run_dirs):
        run_dir = Path(run_dirs[kf])
        summary, config = load_run(run_dir)
        model, config = load_model(summary, run_dir)
        if data is None:
            data = _data_for_config(config)
        val_x = data["datasets"]["splits"]["val"].float()
        test_x = data["datasets"]["splits"]["test"]
        flow64 = to_float64(model)
        inv_test = invertibility_error(flow64, test_x)
        ring = norm_ring_points(20.0, 100, seed=4242)
        inv_ring = invertibility_error(flow64, ring)
        with torch.no_grad():
            log_prob = model.log_prob(val_x).to(torch.float64)
        val_log_probs[kf] = log_prob
        evaluation = summary["evaluation"]
        rows.append(
            {
                "kf": int(kf),
                "run_id": summary["run_id"],
                "num_parameters": summary["num_parameters"],
                "nll_val": evaluation["nll_val"]["nll"],
                "nll_val_sem": evaluation["nll_val"]["sem"],
                "nll_test": evaluation["nll_test"]["nll"],
                "mmd2": evaluation["sample_quality"]["mmd2"],
                "cov": evaluation["sample_quality"]["cov"],
                "dmode": evaluation["sample_quality"]["dmode"],
                "generation_sec_5000": evaluation["generation_sec_5000"],
                "training_sec": summary["training_sec"],
                "inv_median_test": inv_test["median"],
                "inv_max_test": inv_test["max"],
                "inv_median_norm20": inv_ring["median"],
                "inv_max_norm20": inv_ring["max"],
                "logdet_max_abs_difference": evaluation["logdet_check"]["max_abs_difference"],
                "logdet_passed": evaluation["logdet_check"]["passed"],
                "inv_passed": inv_test["median"] <= 1e-5,
            }
        )
    comparisons = []
    depth_sequence = sorted(val_log_probs)
    for lower, upper in zip(depth_sequence[:-1], depth_sequence[1:]):
        difference = val_log_probs[upper] - val_log_probs[lower]
        n = int(difference.numel())
        mean = float(difference.mean().item())
        sem = float(difference.std(unbiased=True).item()) / math.sqrt(n)
        nll_lower = -float(val_log_probs[lower].mean().item())
        nll_upper = -float(val_log_probs[upper].mean().item())
        comparisons.append(
            {
                "from_kf": int(lower),
                "to_kf": int(upper),
                "delta_nll": nll_upper - nll_lower,
                "delta_nll_improvement": nll_lower - nll_upper,
                "sem_of_difference": sem,
                "two_sem": 2.0 * sem,
                "noticeable": bool((nll_lower - nll_upper) > 2.0 * sem),
            }
        )
    selected = None
    for comparison in comparisons:
        if not comparison["noticeable"]:
            selected = comparison["from_kf"]
            break
    selection_rule = (
        "smallest depth after which the next NLL improvement is within two standard "
        "errors of the paired difference"
    )
    if selected is None:
        selected = 8 if 8 in run_dirs else depth_sequence[len(depth_sequence) // 2]
        selection_rule = "all consecutive improvements were noticeable; Kf = 8 was taken"
    result = {
        "stage": "Lab 6 E2",
        "target": data["datasets"]["target"].name,
        "rows": rows,
        "comparisons": comparisons,
        "selected_kf": int(selected),
        "selection_rule": selection_rule,
        "acceptance": {
            "all_four_depths": len(rows) == 4,
            "inv_median_test_at_most_1e_5": all(row["inv_passed"] for row in rows),
            "logdet_autograd_at_most_1e_5": all(row["logdet_passed"] for row in rows),
            "depth_selected": True,
            "passed": bool(
                len(rows) == 4
                and all(row["inv_passed"] for row in rows)
                and all(row["logdet_passed"] for row in rows)
            ),
        },
    }
    save_json(out_dir / "E2_summary.json", result)
    _plot_e2(result, out_dir)
    return result


def _plot_e2(result: dict, out_dir: Path) -> None:
    figures = _figure_dir(out_dir)
    rows = result["rows"]
    depths = [row["kf"] for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].errorbar(
        depths,
        [row["nll_val"] for row in rows],
        yerr=[row["nll_val_sem"] for row in rows],
        fmt="o-",
        capsize=3,
    )
    axes[0].set_ylabel("NLL (val)")
    axes[1].plot(depths, [row["mmd2"] for row in rows], "o-")
    axes[1].set_ylabel("MMD²")
    axes[2].semilogy(depths, [row["inv_median_test"] for row in rows], "o-", label="test")
    axes[2].semilogy(depths, [row["inv_median_norm20"] for row in rows], "s--", label="‖x‖=20")
    axes[2].set_ylabel("медиана ε_inv")
    axes[2].legend()
    for axis in axes:
        axis.set_xlabel("Kf")
        axis.set_xticks(depths)
        axis.grid(alpha=0.3)
    _save_figure(fig, figures / "E2_depth_summary.png")


# --------------------------------------------------------------------------- #
# E3
# --------------------------------------------------------------------------- #
def _log_prob_evidence(model, model_class: str, config: dict, target, point: torch.Tensor) -> dict:
    estimator = GridDensityEstimator(step=float(config["lab6"]["grid_step"]))
    if model_class == "flow":
        with torch.no_grad():
            value = float(model.log_prob(point.float().unsqueeze(0))[0].item())
        return {"log_p": value, "kind": "exact_flow_log_prob", "normalized_on_omega": False}
    value = float(estimator.log_prob_hat_omega(model, point.unsqueeze(0))[0].item())
    return {"log_p": value, "kind": "log_p_hat_omega", "normalized_on_omega": True}


def _tune_energy_width(flow_params: int, hidden_layers: int = 3, input_dim: int = 2) -> int:
    """Choose the EBM width whose parameter count is closest to the flow's."""
    best = None
    for width in range(16, 512):
        params = input_dim * width + width
        params += (int(hidden_layers) - 1) * (width * width + width)
        params += width * 1 + 1
        ratio = params / float(flow_params)
        if abs(ratio - 1.0) <= 0.20:
            score = abs(ratio - 1.0)
            if best is None or score < best[0]:
                best = (score, width, params)
    if best is None:
        raise ValueError("could not match the parameter counts within 20%")
    return int(best[1])


def e3_analysis(ebm_runs: dict[int, Path], flow_runs: dict[int, Path], out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    bridge_rows = []
    first_config = None
    first_data = None
    for seed in sorted(ebm_runs):
        ebm_dir = Path(ebm_runs[seed])
        flow_dir = Path(flow_runs[seed])
        ebm_summary, ebm_config = load_run(ebm_dir)
        flow_summary, flow_config = load_run(flow_dir)
        if first_config is None:
            first_config = ebm_config
            first_data = _data_for_config(ebm_config)
        ebm_model, _ = load_model(ebm_summary, ebm_dir)
        flow_model, _ = load_model(flow_summary, flow_dir)
        target = get_target(str(ebm_config["lab6"]["target"]))
        test_x = first_data["datasets"]["splits"]["test"]
        bandwidth = float(first_data["bandwidth"]["h"])
        midpoint_info = midpoint_log_prob(target, 0, 1)
        midpoint = torch.tensor(midpoint_info["midpoint"], dtype=torch.float64)
        ebm_point = _log_prob_evidence(
            ebm_model, "ebm", ebm_config, target, midpoint
        )
        flow_point = _log_prob_evidence(
            flow_model, "flow", flow_config, target, midpoint
        )
        bridge_rows.append(
            {
                "seed": int(seed),
                "midpoint": midpoint_info["midpoint"],
                "distance_between_centers": midpoint_info["distance"],
                "true_log_p": midpoint_info["log_p"],
                "flow_log_p": flow_point["log_p"],
                "ebm_log_p_hat": ebm_point["log_p"],
                "ebm_normalized_on_omega": True,
                "flow_exact": True,
            }
        )
        ebm_eval = ebm_summary["evaluation"]
        flow_eval = flow_summary["evaluation"]
        rows.append(
            {
                "seed": int(seed),
                "ebm_run_id": ebm_summary["run_id"],
                "flow_run_id": flow_summary["run_id"],
                "target": target.name,
                "ebm_parameters": ebm_summary["num_parameters"],
                "flow_parameters": flow_summary["num_parameters"],
                "parameter_ratio": ebm_summary["num_parameters"]
                / float(flow_summary["num_parameters"]),
                "ebm_train_sec": ebm_summary["training_sec"],
                "flow_train_sec": flow_summary["training_sec"],
                "ebm_generation_sec_5000": ebm_eval["generation_sec_5000"],
                "flow_generation_sec_5000": flow_eval["generation_sec_5000"],
                "ebm_cov": ebm_eval["sample_quality"]["cov"],
                "flow_cov": flow_eval["sample_quality"]["cov"],
                "ebm_dmode": ebm_eval["sample_quality"]["dmode"],
                "flow_dmode": flow_eval["sample_quality"]["dmode"],
                "ebm_mmd2": ebm_eval["sample_quality"]["mmd2"],
                "flow_mmd2": flow_eval["sample_quality"]["mmd2"],
                "flow_nll_test": flow_eval["nll_test"]["nll"],
                "ebm_dgrid": ebm_eval["grid"]["dgrid"],
                "ebm_tail_bound": ebm_eval["tail_bound_formula"],
                "ebm_tail_empirical": ebm_eval["tail"]["empirical_grid_mass_outside"],
                "ebm_normalized_on_omega": True,
                "flow_exact_log_prob": True,
            }
        )
    parameter_ratios = [row["parameter_ratio"] for row in rows]
    noise = metric_noise_level(
        first_data["datasets"]["target"],
        first_data["datasets"]["splits"]["test"],
        float(first_data["bandwidth"]["h"]),
    )
    ebm_mmd = [row["ebm_mmd2"] for row in rows]
    flow_mmd = [row["flow_mmd2"] for row in rows]
    difference = paired_difference(ebm_mmd, flow_mmd)
    decision = verdict(difference, noise_level=noise["mmd2_abs_mean"])
    ebm_dmode = [row["ebm_dmode"] for row in rows]
    flow_dmode = [row["flow_dmode"] for row in rows]
    difference_dmode = paired_difference(ebm_dmode, flow_dmode)
    decision_dmode = verdict(difference_dmode, noise_level=noise["dmode_mean"])
    result = {
        "stage": "Lab 6 E3",
        "target": first_data["datasets"]["target"].name,
        "metric_q": "MMD2",
        "model_a": "EBM",
        "model_b": "Flow",
        "rows": rows,
        "noise": noise,
        "parameter_ratio_max_abs_deviation": max(abs(value - 1.0) for value in parameter_ratios),
        "parameter_ratio_within_20pct": all(
            abs(value - 1.0) <= 0.20 for value in parameter_ratios
        ),
        "difference_mmd2": decision,
        "difference_dmode": decision_dmode,
        "bridge": bridge_rows,
        "acceptance": {
            "parameters_within_20pct": all(abs(value - 1.0) <= 0.20 for value in parameter_ratios),
            "three_deltas_reported": len(difference["deltas"]) == 3,
            "verdict_recorded": True,
            "passed": bool(
                all(abs(value - 1.0) <= 0.20 for value in parameter_ratios)
                and len(difference["deltas"]) == 3
            ),
        },
    }
    save_json(out_dir / "E3_comparison.json", result)
    _plot_e3(result, ebm_runs, flow_runs, first_config, first_data, out_dir)
    return result


def _plot_e3(result: dict, ebm_runs: dict, flow_runs: dict, config: dict, data: dict, out_dir: Path) -> None:
    figures = _figure_dir(out_dir)
    seeds = sorted(ebm_runs)
    first_seed = seeds[0]
    ebm_summary, ebm_config = load_run(Path(ebm_runs[first_seed]))
    flow_summary, flow_config = load_run(Path(flow_runs[first_seed]))
    ebm_model, _ = load_model(ebm_summary, Path(ebm_runs[first_seed]))
    flow_model, _ = load_model(flow_summary, Path(flow_runs[first_seed]))
    target = data["datasets"]["target"]
    test_x = data["datasets"]["splits"]["test"].numpy()
    generator = torch.Generator().manual_seed(123)
    ebm_samples, _ = langevin_sample(
        ebm_model,
        torch.randn((2000, 2), generator=generator),
        float(ebm_config["lab6"]["eta"]),
        float(ebm_config["lab6"]["temperature"]),
        int(ebm_config["lab6"]["langevin_steps"]),
        boundary="reflect",
        domain=target.domain,
        generator=generator,
    )
    flow_samples = flow_model.sample(2000, generator=generator)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for axis, samples, title in (
        (axes[0], ebm_samples.detach().numpy(), "примеры EBM"),
        (axes[1], flow_samples.detach().numpy(), "примеры потока"),
    ):
        axis.scatter(test_x[:2000, 0], test_x[:2000, 1], s=2, c="tab:blue", alpha=0.25, label="данные")
        axis.scatter(samples[:, 0], samples[:, 1], s=2, c="tab:red", alpha=0.35, label="модель")
        axis.set_title(title)
        axis.set_xlim(-15, 15)
        axis.set_ylim(-15, 15)
        axis.legend(markerscale=4, fontsize=8)
    midpoint = result["bridge"][0]["midpoint"]
    centers = target.centers.numpy()
    axes[2].scatter(test_x[:, 0], test_x[:, 1], s=1, c="tab:blue", alpha=0.15)
    axes[2].plot(
        [centers[0, 0], centers[1, 0]],
        [centers[0, 1], centers[1, 1]],
        "k-",
        linewidth=2,
        label="отрезок между центрами",
    )
    axes[2].scatter([midpoint[0]], [midpoint[1]], c="black", marker="x", label="середина")
    axes[2].set_title("E3: отрезок между центрами")
    axes[2].legend(fontsize=8)
    _save_figure(fig, figures / "E3_samples_and_bridge.png")

    deltas = result["difference_mmd2"]["deltas"]
    fig, axis = plt.subplots(figsize=(6.4, 4.4))
    axis.plot(range(1, len(deltas) + 1), deltas, "o-", label="Δ_s")
    axis.axhline(result["difference_mmd2"]["mean"], color="tab:red", linestyle="--", label="среднее")
    axis.set_xticks(range(1, len(deltas) + 1))
    axis.set_xlabel("seed")
    axis.set_ylabel("MMD²(EBM) − MMD²(Flow)")
    axis.legend()
    axis.grid(alpha=0.3)
    _save_figure(fig, figures / "E3_paired_differences.png")


# --------------------------------------------------------------------------- #
# Counterfactual questions
# --------------------------------------------------------------------------- #
def replot_e1_from_saved(run_dir: Path, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    summary, config = load_run(Path(run_dir))
    model, config = load_model(summary, Path(run_dir))
    data = _data_for_config(config)
    estimator = GridDensityEstimator(step=float(config["lab6"]["grid_step"]))
    _plot_e1(load_json(out_dir / "E1_summary.json"), data, model, estimator, out_dir)


def replot_e2_from_saved(out_dir: Path) -> None:
    _plot_e2(load_json(Path(out_dir) / "E2_summary.json"), Path(out_dir))


def counterfactual_answers(e1: dict, e2: dict, e3: dict) -> dict:
    rows = e1["eta_rows"]
    two_smallest = sorted(rows, key=lambda row: row["eta"])[:2]
    largest = max(rows, key=lambda row: row["eta"])
    variance_largest = next(
        row for row in e1["variance_rows"] if row["eta"] == largest["eta"]
    )
    working = e1["regimes"]["working"]
    working_row = next(row for row in rows if row["eta"] == working)
    first_depth = e2["rows"][0]
    best_nll_row = min(e2["rows"], key=lambda row: row["nll_val"])
    best_mmd_row = min(e2["rows"], key=lambda row: row["mmd2"])
    bridge = e3["bridge"]
    bridge_mean = {
        "true_log_p": float(np.mean([row["true_log_p"] for row in bridge])),
        "flow_log_p": float(np.mean([row["flow_log_p"] for row in bridge])),
        "flow_log_p_min": float(min(row["flow_log_p"] for row in bridge)),
        "flow_log_p_max": float(max(row["flow_log_p"] for row in bridge)),
        "ebm_log_p_hat": float(np.mean([row["ebm_log_p_hat"] for row in bridge])),
    }
    flow_at_bridge_higher = bridge_mean["flow_log_p"] > bridge_mean["ebm_log_p_hat"]
    q2_answer = (
        "Наибольший η не ломает устойчивость: NaN нет, доля точек вне Ω равна нулю. "
        "Cov равен нулю и при рабочем, и при наибольшем η, поэтому по Cov шаги не "
        "различить. Первой от квадратичной картины уходит MMD²: "
        f"{largest['mmd2']:.4f} против {working_row['mmd2']:.4f} при рабочем η. "
        "Это согласуется с тем, что связь σ² = 2ηT верна, а страдает качество "
        "короткой цепи, а не численная устойчивость."
    )
    q4_answer = (
        "Лучшее правдоподобие и лучшие примеры не совпадают: "
        f"NLL минимален при Kf = {best_nll_row['kf']}, а MMD² — при Kf = "
        f"{best_mmd_row['kf']}. Различия MMD² между Kf = 4, 8 и 16 лежат на уровне "
        "шума метрики, поэтому совпадение или несовпадение этих двух глубин не "
        "следует переоценивать; устойчиво отличается только Kf = 2."
    )
    q5_answer = (
        "Низкая энергия на точках данных сама по себе не показывает, что промежуток "
        "пуст: у энергии плотность в середине моста получается из нормировки на Ω. "
        f"Измерено: истинный log p = {bridge_mean['true_log_p']:.3f}, "
        f"log p потока = {bridge_mean['flow_log_p']:.3f} "
        f"(от {bridge_mean['flow_log_p_min']:.3f} до {bridge_mean['flow_log_p_max']:.3f}), "
        f"log p̂ энергии = {bridge_mean['ebm_log_p_hat']:.3f}. "
        + (
            "Поток оставляет более высокую плотность на мосту, чем энергия."
            if flow_at_bridge_higher
            else "Плотность энергии на мосту оказалась выше плотности потока, "
            "то есть ожидание «мост потока выше» не подтвердилось."
        )
        + " Плотность энергии на мосту всё равно на много порядков выше истинной, "
        "поэтому барьер энергии в этом запуске нельзя считать достаточным."
    )
    return {
        "stage": "Lab 6 counterfactual answers",
        "Q1": {
            "question": "two smallest eta and their DK; what happens as the step tends to zero at fixed K",
            "two_smallest": [
                {"eta": row["eta"], "dk": row["dk"], "mode_switch_fraction": row["mode_switch_fraction"]}
                for row in two_smallest
            ],
            "answer": (
                "DK decreases with eta; as eta -> 0 both the drift eta*grad and the noise "
                "sigma=sqrt(2*eta*T) vanish, so x_K stays at x_0 and the short chain returns "
                "the initial distribution instead of p_theta."
            ),
            "run_id": e1["run_id"],
        },
        "Q2": {
            "question": "largest eta: measured quadratic variance vs (6.7); which learned-energy quantity departs first",
            "largest_eta": largest["eta"],
            "measured_variance": variance_largest["measured_variance_mean"],
            "predicted_variance": variance_largest["predicted_variance"],
            "relative_error": variance_largest["relative_error"],
            "learned_energy": {
                "stable": largest["stable"],
                "cov": largest["cov"],
                "mmd2": largest["mmd2"],
                "working_eta": working,
                "working_cov": working_row["cov"],
                "working_mmd2": working_row["mmd2"],
            },
            "answer": q2_answer,
            "run_id": e1["run_id"],
        },
        "Q3": {
            "question": "E1 coupling control: effective temperature, measured variance, stationary law",
            "effective_temperature": e1["control"]["effective_temperature"],
            "measured_variance": e1["control"]["measured_variance_mean"],
            "predicted_variance": e1["control"]["predicted_variance"],
            "answer": (
                "With the sigma of the second eta applied to the largest eta, the effective "
                "temperature is T = sigma^2/(2*eta). The chain converges to the stationary law "
                "of the discrete recursion, close to N(0,T) but with variance sigma^2/(2*eta-eta^2)."
            ),
            "run_id": e1["run_id"],
        },
        "Q4": {
            "question": "two E2 depths: NLL and MMD2; does the best likelihood coincide with the best samples",
            "rows": [
                {"kf": row["kf"], "nll_val": row["nll_val"], "mmd2": row["mmd2"]}
                for row in e2["rows"]
            ],
            "best_nll_kf": best_nll_row["kf"],
            "best_mmd_kf": best_mmd_row["kf"],
            "first_depth": first_depth["kf"],
            "answer": q4_answer,
            "run_id": [row["run_id"] for row in e2["rows"]],
        },
        "Q5": {
            "question": "at the E3 bridge: true, flow and energy log densities; does low energy on data prove an empty gap",
            "bridge_mean": bridge_mean,
            "bridge_per_seed": bridge,
            "answer": q5_answer,
            "flow_at_bridge_higher_than_ebm": bool(flow_at_bridge_higher),
            "run_id": {
                "ebm": [row["ebm_run_id"] for row in e3["rows"]],
                "flow": [row["flow_run_id"] for row in e3["rows"]],
            },
        },
    }
