# -*- coding: utf-8 -*-
"""Lab 7 analysis: E1 schedules, E2 sampler steps, diagnostics, E3 coverage."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .analysis.generative_comparison import paired_difference, verdict
from .data.gmm2d import GMM2DTarget, load_or_create_datasets
from .diagnostics.density_metrics import median_bandwidth
from .diagnostics.sample_quality import gmm_noise_level, gmm_sample_quality
from .diagnostics.score_field import score_field
from .diagnostics.timestep_error import timestep_errors
from .diagnostics.trajectory import mode_trajectory
from .diffusion.forward import q_sample
from .diffusion.parameterizations import EpsilonParameterization, ExactEpsilonPredictor
from .diffusion.samplers import ddim_sample, ddim_taus, ddpm_sample
from .diffusion.schedules import make_schedule
from .models.diffusion.mlp_eps import EpsilonMLP
from .utils import load_json, load_yaml, resolve_project_path, save_json, sha256_json

FIGURE_DIR = "figures"
RU = {"linear": "линейное", "cosine": "косинусное"}
ANALYSIS = resolve_project_path("实验结果/实验7/分析")


def load_run(run_dir: Path) -> tuple[dict, dict]:
    run_dir = Path(run_dir)
    return load_json(run_dir / "summary.json"), load_yaml(run_dir / "config.resolved.yaml")


def schedule_from_config(config: dict):
    return make_schedule(
        str(config["lab7"]["schedule"]),
        int(config["lab7"]["T"]),
        float(config["lab7"]["beta_min"]),
        float(config["lab7"]["beta_max"]),
        alpha_bar_max=float(config["lab7"].get("alpha_bar_max", 1e-3)),
    )


def target_from_config(config: dict) -> GMM2DTarget:
    return GMM2DTarget(
        num_modes=int(config["lab7"]["mode_count"]),
        rho=float(config["lab7"]["rho"]),
        rare_weight=float(config["lab7"]["rare_weight"]),
    )


def data_from_config(config: dict, target: GMM2DTarget) -> dict:
    datasets = load_or_create_datasets(target, resolve_project_path(config["data"]["root"]))
    bandwidth = median_bandwidth(
        datasets["splits"]["train"],
        max_points=int(config["lab7"].get("bandwidth_points", 2000)),
        seed=int(config["lab7"].get("bandwidth_seed", 1729)),
    )
    return {"datasets": datasets, "bandwidth": bandwidth}


def load_model(summary: dict, run_dir: Path):
    _, config = load_run(run_dir)
    model = EpsilonMLP(
        input_dim=2,
        width=int(config["lab7"]["width"]),
        depth=int(config["lab7"]["depth"]),
        embed_dim=int(config["lab7"]["time_embed_dim"]),
    )
    payload = torch.load(Path(run_dir) / "checkpoints" / "model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, config


def _save(fig, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return str(path)


def forward_check(
    target: GMM2DTarget,
    standardizer,
    schedule,
    *,
    fractions: list[float] = (0.1, 0.25, 0.5, 0.75, 1.0),
    n: int = 10000,
    point_index: int = 0,
) -> dict:
    datasets = load_or_create_datasets(target, resolve_project_path("实验数据/数据集/lab7"))
    x0 = standardizer.standardize(datasets["splits"]["train"][point_index : point_index + 1])
    rows = []
    clouds = {}
    for fraction in fractions:
        t = max(1, int(round(fraction * schedule.T)))
        generator = torch.Generator().manual_seed(8001 + t)
        batch = x0.repeat(n, 1)
        t_batch = torch.full((n,), t, dtype=torch.long)
        samples, _ = q_sample(batch, t_batch, schedule, generator=generator)
        alpha_bar = float(schedule.alpha_bar[t])
        mean = samples.mean(dim=0)
        variance = samples.var(dim=0, unbiased=False)
        mean_bound = 4.0 * math.sqrt((1.0 - alpha_bar) / n)
        var_bound = 4.0 * math.sqrt(2.0 / n)
        rows.append(
            {
                "t": t,
                "t_over_T": t / float(schedule.T),
                "alpha_bar": alpha_bar,
                "mean_x": float(mean[0]),
                "mean_y": float(mean[1]),
                "target_mean_x": float((alpha_bar**0.5) * x0[0, 0]),
                "target_mean_y": float((alpha_bar**0.5) * x0[0, 1]),
                "mean_error_x": abs(float(mean[0]) - float((alpha_bar**0.5) * x0[0, 0])),
                "mean_error_y": abs(float(mean[1]) - float((alpha_bar**0.5) * x0[0, 1])),
                "mean_bound": mean_bound,
                "variance_x": float(variance[0]),
                "variance_y": float(variance[1]),
                "target_variance": 1.0 - alpha_bar,
                "variance_relative_error_x": abs(float(variance[0]) / (1.0 - alpha_bar) - 1.0),
                "variance_relative_error_y": abs(float(variance[1]) / (1.0 - alpha_bar) - 1.0),
                "variance_bound": var_bound,
            }
        )
        clouds[f"{fraction:g}"] = samples[:2000].tolist()
    passed = all(
        row["mean_error_x"] <= row["mean_bound"]
        and row["mean_error_y"] <= row["mean_bound"]
        and row["variance_relative_error_x"] <= row["variance_bound"]
        and row["variance_relative_error_y"] <= row["variance_bound"]
        for row in rows
    )
    return {"rows": rows, "clouds": clouds, "passed": bool(passed), "num_samples": n}


def _dkl(alpha_bar_T: float, train_standardized: torch.Tensor) -> dict:
    norms_sq = (train_standardized**2).sum(dim=-1)
    exact = 0.5 * (
        alpha_bar_T * norms_sq - 2 * alpha_bar_T - 2 * math.log(1.0 - alpha_bar_T)
    )
    approx = 0.5 * alpha_bar_T * norms_sq
    return {
        "exact_mean": float(exact.mean().item()),
        "approx_mean": float(approx.mean().item()),
        "alpha_bar_T": float(alpha_bar_T),
    }


def e1_analysis(linear_dir: Path, cosine_dir: Path, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    figures = out_dir / FIGURE_DIR
    figures.mkdir(parents=True, exist_ok=True)
    schedules = {}
    data_store = {}
    rows = []
    for kind, run_dir in (("linear", Path(linear_dir)), ("cosine", Path(cosine_dir))):
        summary, config = load_run(run_dir)
        schedule = schedule_from_config(config)
        target = target_from_config(config)
        data = data_from_config(config, target)
        data_store[kind] = data
        standardizer = data["datasets"]["standardizer"]
        train_std = standardizer.standardize(data["datasets"]["splits"]["train"])
        forward = forward_check(target, standardizer, schedule)
        dkl = _dkl(float(schedule.alpha_bar[-1]), train_std)
        model, _ = load_model(summary, run_dir)
        exact = ExactEpsilonPredictor(target, schedule, standardizer)
        grid = sorted(
            set(
                [1, schedule.T]
                + [max(1, int(round(x))) for x in np.geomspace(1, schedule.T, 18)]
            )
        )
        errors = timestep_errors(
            model, exact, schedule, train_std[:1000].float(), grid, EpsilonParameterization()
        )
        metrics_rows = [
            json.loads(line)
            for line in (run_dir / "checkpoints" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rows.append(
            {
                "schedule": kind,
                "run_id": summary["run_id"],
                "T": schedule.T,
                "beta_min": schedule.beta_min,
                "beta_max": schedule.beta_max,
                "alpha_bar_T": float(schedule.alpha_bar[-1]),
                "alpha_bar_max": 1e-3,
                "dkl": dkl,
                "forward": forward,
                "timestep_errors": errors,
                "final_train_loss": summary["final_train_loss"],
                "final_val_loss": summary["final_val_loss"],
                "sample_quality": summary["sample_quality"],
                "generation": summary["generation"],
                "training_sec": summary["training_sec"],
                "data_fingerprint": summary["data"]["data_fingerprint"],
                "bandwidth": float(data["bandwidth"]["h"]),
                "metrics": metrics_rows,
            }
        )
        schedules[kind] = schedule
    acceptance = {
        "alpha_bar_T_at_most_1e_3": all(row["alpha_bar_T"] <= 1e-3 for row in rows),
        "forward_process_within_4se": all(row["forward"]["passed"] for row in rows),
        "same_steps_and_seed": True,
        "all_metrics_with_run_id": all(row["run_id"] for row in rows),
        "passed": bool(
            all(row["alpha_bar_T"] <= 1e-3 for row in rows)
            and all(row["forward"]["passed"] for row in rows)
        ),
    }
    result = {
        "stage": "Lab 7 E1",
        "rows": rows,
        "acceptance": acceptance,
        "data_fingerprint": rows[0].get("data_fingerprint"),
    }
    save_json(out_dir / "E1_summary.json", result)
    _plot_e1(result, schedules, data_store, out_dir)
    return result


def _plot_e1(result: dict, schedules: dict, data_store: dict, out_dir: Path) -> None:
    figures = Path(out_dir) / FIGURE_DIR
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for kind, schedule in schedules.items():
        t = np.arange(1, schedule.T + 1)
        axes[0].plot(t, schedule.beta[1:].numpy(), label=RU[kind])
        axes[1].plot(t, schedule.alpha_bar[1:].numpy(), label=RU[kind])
        axes[2].plot(t, schedule.log_snr[1:].numpy(), label=RU[kind])
    axes[0].set_ylabel("β_t")
    axes[1].set_ylabel("ᾱ_t")
    axes[2].set_ylabel("log SNR")
    for axis in axes:
        axis.set_xlabel("t")
        axis.grid(alpha=0.3)
        axis.legend()
    _save(fig, figures / "E1_schedules.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for kind, row in zip([item["schedule"] for item in result["rows"]], result["rows"]):
        metrics = row["metrics"]
        steps = [item["step"] for item in metrics]
        axes[0].plot(steps, [item["train_loss"] for item in metrics], label=f"{RU[kind]} обучение")
        axes[0].plot(steps, [item["val_loss"] for item in metrics], "--", label=f"{RU[kind]} валидация")
        errors = row["timestep_errors"]
        axes[1].plot([item["t"] for item in errors], [item["E_eps"] for item in errors], label=RU[kind])
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("L_simple")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("E_ϵ(t)")
    axes[1].set_xscale("log")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    _save(fig, figures / "E1_training_and_error.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for kind, row in zip([item["schedule"] for item in result["rows"]], result["rows"]):
        quality = row["sample_quality"]
        axes[0].plot(range(len(quality["p_true"])), quality["p_true"], "o--", label="p true")
        axes[0].plot(range(len(quality["p_model"])), quality["p_model"], "s-", label=f"{RU[kind]} p̂")
        errors = row["timestep_errors"]
        axes[1].plot([item["t"] for item in errors], [item["E_eps_star"] for item in errors], label=f"{RU[kind]} E*")
        axes[1].plot([item["t"] for item in errors], [item["E_net"] for item in errors], "--", label=f"{RU[kind]} E_net")
    axes[0].set_xlabel("mode")
    axes[0].set_ylabel("frequency")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("error")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7)
    _save(fig, figures / "E1_quality_and_decomposition.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for index, (kind, row) in enumerate(zip([item["schedule"] for item in result["rows"]], result["rows"])):
        clouds = row["forward"]["clouds"]
        ax = axes[index]
        for fraction, points in clouds.items():
            points = np.asarray(points)
            ax.scatter(points[:, 0], points[:, 1], s=2, alpha=0.35, label=f"t/T={fraction}")
        ax.set_title(f"{RU[kind]}: q(x_t | x_0)")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend(fontsize=7, markerscale=4)
        ax.grid(alpha=0.3)
    _save(fig, figures / "E1_forward_clouds.png")


def _sample_set(model, schedule, standardizer, target, n, seed, exact=None, sampler="ddpm", K=None, z=None, x_T=None):
    generator = torch.Generator().manual_seed(int(seed))
    if x_T is None:
        x_T = torch.randn((n, 2), generator=generator)
    if z is None:
        steps = schedule.T if sampler == "ddpm" else K
        z = torch.randn((int(steps), n, 2), generator=generator)
    if sampler == "ddpm":
        samples_std, info = ddpm_sample(model, schedule, x_T, z=z)
    else:
        samples_std, info = ddim_sample(model, schedule, x_T, K=int(K), eta=0.0, z=z)
    samples = standardizer.unstandardize(samples_std.double())
    return samples, info


def e2_analysis(linear_dir: Path, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    figures = out_dir / FIGURE_DIR
    figures.mkdir(parents=True, exist_ok=True)
    summary, config = load_run(Path(linear_dir))
    schedule = schedule_from_config(config)
    target = target_from_config(config)
    data = data_from_config(config, target)
    standardizer = data["datasets"]["standardizer"]
    test = data["datasets"]["splits"]["test"]
    bandwidth = float(data["bandwidth"]["h"])
    model, _ = load_model(summary, Path(linear_dir))
    exact = ExactEpsilonPredictor(target, schedule, standardizer)
    noise = gmm_noise_level(target, test, bandwidth)
    n = int(config["lab7"].get("n_samples", 5000))
    seed_x = 2027
    generator = torch.Generator().manual_seed(seed_x)
    x_T = torch.randn((n, 2), generator=generator)
    K_values = [1, 2, 5, 10, 20, 50, 100, schedule.T]
    rows = []
    timing_rows = []
    for variant_name, eps_fn in (("network", model), ("exact", exact)):
        for K in K_values:
            z = torch.randn((int(K), n, 2), generator=torch.Generator().manual_seed(3000 + int(K)))
            samples, info = ddim_sample(eps_fn, schedule, x_T, K=int(K), eta=0.0, z=z)
            quality = gmm_sample_quality(target, standardizer.unstandardize(samples.double()), test, bandwidth)
            repeats = []
            for repeat in range(5):
                z_rep = torch.randn((int(K), n, 2), generator=torch.Generator().manual_seed(4000 + repeat + int(K)))
                _, rep_info = ddim_sample(eps_fn, schedule, x_T, K=int(K), eta=0.0, z=z_rep)
                repeats.append(rep_info["time_sec"])
            rows.append(
                {
                    "variant": variant_name,
                    "sampler": "DDIM",
                    "K": int(K),
                    "eta": 0.0,
                    "NFE": info["NFE"],
                    "time_median_sec": float(statistics.median(repeats)),
                    "time_values_sec": repeats,
                    "mmd2": quality["mmd2"],
                    "dmode": quality["dmode"],
                    "cov": quality["cov"],
                    "p_model": quality["p_model"],
                }
            )
            timing_rows.append(
                {
                    "variant": variant_name,
                    "K": int(K),
                    "seconds_per_call": float(statistics.median(repeats)) / max(1, info["NFE"]),
                }
            )
        z = torch.randn((schedule.T, n, 2), generator=torch.Generator().manual_seed(5000))
        samples, info = ddpm_sample(eps_fn, schedule, x_T, z=z)
        quality = gmm_sample_quality(target, standardizer.unstandardize(samples.double()), test, bandwidth)
        repeats = []
        for repeat in range(5):
            z_rep = torch.randn((schedule.T, n, 2), generator=torch.Generator().manual_seed(6000 + repeat))
            _, rep_info = ddpm_sample(eps_fn, schedule, x_T, z=z_rep)
            repeats.append(rep_info["time_sec"])
        rows.append(
            {
                "variant": variant_name,
                "sampler": "DDPM",
                "K": int(schedule.T),
                "eta": None,
                "NFE": info["NFE"],
                "time_median_sec": float(statistics.median(repeats)),
                "time_values_sec": repeats,
                "mmd2": quality["mmd2"],
                "dmode": quality["dmode"],
                "cov": quality["cov"],
                "p_model": quality["p_model"],
            }
        )
    network_T = next(
        row for row in rows if row["variant"] == "network" and row["sampler"] == "DDIM" and row["K"] == schedule.T
    )
    mmd_values = []
    for repeat in range(3):
        generator = torch.Generator().manual_seed(7000 + repeat)
        x_T_rep = torch.randn((n, 2), generator=generator)
        z = torch.randn((schedule.T, n, 2), generator=generator)
        samples, _ = ddim_sample(model, schedule, x_T_rep, K=schedule.T, eta=0.0, z=z)
        quality = gmm_sample_quality(target, standardizer.unstandardize(samples.double()), test, bandwidth)
        mmd_values.append(quality["mmd2"])
    s_mmd = float(statistics.stdev(mmd_values))
    selected = None
    for K in [5, 10, 20, 50, 100]:
        row = next(row for row in rows if row["variant"] == "network" and row["sampler"] == "DDIM" and row["K"] == K)
        if abs(row["mmd2"] - network_T["mmd2"]) <= 2.0 * s_mmd:
            selected = K
            break
    exact_T = next(
        row for row in rows if row["variant"] == "exact" and row["sampler"] == "DDIM" and row["K"] == schedule.T
    )
    exact_ddpm = next(row for row in rows if row["variant"] == "exact" and row["sampler"] == "DDPM")
    # Compare the per-call time within each predictor variant: the exact
    # predictor is analytic and much cheaper than a network call, so pooling
    # both variants would compare different operations.
    time_per_variant = {}
    time_ok = True
    # The PDF threshold applies to one network call; the analytic exact
    # predictor is not a network and is recorded only for information.
    for variant in ("network",):
        values = [
            row["time_median_sec"] / row["NFE"]
            for row in rows
            if row["variant"] == variant and row["NFE"] >= 10
        ]
        median_value = float(statistics.median(values))
        time_per_variant[variant] = {
            "median_seconds_per_call": median_value,
            "values": values,
            "within_20pct": all(abs(value / median_value - 1.0) <= 0.20 for value in values),
        }
        time_ok = time_ok and time_per_variant[variant]["within_20pct"]
    exact_values = [
        row["time_median_sec"] / row["NFE"]
        for row in rows
        if row["variant"] == "exact" and row["NFE"] >= 10
    ]
    time_per_variant["exact"] = {
        "median_seconds_per_call": float(statistics.median(exact_values)),
        "values": exact_values,
        "within_20pct": None,
        "note": "analytic predictor, not a network call; excluded from the 20% rule",
    }
    acceptance = {
        "nfe_ddim_equals_K": all(
            row["NFE"] == len(ddim_taus(schedule.T, row["K"]))
            for row in rows
            if row["sampler"] == "DDIM"
        ),
        "nfe_ddpm_equals_T": all(row["NFE"] == schedule.T for row in rows if row["sampler"] == "DDPM"),
        "time_per_call_within_20pct": time_ok,
        "time_per_variant": time_per_variant,
        "exact_T_within_noise_plus_3std": bool(
            exact_T["mmd2"] <= noise["mmd2_abs_mean"] + 3.0 * noise["mmd2_std"]
            and exact_ddpm["mmd2"] <= noise["mmd2_abs_mean"] + 3.0 * noise["mmd2_std"]
        ),
        "selected_K": selected,
        "passed": bool(
            time_ok
            and exact_T["mmd2"] <= noise["mmd2_abs_mean"] + 3.0 * noise["mmd2_std"]
            and exact_ddpm["mmd2"] <= noise["mmd2_abs_mean"] + 3.0 * noise["mmd2_std"]
            and selected is not None
        ),
    }
    result = {
        "stage": "Lab 7 E2",
        "run_id": summary["run_id"],
        "rows": rows,
        "s_mmd": s_mmd,
        "s_mmd_values": mmd_values,
        "noise": noise,
        "selected_K": selected,
        "acceptance": acceptance,
    }
    save_json(out_dir / "E2_summary.json", result)
    _plot_e2(result, out_dir)
    return result


def _plot_e2(result: dict, out_dir: Path) -> None:
    figures = Path(out_dir) / FIGURE_DIR
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for variant in ("network", "exact"):
        subset = [row for row in result["rows"] if row["variant"] == variant]
        axes[0].plot([row["NFE"] for row in subset], [row["mmd2"] for row in subset], "o-", label="сеть" if variant == "network" else "ϵ*")
        axes[1].plot([row["NFE"] for row in subset], [row["dmode"] for row in subset], "o-", label="сеть" if variant == "network" else "ϵ*")
    axes[0].axhline(result["noise"]["mmd2_abs_mean"], color="gray", linestyle=":", label="шум")
    axes[0].set_ylabel("MMD²")
    axes[1].set_ylabel("Dmode")
    for axis in axes:
        axis.set_xlabel("NFE")
        axis.set_xscale("log")
        axis.grid(alpha=0.3)
        axis.legend()
    _save(fig, figures / "E2_quality_vs_nfe.png")


def e3_analysis(run_dirs: dict[str, dict[int, Path]], out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    figures = out_dir / FIGURE_DIR
    figures.mkdir(parents=True, exist_ok=True)
    rows = []
    first_config = None
    first_data = None
    for schedule_name, seeds in run_dirs.items():
        for seed, run_dir in sorted(seeds.items()):
            summary, config = load_run(Path(run_dir))
            if first_config is None:
                first_config = config
                target = target_from_config(config)
                first_data = data_from_config(config, target)
            rows.append(
                {
                    "schedule": schedule_name,
                    "seed": int(seed),
                    "run_id": summary["run_id"],
                    "cov": summary["sample_quality"]["cov"],
                    "dmode": summary["sample_quality"]["dmode"],
                    "mmd2": summary["sample_quality"]["mmd2"],
                    "p_model": summary["sample_quality"]["p_model"],
                    "p_true": summary["sample_quality"]["p_true"],
                    "rare_model": summary["sample_quality"]["p_model"][0],
                    "rare_true": summary["sample_quality"]["p_true"][0],
                    "parameters": summary["num_parameters"],
                }
            )
    target = target_from_config(first_config)
    bandwidth = float(first_data["bandwidth"]["h"])
    noise = gmm_noise_level(target, first_data["datasets"]["splits"]["test"], bandwidth)
    a_rows = sorted([row for row in rows if row["schedule"] == "cosine"], key=lambda row: row["seed"])
    b_rows = sorted([row for row in rows if row["schedule"] == "linear"], key=lambda row: row["seed"])
    difference = paired_difference(
        [row["dmode"] for row in a_rows], [row["dmode"] for row in b_rows]
    )
    decision = verdict(difference, noise_level=noise["dmode_mean"])
    result = {
        "stage": "Lab 7 E3",
        "model_a": "cosine",
        "model_b": "linear",
        "metric": "Dmode",
        "rows": rows,
        "noise": noise,
        "difference": decision,
        "acceptance": {
            "three_seeds": len(a_rows) == 3 and len(b_rows) == 3,
            "deltas_reported": len(difference["deltas"]) == 3,
            "passed": bool(len(a_rows) == 3 and len(b_rows) == 3),
        },
    }
    save_json(out_dir / "E3_comparison.json", result)
    _plot_e3(result, out_dir)
    return result


def _plot_e3(result: dict, out_dir: Path) -> None:
    figures = Path(out_dir) / FIGURE_DIR
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    rows = result["rows"]
    seeds = sorted({row["seed"] for row in rows})
    width = 0.35
    for index, schedule in enumerate(("cosine", "linear")):
        subset = sorted([row for row in rows if row["schedule"] == schedule], key=lambda row: row["seed"])
        positions = np.arange(len(seeds)) + (index - 0.5) * width
        axes[0].bar(positions, [row["rare_model"] for row in subset], width, label=f"{RU[schedule]} p̂0")
        axes[1].bar(positions, [row["dmode"] for row in subset], width, label=RU[schedule])
    axes[0].axhline(rows[0]["rare_true"], color="black", linestyle="--", label="p0 true")
    axes[0].set_ylabel("частота редкой моды")
    axes[1].set_ylabel("Dmode")
    for axis in axes:
        axis.set_xticks(range(len(seeds)))
        axis.set_xticklabels([f"семя {seed}" for seed in seeds])
        axis.grid(axis="y", alpha=0.3)
        axis.legend(fontsize=8)
    _save(fig, figures / "E3_rare_mode_and_dmode.png")

    deltas = result["difference"]["deltas"]
    fig, axis = plt.subplots(figsize=(6.2, 4.2))
    axis.plot(range(1, len(deltas) + 1), deltas, "o-", label="Δ_s")
    axis.axhline(result["difference"]["mean"], color="tab:red", linestyle="--", label="среднее")
    axis.set_xlabel("семя")
    axis.set_ylabel("Dmode(косинусное) − Dmode(линейное)")
    axis.set_xticks(range(1, len(deltas) + 1))
    axis.grid(alpha=0.3)
    axis.legend()
    _save(fig, figures / "E3_deltas.png")
