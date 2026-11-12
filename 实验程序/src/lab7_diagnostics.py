# -*- coding: utf-8 -*-
"""Lab 7 Task 4 diagnostics: timestep errors, score fields, trajectories."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .diffusion.parameterizations import EpsilonParameterization, ExactEpsilonPredictor
from .diffusion.samplers import ddpm_sample
from .diagnostics.score_field import score_field
from .diagnostics.timestep_error import timestep_errors
from .diagnostics.trajectory import mode_trajectory
from .lab7_analysis import (
    RU,
    FIGURE_DIR,
    data_from_config,
    load_model,
    load_run,
    schedule_from_config,
    target_from_config,
)
from .lab7_experiments import ANALYSIS, RUNS_ROOT, ensure_plan, summary_for_tag
from .engine.progress import ProgressTracker, mark_completed
from .utils import resolve_project_path, save_json


def _run_dir_for(tag: str) -> Path:
    summary = summary_for_tag(tag)
    if summary is None:
        raise RuntimeError(f"run {tag} not found")
    return resolve_project_path(summary["run_dir"])


def _diagnose(kind: str) -> dict:
    run_dir = _run_dir_for(f"e1_{kind}")
    summary, config = load_run(run_dir)
    schedule = schedule_from_config(config)
    target = target_from_config(config)
    data = data_from_config(config, target)
    standardizer = data["datasets"]["standardizer"]
    model, _ = load_model(summary, run_dir)
    exact = ExactEpsilonPredictor(target, schedule, standardizer)
    val_std = standardizer.standardize(data["datasets"]["splits"]["val"])[:1000].float()
    grid = sorted(
        set([1, schedule.T] + [max(1, int(round(x))) for x in np.geomspace(1, schedule.T, 18)])
    )
    errors = timestep_errors(
        model, exact, schedule, val_std, grid, EpsilonParameterization()
    )
    levels = [max(1, int(round(fraction * schedule.T))) for fraction in (0.1, 0.3, 0.6, 0.9)]
    score = score_field(
        model, exact, schedule, target, standardizer, levels, grid_size=41, extent=3.0
    )
    keep = sorted({max(1, int(round(fraction * schedule.T))) for fraction in (0.8, 0.6, 0.4, 0.2, 0.05)})
    generator = torch.Generator().manual_seed(9100)
    x_T = torch.randn((1000, 2), generator=generator)
    samples_std, info = ddpm_sample(model, schedule, x_T, keep=keep, generator=generator)
    trajectory = mode_trajectory(info["saved"], schedule, target, standardizer, samples_std)
    return {
        "schedule": kind,
        "run_id": summary["run_id"],
        "timestep_errors": errors,
        "score_field": score,
        "trajectory": trajectory,
        "num_trajectories": 1000,
    }


def _plot(results: dict, out_dir: Path) -> None:
    figures = Path(out_dir) / FIGURE_DIR
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for kind, result in results.items():
        rows = result["timestep_errors"]
        axes[0].plot([row["t"] for row in rows], [row["E_eps"] for row in rows], "o-", label=f"{RU[kind]} E_ϵ")
        axes[0].plot([row["t"] for row in rows], [row["E_eps_star"] for row in rows], "--", label=f"{RU[kind]} E*")
        axes[0].plot([row["t"] for row in rows], [row["E_net"] for row in rows], ":", label=f"{RU[kind]} E_net")
        axes[1].plot([row["t"] for row in rows], [row["E_x0"] for row in rows], "o-", label=RU[kind])
    axes[0].set_ylabel("ошибка на размерность")
    axes[1].set_ylabel("E_x0")
    for axis in axes:
        axis.set_xlabel("t")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "D_timestep_errors.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for axis, level in zip(axes.flat, results["linear"]["score_field"]["levels"]):
        image = axis.imshow(
            np.asarray(level["cosine_map"]),
            origin="lower",
            extent=[-3, 3, -3, 3],
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        axis.set_title(f"t={level['t']} (t/T={level['t_over_T']:.2f})")
        fig.colorbar(image, ax=axis, fraction=0.046)
    fig.tight_layout()
    fig.savefig(figures / "D_score_cosine.png", dpi=170)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.0, 4.2))
    for kind, result in results.items():
        rows = result["trajectory"]["rows"]
        axis.plot([row["t_over_T"] for row in rows], [row["fraction_matching_final"] for row in rows], "o-", label=RU[kind])
    axis.set_xlabel("t/T")
    axis.set_ylabel("доля, выбравших итоговую моду")
    axis.set_xlim(1.0, 0.0)
    axis.grid(alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(figures / "D_trajectory_modes.png", dpi=170)
    plt.close(fig)


def phase_diagnostics() -> dict:
    plan = ensure_plan()
    tracker = ProgressTracker(plan, "diagnostics", min_interval_sec=5.0)
    try:
        results = {kind: _diagnose(kind) for kind in ("linear", "cosine")}
        _plot(results, ANALYSIS)
        tracker.finish()
    except Exception as error:  # noqa: BLE001
        tracker.fail(str(error))
        raise
    mark_completed(plan, "diagnostics")
    result = {"stage": "Lab 7 diagnostics", "results": results}
    save_json(ANALYSIS / "Lab7_diagnostics.json", result)
    return result
