# -*- coding: utf-8 -*-
"""Deterministic full-validation L_simple for frozen Lab 7 checkpoints.

Two protocols are reported for every frozen checkpoint:

``uniform_t``
    Matches the training objective.  Every val point draws
    ``DRAWS_PER_POINT`` independent timesteps t ~ Uniform{1,...,T} and
    independent Gaussian noise from a seed shared by all checkpoints; the
    per-example squared errors are averaged over all val points and draws.
    The result estimates E_{x~val, t~U{1..T}, eps~N(0,I)}[L_simple] and is the
    full-validation counterpart of the training loss.

``legacy_log_grid``
    The historical diagnostic kept for continuity: a geometric timestep grid
    (18 requested values, fewer distinct values after rounding) averaged with
    equal weight per timestep.  It over-represents small t and is therefore a
    low-t-weighted diagnostic, not an estimate of the training-time
    expectation.

All evaluation is read-only and deterministic; checkpoints are never updated.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from .diffusion.forward import q_sample
from .diffusion.objectives import epsilon_mse
from .lab7_analysis import data_from_config, load_model, load_run, schedule_from_config, target_from_config
from .utils import resolve_project_path, save_json

ANALYSIS = resolve_project_path("实验结果/实验7/分析")
OUTPUT = ANALYSIS / "Lab7_full_val_lsimple.json"
TAGS = ["e1_linear", "e1_cosine", "e3_cosine_s1", "e3_cosine_s2", "e3_cosine_s3",
        "e3_linear_s1", "e3_linear_s2", "e3_linear_s3", "q1_T5000"]

DRAWS_PER_POINT = 50
BATCH_SIZE = 1024
TIMESTEP_SEED = 31007
NOISE_SEED = 41017
LEGACY_GRID_POINTS = 18
LEGACY_NOISE_SEED_BASE = 2000

# Values produced by the original log-grid protocol and recorded in
# Lab7_full_val_lsimple.json at commit 241ccf1.  They are retained as the
# historical low-t diagnostic and re-checked by recomputation below.
LEGACY_HISTORY_AT_241CCF1 = {
    "e1_linear": 0.5625632281880826,
    "e1_cosine": 0.6474306051455,
    "e3_cosine_s1": 0.6474306051455,
    "e3_cosine_s2": 0.6473099754109759,
    "e3_cosine_s3": 0.6467757628997788,
    "e3_linear_s1": 0.5625632281880826,
    "e3_linear_s2": 0.5609154534485081,
    "e3_linear_s3": 0.5634459703270456,
    "q1_T5000": 0.5526457484100118,
}


def _find_run(tag: str) -> Path:
    root = resolve_project_path("实验结果/实验7/runs")
    for path in root.glob("*/summary.json"):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("tag") == tag:
            return path.parent
    raise FileNotFoundError(tag)


def uniform_t_draws(num_points: int, draws: int, T: int, seed: int = TIMESTEP_SEED) -> torch.Tensor:
    """Independent t ~ Uniform{1,...,T} for every (val point, draw) pair."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(1, int(T) + 1, (int(num_points), int(draws)), generator=generator, dtype=torch.long)


def uniform_noise_draws(num_points: int, draws: int, dim: int, seed: int = NOISE_SEED,
                        dtype: torch.dtype = torch.float32) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((int(num_points), int(draws), int(dim)), generator=generator, dtype=dtype)


def legacy_t_grid(T: int) -> list[int]:
    grid = sorted(set(
        [1, int(T)] + [max(1, int(round(float(x)))) for x in np.geomspace(1, int(T), LEGACY_GRID_POINTS)]
    ))
    return [int(value) for value in grid]


def two_level_standard_error(point_means: torch.Tensor, point_vars: torch.Tensor,
                             draws: int) -> dict[str, float]:
    """Nested Monte Carlo error for mean over val points then timestep draws."""
    n = int(point_means.numel())
    se_val = float(point_means.std(unbiased=True) / math.sqrt(n))
    se_draw = float((point_vars.mean() / float(draws)).sqrt() / math.sqrt(n))
    return {
        "se_val_points": se_val,
        "se_timestep_draws": se_draw,
        "standard_error": math.hypot(se_val, se_draw),
    }


def uniform_protocol(model, val: torch.Tensor, schedule, draws: int = DRAWS_PER_POINT,
                     batch_size: int = BATCH_SIZE) -> dict:
    num_points, dim = val.shape
    t_all = uniform_t_draws(num_points, draws, schedule.T)
    noise_all = uniform_noise_draws(num_points, draws, dim, dtype=val.dtype)
    flat_t = t_all.reshape(-1)
    flat_noise = noise_all.reshape(-1, dim)
    losses = torch.empty(num_points * draws, dtype=val.dtype)
    total = num_points * draws
    with torch.no_grad():
        for start in range(0, total, batch_size):
            index = torch.arange(start, min(start + batch_size, total))
            point = index // draws
            x_t, _ = q_sample(val[point], flat_t[index], schedule, noise=flat_noise[index])
            prediction = model(x_t, flat_t[index])
            losses[index] = ((prediction - flat_noise[index]) ** 2).flatten(1).mean(dim=1)
    losses = losses.reshape(num_points, draws)
    point_means = losses.mean(dim=1)
    point_vars = losses.var(dim=1, unbiased=True)
    stats = two_level_standard_error(point_means, point_vars, draws)
    return {
        "lsimple": float(point_means.mean()),
        "standard_error": stats["standard_error"],
        "se_val_points": stats["se_val_points"],
        "se_timestep_draws": stats["se_timestep_draws"],
        "num_val_points": int(num_points),
        "draws_per_point": int(draws),
        "num_evaluations": int(total),
        "t_distribution": "Uniform{1,...,T}",
        "mean_sampled_t": float(t_all.float().mean()),
        "protocol": (
            f"all {num_points} val points; each point draws {draws} independent t ~ Uniform{{1,...,T}} "
            "and independent Gaussian noise from a shared fixed seed; batched evaluation; "
            "two-level standard error over val points and timestep draws"
        ),
    }


def legacy_protocol(model, val: torch.Tensor, schedule) -> dict:
    grid = legacy_t_grid(schedule.T)
    values = []
    with torch.no_grad():
        for t in grid:
            t_tensor = torch.full((val.shape[0],), int(t), dtype=torch.long)
            noise = torch.randn(
                val.shape, generator=torch.Generator().manual_seed(LEGACY_NOISE_SEED_BASE + int(t))
            )
            x_t, _ = q_sample(val, t_tensor, schedule, noise=noise)
            values.append(float(epsilon_mse(model(x_t, t_tensor), noise).item()))
    return {
        "lsimple": float(np.mean(values)),
        "num_requested_t": LEGACY_GRID_POINTS,
        "num_distinct_t": len(grid),
        "mean_t": float(np.mean(grid)),
        "t_grid": grid,
        "protocol": (
            "equal weight per timestep on a geometric grid; over-represents small t "
            "and is not an estimate of the training-time Uniform{1,...,T} expectation"
        ),
    }


def build_audit() -> dict:
    rows = []
    for tag in TAGS:
        run_dir = _find_run(tag)
        summary, config = load_run(run_dir)
        schedule = schedule_from_config(config)
        target = target_from_config(config)
        data = data_from_config(config, target)
        standardizer = data["datasets"]["standardizer"]
        val = standardizer.standardize(data["datasets"]["splits"]["val"]).float()
        model, _ = load_model(summary, run_dir)
        uniform = uniform_protocol(model, val, schedule)
        legacy = legacy_protocol(model, val, schedule)
        historical = LEGACY_HISTORY_AT_241CCF1[tag]
        legacy["historical_value_at_241ccf1"] = historical
        legacy["reproduced"] = bool(abs(legacy["lsimple"] - historical) <= 1e-6)
        rows.append({
            "tag": tag,
            "run_id": summary["run_id"],
            "probe_512_val_loss": summary["final_val_loss"],
            "T": int(schedule.T),
            "uniform_t": uniform,
            "legacy_log_grid": legacy,
        })
        print(
            f"{tag}: uniform_t={uniform['lsimple']:.6f} (SE {uniform['standard_error']:.6f}) "
            f"legacy={legacy['lsimple']:.6f} reproduced={legacy['reproduced']}",
            flush=True,
        )

    linear = next(row for row in rows if row["tag"] == "e1_linear")
    cosine = next(row for row in rows if row["tag"] == "e1_cosine")
    return {
        "stage": "Lab 7 full-validation L_simple audit (protocol v2)",
        "protocol_version": 2,
        "settings": {
            "draws_per_point": DRAWS_PER_POINT,
            "batch_size": BATCH_SIZE,
            "timestep_seed": TIMESTEP_SEED,
            "noise_seed": NOISE_SEED,
            "shared_draw_stream_across_checkpoints": True,
            "legacy_grid_requested": LEGACY_GRID_POINTS,
            "legacy_noise_seed_base": LEGACY_NOISE_SEED_BASE,
            "data_role": (
                "frozen val split of the Lab 7 target, all 5000 points, no subsampling; "
                "test split is not used for this audit"
            ),
            "training_objective": (
                "each training example draws t ~ Uniform{1,...,T} and eps ~ N(0,I) independently"
            ),
        },
        "note": (
            "Training-time final_val_loss is a fixed 512-point probe with fixed t/noise and is "
            "not a full-validation estimate. The uniform_t values estimate the same expectation "
            "as the training objective over all 5000 val points; the legacy_log_grid values are "
            "retained only as a historical low-t-weighted diagnostic. Historical training records "
            "are not modified and no checkpoint was retrained."
        ),
        "e1_ordering": {
            "linear_uniform_t": linear["uniform_t"]["lsimple"],
            "cosine_uniform_t": cosine["uniform_t"]["lsimple"],
            "linear_lower_uniform_t": bool(
                linear["uniform_t"]["lsimple"] < cosine["uniform_t"]["lsimple"]
            ),
            "linear_legacy_grid": linear["legacy_log_grid"]["lsimple"],
            "cosine_legacy_grid": cosine["legacy_log_grid"]["lsimple"],
            "linear_lower_legacy_grid": bool(
                linear["legacy_log_grid"]["lsimple"] < cosine["legacy_log_grid"]["lsimple"]
            ),
        },
        "rows": rows,
    }


def main() -> None:
    save_json(OUTPUT, build_audit())
    print(json.dumps(json.loads(OUTPUT.read_text(encoding="utf-8")), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
