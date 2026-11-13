# -*- coding: utf-8 -*-
"""Lab 7 counterfactual questions Q1-Q5."""
from __future__ import annotations

import math

import torch

from .data.gmm2d import load_or_create_datasets
from .diffusion.forward import gaussian_dkl_to_standard_normal
from .diffusion.samplers import ddpm_sample
from .diffusion.schedules import make_schedule
from .engine.progress import ProgressTracker, mark_completed
from .lab7_analysis import (
    data_from_config,
    load_model,
    load_run,
    schedule_from_config,
    target_from_config,
)
from .lab7_experiments import (
    ANALYSIS,
    CONFIG_E1,
    ensure_plan,
    summary_for_tag,
    train,
)
from .utils import load_json, resolve_project_path, save_json

T_Q1 = 5000


def _zero_eps(x, t):
    return torch.zeros_like(x)


def _dkl(alpha_bar_T: float, train_standardized: torch.Tensor) -> float:
    norms_sq = (train_standardized**2).sum(dim=-1)
    exact = gaussian_dkl_to_standard_normal(alpha_bar_T, norms_sq, d=2)
    return float(exact.mean().item())


def _analytic_eps0_variance(schedule) -> float:
    variance = 1.0
    for t in range(schedule.T, 1, -1):
        variance = variance / float(schedule.alpha[t]) + float(schedule.posterior_var[t])
    variance = variance / float(schedule.alpha[1])
    return variance


def phase_counterfactuals() -> dict:
    plan = ensure_plan()
    trajectory_tracker = ProgressTracker(plan, "q1_analysis", min_interval_sec=5.0)
    e1 = load_json(ANALYSIS / "E1_summary.json")
    e2 = load_json(ANALYSIS / "E2_summary.json")
    e3 = load_json(ANALYSIS / "E3_comparison.json")
    diagnostics = load_json(ANALYSIS / "Lab7_diagnostics.json")

    # Q1: one additional training with T x10
    q1_summary = train("q1_T5000", config=CONFIG_E1, seed=1, schedule="linear", T=T_Q1, plan=plan)
    q1_dir = resolve_project_path(q1_summary["run_dir"])
    summary, config = load_run(q1_dir)
    schedule_q1 = schedule_from_config(config)
    target = target_from_config(config)
    data = data_from_config(config, target)
    standardizer = data["datasets"]["standardizer"]
    train_std = standardizer.standardize(data["datasets"]["splits"]["train"])
    model, _ = load_model(summary, q1_dir)
    generator = torch.Generator().manual_seed(9200)
    x_T = torch.randn((5000, 2), generator=generator)
    samples_std, info = ddpm_sample(model, schedule_q1, x_T, generator=generator)
    from .diagnostics.sample_quality import gmm_sample_quality

    quality = gmm_sample_quality(
        target,
        standardizer.unstandardize(samples_std.double()),
        data["datasets"]["splits"]["test"],
        float(data["bandwidth"]["h"]),
    )
    e1_linear = next(row for row in e1["rows"] if row["schedule"] == "linear")
    q1 = {
        "T": schedule_q1.T,
        "alpha_bar_T": float(schedule_q1.alpha_bar[-1]),
        "dkl_exact_mean": _dkl(float(schedule_q1.alpha_bar[-1]), train_std),
        "mmd2": quality["mmd2"],
        "dmode": quality["dmode"],
        "cov": quality["cov"],
        "NFE": info["NFE"],
        "time_sec": info["time_sec"],
        "nfe_factor_vs_E1": info["NFE"] / float(e1_linear["generation"]["NFE"]),
        "time_factor_vs_E1": info["time_sec"] / float(e1_linear["generation"]["time_sec"]),
        "e1_linear_mmd2": e1_linear["sample_quality"]["mmd2"],
        "e1_linear_dmode": e1_linear["sample_quality"]["dmode"],
        "run_id": summary["run_id"],
        "answer": (
            "Увеличение T в 10 раз уменьшает alpha_bar_T и расхождение (7.5), но "
            "качество примеров не обязано улучшаться: NFE и время DDPM растут примерно "
            "в 10 раз. Сравнение MMD2/Dmode с E1 показывает, есть ли выигрыш."
        ),
    }

    # Q2: DDPM with eps = 0
    _, linear_config = load_run(resolve_project_path(summary_for_tag("e1_linear")["run_dir"]))
    schedule = schedule_from_config(linear_config)
    generator = torch.Generator().manual_seed(9300)
    x_T0 = torch.randn((5000, 2), generator=generator)
    zero_samples, zero_info = ddpm_sample(_zero_eps, schedule, x_T0, generator=generator)
    measured_variance = float(zero_samples.var(dim=0, unbiased=False).mean().item())
    analytic = _analytic_eps0_variance(schedule)
    q2 = {
        "measured_variance": measured_variance,
        "analytic_variance": analytic,
        "relative_difference": abs(measured_variance - analytic) / analytic,
        "NFE": zero_info["NFE"],
        "answer": (
            "При ϵθ=0 каждый шаг делит xt на sqrt(alpha_t) и добавляет шум с дисперсией "
            "sigma_t^2; дисперсия x0 растёт как произведение 1/alpha_t и не имеет "
            "отношения к данным. Совпадение с аналитикой подтверждает, что сеть — "
            "единственный источник восстановления структуры."
        ),
    }

    # Q3: Lsimple vs sample quality
    linear = next(row for row in e1["rows"] if row["schedule"] == "linear")
    cosine = next(row for row in e1["rows"] if row["schedule"] == "cosine")
    q3 = {
        "linear": {
            "final_val_loss": linear["final_val_loss"],
            "mmd2": linear["sample_quality"]["mmd2"],
            "dmode": linear["sample_quality"]["dmode"],
        },
        "cosine": {
            "final_val_loss": cosine["final_val_loss"],
            "mmd2": cosine["sample_quality"]["mmd2"],
            "dmode": cosine["sample_quality"]["dmode"],
        },
        "snr_fraction_below_0_01": {
            kind: float(
                sum(1 for t in range(1, schedule.T + 1) if float(schedule.snr[t]) < 0.01)
                / schedule.T
            )
            for kind, schedule in (
                ("linear", make_schedule("linear", 500, 1e-4, 0.04)),
                ("cosine", make_schedule("cosine", 500, 1e-4, 0.04)),
            )
        },
        "answer": (
            "Меньшая Lsimple не обязана означать лучшие примеры: Lsimple — взвешенная "
            "сумма ошибок по шагам, а качество определяется вкладом разных шагов. "
            "Сопоставление кривых Eϵ(t) и доли шагов с SNR<0.01 объясняет различие."
        ),
    }

    # Q4: Enet(T) amplification
    q4_rows = {}
    for kind in ("linear", "cosine"):
        result = diagnostics["results"][kind]
        row = max(result["timestep_errors"], key=lambda item: item["t"])
        q4_rows[kind] = {
            "E_net_T": row["E_net"],
            "snr_T": row["snr"],
            "E_net_over_snr": row["E_net"] / row["snr"],
        }
    ddim5 = {
        variant: next(
            row for row in e2["rows"] if row["variant"] == variant and row["sampler"] == "DDIM" and row["K"] == 5
        )["mmd2"]
        for variant in ("network", "exact")
    }
    q4 = {
        "per_schedule": q4_rows,
        "ddim_K5_mmd2_network": ddim5["network"],
        "ddim_K5_mmd2_exact": ddim5["exact"],
        "answer": (
            "Умножение Enet(T) на 1/SNR(T) даёт оценку среднего квадрата отклонения x̂0 "
            "от E[x0|xT] на первом шаге DDIM. Видно ли это усиление в примерах при K=5, "
            "показывает сравнение MMD2 сети и точного предсказателя."
        ),
    }

    # Q5: E3 run with Cov=1 and largest Dmode
    candidates = [row for row in e3["rows"] if row["cov"] == 1.0]
    selected = max(candidates, key=lambda row: row["dmode"]) if candidates else max(e3["rows"], key=lambda row: row["dmode"])
    run_dir = resolve_project_path(summary_for_tag(f"e3_{selected['schedule']}_s{selected['seed']}")["run_dir"])
    summary, config = load_run(run_dir)
    schedule = schedule_from_config(config)
    target = target_from_config(config)
    data = data_from_config(config, target)
    standardizer = data["datasets"]["standardizer"]
    model, _ = load_model(summary, run_dir)
    from .diagnostics.trajectory import mode_trajectory

    keep = sorted({max(1, int(round(f * schedule.T))) for f in (0.8, 0.6, 0.4, 0.2, 0.05)})
    generator = torch.Generator().manual_seed(9400)
    x_T = torch.randn((1000, 2), generator=generator)
    samples_std, info = ddpm_sample(model, schedule, x_T, keep=keep, generator=generator)
    trajectory = mode_trajectory(info["saved"], schedule, target, standardizer, samples_std)
    rare_share = []
    centers_std = (target.centers - standardizer.mean) / standardizer.std
    for t in sorted(info["saved"]):
        state = info["saved"][t]
        alpha_bar = float(schedule.alpha_bar[t])
        distances = ((state.unsqueeze(-2) - (alpha_bar**0.5 * centers_std).unsqueeze(0)) ** 2).sum(-1)
        nearest = distances.argmin(dim=-1)
        rare_share.append({"t": int(t), "t_over_T": int(t) / schedule.T, "rare_share": float((nearest == 0).float().mean())})
    q5 = {
        "run_id": selected["run_id"],
        "schedule": selected["schedule"],
        "seed": selected["seed"],
        "cov": selected["cov"],
        "dmode": selected["dmode"],
        "p_model": selected["p_model"],
        "p_true": selected["p_true"],
        "rare_model": selected["rare_model"],
        "rare_true": selected["rare_true"],
        "trajectory": trajectory,
        "rare_share_by_t": rare_share,
        "answer": (
            "Cov=1 означает только, что каждая мода получила не меньше половины своей "
            "истинной доли; он не различает пере- и недопредставленность. По траекториям "
            "видно, на каком уровне шума формируется доля редкой моды; наибольший Dmode "
            "при Cov=1 указывает на такую моду."
        ),
    }
    result = {"stage": "Lab 7 counterfactual answers", "Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4, "Q5": q5}
    save_json(ANALYSIS / "Q1_Q5_answers.json", result)
    trajectory_tracker.finish()
    mark_completed(plan, "q1_analysis")
    return result
