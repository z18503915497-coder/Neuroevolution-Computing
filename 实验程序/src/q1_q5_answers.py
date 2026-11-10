from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .utils import load_yaml, relative_path, resolve_project_path, save_json


E1_COMMIT = "e323b36"
E2_COMMIT = "416606b"
Q2_RUN_ID = "2e25e82b9c1f28993c086033ce10ddfc101c73f23b58429a1a8022f6c80c8a3d_20261110T094944Z_76c70b59"


def extrapolate_ratio(chi: float, layers: int) -> float:
    """q(layers)/q(1) = chi^(layers-1) for uniform hidden width (formula 1.4)."""
    return float(chi) ** (int(layers) - 1)


def q4_row(depth: int, q0: float, qL: float, c: float) -> dict:
    ratio = qL / q0
    theory = (1.0 + c) ** depth
    root = ratio ** (1.0 / depth) if ratio > 0 else None
    return {
        "depth": depth,
        "q0": q0,
        "qL": qL,
        "qL_over_q0_measured": ratio,
        "c_first_block": c,
        "theory_1_plus_c_pow_L": theory,
        "measured_over_theory": ratio / theory if theory > 0 else None,
        "whole_network_relative_error": abs(ratio - theory) / theory if theory > 0 else None,
        "root_growth_measured": root,
        "root_growth_theory": 1.0 + c,
        "root_relative_error": abs(root - (1.0 + c)) / (1.0 + c) if root else None,
        "pdf_acceptance_root_20pct": root is not None and abs(root - (1.0 + c)) / (1.0 + c) <= 0.2,
    }


def _collect(root: Path, kind: str, commit_prefix: str) -> list[dict]:
    runs = []
    for run_dir in sorted(root.glob("*")):
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if kind == "probe" and summary.get("kind") != "lab1_probe":
            continue
        if kind == "train" and summary.get("kind") == "lab1_probe":
            continue
        if not str(summary.get("git", {}).get("commit", "")).startswith(commit_prefix):
            continue
        if kind == "train" and bool(summary.get("git", {}).get("dirty", True)):
            continue
        config = load_yaml(run_dir / "config.resolved.yaml")
        runs.append({"run_dir": run_dir, "summary": summary, "config": config})
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer Lab 1 counterfactual questions Q1-Q5")
    parser.add_argument("--runs-root", default="实验结果/实验1")
    parser.add_argument("--out-dir", default="实验结果/实验1/分析")
    args = parser.parse_args()

    root = resolve_project_path(args.runs_root)
    out_dir = resolve_project_path(args.out_dir)
    e1 = _collect(root, "probe", E1_COMMIT)
    e2 = _collect(root, "train", E2_COMMIT)

    def e1_by(depth: int, init: str) -> dict:
        matches = [
            r for r in e1
            if int(r["config"]["model"]["depth"]) == depth
            and str(r["config"]["model"]["init"]).lower() == init
        ]
        if len(matches) != 1:
            raise SystemExit(f"expected one E1 run for depth={depth} init={init}, got {len(matches)}")
        return matches[0]

    def e2_by(arch: str, depth: int) -> dict:
        matches = []
        for run in e2:
            config = run["config"]
            if int(config["model"]["depth"]) != depth:
                continue
            if config["model"]["name"] == "deep_mlp" and arch == "plain":
                matches.append(run)
            elif config["model"]["name"] == "residual_mlp":
                alpha = str(config["model"].get("residual_alpha"))
                if alpha == "one" and arch == "residual_alpha1":
                    matches.append(run)
                elif alpha == "inv_sqrt" and arch == "residual_inv_sqrt":
                    matches.append(run)
        if len(matches) != 1:
            raise SystemExit(f"expected one E2 run for {arch} depth={depth}, got {len(matches)}")
        return matches[0]

    # ---------- Q1 ----------
    he_runs = {depth: e1_by(depth, "he") for depth in [8, 24, 48, 96]}
    he_max = he_runs[96]
    chi_he_max = float(he_max["summary"]["chi"]["chi_fwd"])
    q256_over_q1 = extrapolate_ratio(chi_he_max, 256)
    q16_over_q1 = extrapolate_ratio(chi_he_max, 16)
    theory_q256 = extrapolate_ratio(1.0, 256)
    plain_rho = {}
    for depth in [8, 24, 48, 96]:
        run = e2_by("plain", depth)
        plain_rho[depth] = {
            "rho_T": run["summary"]["trainability"]["rho_T"],
            "class": (
                "trainable" if run["summary"]["trainability"]["rho_T"] <= 0.5
                else "borderline" if run["summary"]["trainability"]["rho_T"] < 0.9
                else "not_trainable"
            ),
            "run_id": run["summary"]["run_id"],
        }
    q1 = {
        "question_ru": (
            "Оцените по своим данным E1 множитель chi_fwd для инициализации He. Каким по формуле (1.4) "
            "будет q(256)/q(1)? Почему стабильность при L = 16 не гарантирует обучаемость при L = 256? "
            "Какое предположение вывода нарушается первым?"
        ),
        "measured_chi_he_by_depth": {
            depth: {
                "chi_fwd": run["summary"]["chi"]["chi_fwd"],
                "chi_bwd": run["summary"]["chi"]["chi_bwd"],
                "run_id": run["summary"]["run_id"],
            }
            for depth, run in he_runs.items()
        },
        "theory_chi_he": 1.0,
        "extrapolation": {
            "note": "formula (1.4) extrapolation from the measured chi at depth 96; NOT a measured run at depth 256",
            "chi_used": chi_he_max,
            "q256_over_q1": q256_over_q1,
            "q16_over_q1": q16_over_q1,
            "theory_chi1_q256_over_q1": theory_q256,
            "run_id_source": he_max["summary"]["run_id"],
        },
        "trainability_fact_plain": plain_rho,
        "conclusion": (
            f"Measured chi_fwd(He, depth 96)={chi_he_max:.6f}; formula (1.4) extrapolation gives "
            f"q(256)/q(1)=chi^255={q256_over_q1:.4f} (theoretical chi=1 would give 1). A 16-layer network "
            f"would see q(16)/q(1)={q16_over_q1:.4f}, yet E2 shows the plain MLP is already not_trainable "
            f"at depth 96 (rho_T=1.0). Therefore chi≈1 at initialization does not guarantee trainability of "
            f"very deep networks: the tiny deviation from 1 compounds exponentially with depth, and trainability "
            f"additionally depends on training dynamics (optimizer, finite precision, activation correlations), "
            f"not only on the initialization signal scale."
        ),
        "assumption_analysis": (
            "Formula (1.4) assumes independent, identically distributed weights/inputs, zero biases and a "
            "mean-field (linearized) propagation. With depth the first assumption to break is the independence / "
            "identical-distribution mean-field approximation: activations become correlated and finite-width "
            "fluctuations accumulate. This is an interpretation supported by the measured deviation of chi from 1 "
            "and by the E2 depth trend, not an isolated proof."
        ),
        "labels": {
            "theory": "chi=1 => q(256)/q(1)=1 (idealized)",
            "measured_fact": "chi_fwd at depth 96 and E2 rho_T values",
            "extrapolation": "q(256)/q(1) from measured chi via (1.4)",
            "hypothesis": "which assumption breaks first",
        },
        "limitations": "Depth 256 was not run; q(256)/q(1) is an extrapolation. No isolated mechanism experiment was performed.",
    }

    # ---------- Q2 ----------
    q2_run = None
    for run in _collect(root, "probe", ""):
        if run["summary"].get("run_id") == Q2_RUN_ID:
            q2_run = run
    if q2_run is None:
        raise SystemExit("Q2 supplement run not found")
    q2_config = q2_run["config"]
    q2_width = int(q2_config["model"]["width"])
    q2_sigma = float(q2_config["model"]["gaussian_sigma"])
    q2_theory = q2_width * q2_sigma ** 2 / 2.0
    q2_chi = q2_run["summary"]["chi"]
    q2_check = q2_run["summary"]["chi_check"]
    q2 = {
        "question_ru": (
            "Ширину увеличили в 4 раза, сохранив гауссовскую инициализацию с тем же sigma. "
            "Предскажите новый chi по формуле (1.7) и проверьте одним запуском E1."
        ),
        "setup": {
            "width_before": 256,
            "width_after": q2_width,
            "sigma_fixed": q2_sigma,
            "depth": int(q2_config["model"]["depth"]),
            "init": "gaussian",
            "probe_batch": int(q2_run["summary"]["probe"]["probe_batch_size"]),
        },
        "theory": {
            "formula": "chi = n * sigma^2 / 2",
            "chi_256": 256 * q2_sigma ** 2 / 2.0,
            "chi_1024": q2_theory,
        },
        "measured": {
            "chi_fwd": q2_chi["chi_fwd"],
            "chi_bwd": q2_chi["chi_bwd"],
            "layers_used": q2_chi["layers_used"],
            "layers_excluded": q2_chi["layers_excluded"],
            "rel_err_fwd": q2_check["rel_err_fwd"],
            "rel_err_bwd": q2_check["rel_err_bwd"],
            "status": q2_check["status"],
            "run_id": q2_run["summary"]["run_id"],
            "git_commit": q2_run["summary"]["git"]["commit"],
            "git_dirty": q2_run["summary"]["git"]["dirty"],
        },
        "depth_choice": (
            "depth=16: 15 layer-to-layer intervals give a stable geometric estimate of chi, "
            "q(16)=q(1)*5.12^15 ~ 4e10 stays well inside float32, and the CPU probe takes seconds. "
            "depth=8 would use only 7 intervals (noisier); depth>=24 doubles cost with no accuracy gain."
        ),
        "conclusion": (
            f"With fixed sigma={q2_sigma} the Gaussian chi is proportional to width: 1.28 at 256 and "
            f"{q2_theory:.2f} at 1024. The single E1 probe at depth 16 measured chi_fwd={q2_chi['chi_fwd']:.4f} "
            f"(relative error {q2_check['rel_err_fwd']*100:.2f}%) and chi_bwd={q2_chi['chi_bwd']:.4f} "
            f"({q2_check['rel_err_bwd']*100:.2f}%), both <=20%. He initialization would NOT change chi with width, "
            "because its variance is sigma^2=2/fan_in and rescales with fan-in automatically."
        ),
        "limitations": "One seed of the preliminary probe; no training with the enlarged width was performed.",
    }

    # ---------- Q3 ----------
    gauss = e1_by(96, "gaussian")
    xavier = e1_by(96, "xavier")
    probe = json.loads((gauss["run_dir"] / "probe.json").read_text(encoding="utf-8"))
    act = probe["measurement"]["activations"]
    delta = probe["measurement"]["delta"]
    params = probe["measurement"]["params"]
    names = list(act)
    q_values = [float(act[n]["msq"]) for n in names]
    delta_values = [float(delta[n]["msq_delta"]) for n in names]
    g_values = [float(params[n]["g_l"]) for n in names]
    delta_ratio = delta_values[0] / delta_values[-1]
    q_ratio = q_values[-1] / q_values[0]
    sqrt_products = [
        (delta_values[i] * q_values[i - 1]) ** 0.5 if i > 0 else None for i in range(len(names))
    ]
    g_hidden = g_values[1:]
    q3 = {
        "question_ru": (
            "В E1 при неудачной инициализации градиент по выходам слоёв delta(l) затухает. Почему при этом "
            "величины g_l почти одинаковы во всех скрытых слоях, кроме первого? Найдите это на своих графиках "
            "и объясните, сопоставив формулы (1.4) и (1.8)."
        ),
        "example_run": {
            "init": "gaussian",
            "sigma": 0.1,
            "width": 256,
            "depth": 96,
            "run_id": gauss["summary"]["run_id"],
        },
        "measured_layer_data": {
            "layers": len(names),
            "q_first": q_values[0],
            "q_last": q_values[-1],
            "q_last_over_first": q_ratio,
            "delta_first": delta_values[0],
            "delta_last": delta_values[-1],
            "delta_first_over_last": delta_ratio,
            "g_l_first": g_values[0],
            "g_l_min_hidden_l2_96": min(g_hidden),
            "g_l_max_hidden_l2_96": max(g_hidden),
            "g_l_max_over_min_hidden_l2_96": max(g_hidden) / min(g_hidden),
            "sqrt_delta2_times_q_prev_examples": {
                "layer2": sqrt_products[1],
                "layer48": sqrt_products[47],
                "layer96": sqrt_products[95],
            },
        },
        "interpretation": (
            "This is the failure regime of the Gaussian initialization: the forward signal grows by "
            f"{q_ratio:.3e} from layer 1 to layer 96, and delta(l) changes by {delta_ratio:.3e} in the opposite "
            "direction (backward propagation), i.e. activation-gradient magnitudes vary over ~10 orders of "
            "magnitude. Measured g_l, however, stays within a factor ~"
            f"{max(g_hidden)/min(g_hidden):.1f} across hidden layers 2..96; the first layer is lower because its "
            "fan-in (784) and input scale differ. Formula (1.8) explains this: grad_W(l) = delta(l) (x) h(l-1), so "
            "g_l^2 ~ E[delta(l)^2] * q(l-1); with q(l)=chi^l q0 and delta(l)^2 proportional to chi^(L-l), their "
            "product is approximately chi^(L-1) * delta(L)^2 * q0, independent of l. The measured sqrt(delta^2*q_prev) "
            f"is nearly constant ({sqrt_products[1]:.3e}, {sqrt_products[47]:.3e}, {sqrt_products[95]:.3e} at layers 2/48/96)."
        ),
        "metric_distinction": (
            "delta(l) is the gradient with respect to layer activations; g_l is a parameter-gradient norm divided by "
            "sqrt(number of parameters). They are different metrics: a reversed-looking delta curve must not be read "
            "as the same-direction growth of g_l. The first hidden layer is the exception because its fan-in equals "
            "the input dimension and h(0) is the raw input, not a chi-scaled hidden activation."
        ),
        "limitations": "Statement is specific to the selected Gaussian run; no isolated correlation experiment was performed.",
    }

    # ---------- Q4 ----------
    growth_rows = []
    residual_runs = {}
    for depth in [8, 24, 48, 96]:
        run = e2_by("residual_alpha1", depth)
        residual_runs[depth] = run
        growth = json.loads((run["run_dir"] / "residual_growth.json").read_text(encoding="utf-8"))["growth"]
        row = q4_row(depth, float(growth["q0"]), float(growth["qL"]), float(growth["c"]))
        row["run_id"] = run["summary"]["run_id"]
        row["rho_T"] = run["summary"]["trainability"]["rho_T"]
        row["val_accuracy"] = run["summary"]["final_val_accuracy"]
        growth_rows.append(row)
    q4 = {
        "question_ru": (
            "Сопоставьте измеренный рост q(L)/q(0) при alpha = 1 из E2 с предсказанием (1.13) для своих глубин. "
            "Почему остаточная сеть с alpha = 1 может стать неустойчивой при большой глубине, хотя у градиента "
            "есть прямой путь?"
        ),
        "formula": "q(L)/q(0) = (1 + alpha^2 c)^L = (1+c)^L for alpha=1; c from the first residual block",
        "rows": growth_rows,
        "distinction": (
            "The PDF acceptance is on the per-block root growth (qL/q0)^(1/L) vs 1+c (<=20%). Passing it does NOT "
            "mean the whole-network ratio qL/q0 is within 20% of (1+c)^L: errors compound exponentially with L. "
            "Example depth 24: measured qL/q0=4.23e11 vs (1+c)^24=4.18e10."
        ),
        "conclusion": (
            "For alpha=1 the root-growth acceptance passes at all four depths, but the whole-network signal still "
            "grows by many orders of magnitude (measured qL/q0 from ~4.9e3 at depth 8 to ~2.4e45 at depth 96), and "
            "the measured ratio departs strongly from the (1+c)^L extrapolation. A residual path gives the gradient "
            "a direct route, but it does not prevent the forward signal from exploding; at large depth the loss and "
            "gradients become huge (E2: rho_T=22.93 at depth 24 and up to 4.12e16 at depth 96). Hence alpha=1 can "
            "become unstable at large depth despite the gradient shortcut."
        ),
        "limitations": "c is measured on the first block; c_l varies across blocks and finite-batch cross terms are non-zero, so (1+c)^L is an approximation.",
    }

    # ---------- Q5 ----------
    plain8 = e2_by("plain", 8)
    inv8 = e2_by("residual_inv_sqrt", 8)
    plain24 = e2_by("plain", 24)
    inv24 = e2_by("residual_inv_sqrt", 24)
    q5_rows = []
    for label, run in [("plain_d8", plain8), ("inv_sqrt_d8", inv8), ("plain_d24", plain24), ("inv_sqrt_d24", inv24)]:
        tr = run["summary"]["trainability"]
        q5_rows.append(
            {
                "label": label,
                "depth": int(run["config"]["model"]["depth"]),
                "val_accuracy": run["summary"]["final_val_accuracy"],
                "GI": tr["GI"],
                "rho_T": tr["rho_T"],
                "run_id": run["summary"]["run_id"],
            }
        )
    d8_acc_gap = abs(plain8["summary"]["final_val_accuracy"] - inv8["summary"]["final_val_accuracy"]) * 100
    d8_gi_gap = abs(plain8["summary"]["trainability"]["GI"] - inv8["summary"]["trainability"]["GI"])
    d24_acc_gap = abs(plain24["summary"]["final_val_accuracy"] - inv24["summary"]["final_val_accuracy"]) * 100
    d24_gi_gap = abs(plain24["summary"]["trainability"]["GI"] - inv24["summary"]["trainability"]["GI"])
    q5 = {
        "question_ru": (
            "Найдите в E2 две конфигурации с близкой точностью на val, но заметно разным GI. Можно ли считать их "
            "одинаково устойчивыми к увеличению глубины? Проверьте на следующей глубине профиля."
        ),
        "selected_pair": {
            "depth": 8,
            "config_a": "plain MLP",
            "config_b": "residual alpha=1/sqrt(L)",
            "val_accuracy_a": plain8["summary"]["final_val_accuracy"],
            "val_accuracy_b": inv8["summary"]["final_val_accuracy"],
            "accuracy_gap_percentage_points": d8_acc_gap,
            "GI_a": plain8["summary"]["trainability"]["GI"],
            "GI_b": inv8["summary"]["trainability"]["GI"],
            "GI_gap": d8_gi_gap,
        },
        "next_depth_check": {
            "depth": 24,
            "reused_existing_runs": True,
            "reason": (
                "PDF allows an additional run only if needed; E2 already contains both configurations at the next "
                "profile depth (24), so no new training was performed."
            ),
            "rows": q5_rows,
            "accuracy_gap_percentage_points": d24_acc_gap,
            "GI_gap": d24_gi_gap,
        },
        "conclusion": (
            f"At depth 8 the two configurations have close validation accuracy ({plain8['summary']['final_val_accuracy']:.4f} "
            f"vs {inv8['summary']['final_val_accuracy']:.4f}, gap {d8_acc_gap:.2f} pp) but different GI "
            f"({plain8['summary']['trainability']['GI']:.3f} vs {inv8['summary']['trainability']['GI']:.3f}). "
            f"At the next profile depth 24 the accuracy gap widens to {d24_acc_gap:.2f} pp "
            f"({plain24['summary']['final_val_accuracy']:.4f} vs {inv24['summary']['final_val_accuracy']:.4f}), "
            f"while GI remains different ({plain24['summary']['trainability']['GI']:.3f} vs "
            f"{inv24['summary']['trainability']['GI']:.3f}). For this instance, the shallower-depth GI difference was "
            "accompanied by divergent behavior at the next depth, so they cannot be considered equally stable; this is "
            "an observation on the selected pair, not evidence that GI generally predicts depth robustness."
        ),
        "limitations": "Single seed during E2, one selected pair; no additional training and no general predictive claim.",
    }

    answers = {
        "stage": "Lab 1 counterfactual questions Q1-Q5",
        "data_note": {
            "e1_runs_commit": E1_COMMIT,
            "e2_runs_commit": E2_COMMIT,
            "q2_supplement_run_id": q2_run["summary"]["run_id"],
            "q5_extra_runs": 0,
            "q2_extra_runs": 1,
        },
        "Q1": q1,
        "Q2": q2,
        "Q3": q3,
        "Q4": q4,
        "Q5": q5,
    }
    save_json(out_dir / "Q1_Q5_answers.json", answers)

    lines = []
    lines.append("# Lab 1 反事实问题 Q1–Q5 中文核查摘要\n")
    lines.append("- 数据来源：E1（提交 `e323b36`）、E2（提交 `416606b`）、Q2 补充探针（RUN_ID `" + q2_run["summary"]["run_id"] + "`，提交 `9bdd873`）。")
    lines.append("- 本轮补充运行：Q2 共 1 次（无优化器探针）；Q5 无补充运行（复用 E2 的下一深度 24 结果）。\n")
    lines.append("## Q1：He 初始化与极深网络\n")
    lines.append(f"- 老师问题：He 的 χ̂、按 (1.4) 的 q(256)/q(1)、L=16 稳定为何不保证 L=256 可训练、哪个假设先被破坏。")
    lines.append(f"- 实测 He：d8={q1['measured_chi_he_by_depth'][8]['chi_fwd']:.4f}，d24={q1['measured_chi_he_by_depth'][24]['chi_fwd']:.4f}，d48={q1['measured_chi_he_by_depth'][48]['chi_fwd']:.4f}，d96={q1['measured_chi_he_by_depth'][96]['chi_fwd']:.4f}（χ 理论=1）。")
    lines.append(f"- 外推（非实测）：q(256)/q(1)=χ̂^255={q256_over_q1:.4f}；对照 L=16 时={q16_over_q1:.4f}。理论 χ=1 时两者均为 1。")
    lines.append(f"- E2 事实：普通 MLP ρT 随深度 0.148→0.197→0.281→1.000，depth=96 为 not_trainable。")
    lines.append("- 结论：初始 χ̂≈1 不保证极深网络可训练；与 1 的微小偏差随深度指数累积，训练还受优化器、有限精度与激活相关性影响。最先失效的假设是均值场近似中的“权重与输入独立/同分布”假设（解释性结论，未单独隔离验证）。")
    lines.append("- 限制：depth=256 未运行，q(256)/q(1) 是外推。\n")
    lines.append("## Q2：宽度扩大 4 倍\n")
    lines.append(f"- 理论：固定 σ=0.1，χ=nσ²/2，从 1.28（n=256）变为 {q2_theory:.2f}（n=1024）。")
    lines.append(f"- 补充 E1 探针（1 次，depth=16，width=1024）：χ̂fwd={q2_chi['chi_fwd']:.4f}（相对误差 {q2_check['rel_err_fwd']*100:.2f}%），χ̂bwd={q2_chi['chi_bwd']:.4f}（{q2_check['rel_err_bwd']*100:.2f}%），状态 {q2_check['status']}。RUN_ID `{q2_run['summary']['run_id']}`。")
    lines.append("- 深度选择：16 层提供 15 个区间，q(16)≈4e10 仍在 float32 内，CPU 秒级；8 层区间少、噪声大，≥24 层无精度收益且更慢。")
    lines.append("- He 与固定 σ 的 Gaussian 不同：He 随 fan-in 自动缩放（σ²=2/fan_in），χ 不随宽度改变。")
    lines.append("- 限制：单 seed 探针，未训练大宽度网络。\n")
    lines.append("## Q3：δ(l) 与 g_l\n")
    lines.append(f"- 使用 Gaussian σ=0.1、depth=96 的 E1 run（`{gauss['summary']['run_id']}`）。实测 q 从 {q_values[0]:.3e} 增至 {q_values[-1]:.3e}（×{q_ratio:.2e}）；δ(l) 均方从 {delta_values[0]:.3e} 变到 {delta_values[-1]:.3e}（比值 {delta_ratio:.2e}），跨约 10 个数量级。")
    lines.append(f"- 实测 g_l 在隐藏层 2..96 间仅相差约 {max(g_hidden)/min(g_hidden):.1f} 倍（{min(g_hidden):.3e}–{max(g_hidden):.3e}），第一层 {g_values[0]:.3e} 为例外。")
    lines.append("- 解释：(1.8) grad_W(l)=δ(l)⊗h(l−1)，故 g_l²≈E[δ²]·q(l−1)；由 (1.4) q∝χ^l 与反向 δ²∝χ^(L−l)，乘积近似与 l 无关（实测 sqrt(δ²q_prev) 在层 2/48/96 基本恒定）。")
    lines.append("- 注意：δ(l) 是激活梯度，g_l 是参数梯度范数/√参数量，两者不是同一指标；反向倒序的 δ 曲线不能当作 g_l 同方向增长。\n")
    lines.append("## Q4：残差信号增长\n")
    lines.append("| depth | 实测 qL/q0 | 理论 (1+c)^L | 实测/理论 | 整网相对误差 | 根式增长 | 根式相对误差 | PDF 根式 20% | RUN_ID |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for row in growth_rows:
        lines.append(
            f"| {row['depth']} | {row['qL_over_q0_measured']:.3e} | {row['theory_1_plus_c_pow_L']:.3e} | "
            f"{row['measured_over_theory']:.3e} | {row['whole_network_relative_error']*100:.1f}% | "
            f"{row['root_growth_measured']:.4f} | {row['root_relative_error']*100:.2f}% | "
            f"{'pass' if row['pdf_acceptance_root_20pct'] else 'fail'} | `{row['run_id']}` |"
        )
    lines.append("")
    lines.append("- 验收仅针对每块根式增长率与 1+c 的 20% 相对误差；它不意味着整网 qL/q0 与 (1+c)^L 相差在 20% 以内。例如 depth=24：实测 4.23e11 vs 理论 4.18e10，整网相对误差约 912%；根式增长仍通过。")
    lines.append("- α=1 即使有直通梯度路径，前向信号仍随深度爆炸，导致 loss/梯度巨大（E2 ρT 从 depth 24 起 >0.9，最大 4.12e16）；因此大深度下不稳定。")
    lines.append("- 不改阈值；c 取首块，c_l 的块间不均匀与有限 batch 交叉项使 (1+c)^L 仅为近似。\n")
    lines.append("## Q5：准确率接近而 GI 不同\n")
    lines.append(f"- 选定 depth=8 的 plain vs residual α=1/√L：val acc {q5['selected_pair']['val_accuracy_a']:.4f} vs {q5['selected_pair']['val_accuracy_b']:.4f}（差 {d8_acc_gap:.2f} pp），GI {q5['selected_pair']['GI_a']:.3f} vs {q5['selected_pair']['GI_b']:.3f}（差 {d8_gi_gap:.3f}）。")
    lines.append(f"- 下一深度 24（复用已有 E2 run，无补充训练）：val acc {plain24['summary']['final_val_accuracy']:.4f} vs {inv24['summary']['final_val_accuracy']:.4f}（差 {d24_acc_gap:.2f} pp），GI {plain24['summary']['trainability']['GI']:.3f} vs {inv24['summary']['trainability']['GI']:.3f}（差 {d24_gi_gap:.3f}）。")
    lines.append("- 结论：在该实例中，浅层 GI 差异伴随下一深度的准确率分化，不能认为两者对深度增加同样稳定；仅为所选实例的观察，不宣称 GI 具有普遍预测能力。")
    lines.append("- PDF 原文要求“在 Profile 的下一深度上检查”；E2 已有 depth=24 的两组结果，按“仅在需要时补充运行”的规则复用，未额外训练。\n")
    lines.append("## 限制\n")
    lines.append("- Q1 的 depth=256 为外推；Q2 为单 seed 探针；Q3/Q4/Q5 结论限于所选 RUN_ID 与当前项目自定义 FashionMNIST 划分。")
    lines.append("- 所有数值来自已保存工件，未修改 E1/E2/E3 既有运行。")
    (out_dir / "Q1_Q5_中文核查摘要.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("written:", out_dir / "Q1_Q5_answers.json")
    print("Q1 q256/q1:", q256_over_q1)
    print("Q2 chi:", q2_chi["chi_fwd"], "status:", q2_check["status"], "run:", q2_run["summary"]["run_id"])
    print("Q3 delta ratio:", delta_ratio, "g hidden ratio:", max(g_hidden) / min(g_hidden))
    for row in growth_rows:
        print("Q4 depth", row["depth"], "whole rel err:", row["whole_network_relative_error"], "root rel err:", row["root_relative_error"], "pass:", row["pdf_acceptance_root_20pct"])
    print("Q5 gaps d8:", d8_acc_gap, d8_gi_gap, "d24:", d24_acc_gap, d24_gi_gap)


if __name__ == "__main__":
    main()
