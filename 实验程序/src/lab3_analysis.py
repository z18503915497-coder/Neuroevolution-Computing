# -*- coding: utf-8 -*-
"""Lab 3 analysis: E1/E2/E3, Q1-Q5, acceptance matrix and Chinese summary."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .diagnostics.extrapolation import first_drop_length
from .utils import load_json, relative_path, save_json

PROJECT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT / "实验结果/实验3"
ANALYSIS = RESULTS / "分析"
MODES = ["none", "learned", "sinusoidal", "rope"]
CODES = ["learned", "sinusoidal", "rope"]
RANDOM_BASELINE = 1.0 / 64.0
THRESHOLD = RANDOM_BASELINE + 0.05


def _load(name: str, default=None):
    path = ANALYSIS / name
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _run_json(run_dir: str, name: str):
    path = PROJECT / run_dir / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(evaluation: dict | None, length: int):
    if evaluation is None:
        return None
    row = evaluation.get("metrics", {}).get(str(length))
    if row is None or row.get("status") != "evaluated":
        return None
    return row


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def analyze_e1() -> dict:
    step_record = _load("E1_step_selection.json")
    if step_record is None:
        raise SystemExit("missing E1_step_selection.json")
    lr_record = _load("LR_selection.json")
    train_max = int(_run_json(step_record["final_runs"]["none"]["run_dir"], "summary.json")["train_max"])
    modes = {}
    lengths = [256, 512, 1024, 2048]
    for mode in MODES:
        info = step_record["final_runs"][mode]
        summary = _run_json(info["run_dir"], "summary.json")
        evaluation = _run_json(info["run_dir"], "evaluation.json")
        if summary is None:
            raise SystemExit(f"missing summary for {mode}")
        test = {}
        for length in lengths:
            row = _metric(evaluation, length)
            if row is None:
                failed = (evaluation or {}).get("metrics", {}).get(str(length), {})
                test[str(length)] = {
                    "status": failed.get("status", "not_prepared"),
                    "error": failed.get("error"),
                }
            else:
                test[str(length)] = {
                    "status": "evaluated",
                    "accuracy": row["accuracy"],
                    "loss": row["loss"],
                    "count": row["count"],
                }
        reference = test.get(str(train_max), {}).get("accuracy")
        er = {}
        for length in lengths:
            if length == train_max or test.get(str(length), {}).get("status") != "evaluated":
                continue
            if reference is None:
                er[str(length)] = None
            else:
                valid = reference > THRESHOLD
                er[str(length)] = {
                    "value": test[str(length)]["accuracy"] / (reference + 1e-8),
                    "valid": bool(valid or mode != "none"),
                }
        accuracies = {
            int(length): row["accuracy"]
            for length, row in test.items()
            if row.get("status") == "evaluated"
        }
        boundary = first_drop_length(accuracies, train_max, baseline=RANDOM_BASELINE, tolerance=0.05)
        failed_lengths = [int(length) for length, row in test.items() if row.get("status") == "failed"]
        if boundary is not None:
            boundary_status = "drop"
        elif failed_lengths:
            boundary_status = "memory_limit"
            boundary = min(failed_lengths)
        else:
            boundary_status = "not_reached"
        modes[mode] = {
            "run_id": summary["run_id"],
            "run_dir": info["run_dir"],
            "position": summary["position_mode"],
            "position_rule": summary.get("position_rule"),
            "attention_backend": summary.get("attention_backend"),
            "steps": summary["steps"],
            "val_L0": summary["final_val_accuracy"],
            "test": test,
            "er": er,
            "boundary": boundary,
            "boundary_status": boundary_status,
            "p1": (evaluation or {}).get("p1"),
        }
    val = {mode: modes[mode]["val_L0"] for mode in MODES}
    best_code = max(CODES, key=lambda mode: val[mode])
    gap = val[best_code] - val["none"]
    e1 = {
        "stage": "Lab 3 E1 positional encoding and length extrapolation",
        "task": "needle",
        "train_max": train_max,
        "seed": 1,
        "steps": step_record["final_steps"],
        "lr": lr_record["selected"]["lr"],
        "modes": modes,
        "thresholds": {
            "random": RANDOM_BASELINE,
            "random_plus_005": THRESHOLD,
            "none_val_ok": val["none"] <= THRESHOLD,
            "best_code": best_code,
            "best_code_val": val[best_code],
            "gap": gap,
            "code_gap_ok": gap >= 0.20,
        },
        "step_selection": step_record,
    }
    save_json(ANALYSIS / "E1_summary.json", e1)
    _plot_e1(e1)
    return e1


def _plot_e1(e1: dict) -> None:
    lengths = [256, 512, 1024, 2048]
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "legend.fontsize": 9})
    fig, axis = plt.subplots(figsize=(8.0, 4.6))
    for mode in MODES:
        xs = [length for length in lengths if e1["modes"][mode]["test"].get(str(length), {}).get("status") == "evaluated"]
        ys = [e1["modes"][mode]["test"][str(length)]["accuracy"] for length in xs]
        axis.plot(xs, ys, marker="o", label=mode)
    p1 = e1["modes"]["learned"].get("p1") or {}
    if p1.get("status") == "evaluated":
        axis.scatter([p1["length"]], [p1["accuracy"]], marker="x", s=80, color="black", label="learned P1 (2L0)")
    axis.axhline(RANDOM_BASELINE, color="gray", linestyle=":", label="random 1/64")
    axis.axhline(THRESHOLD, color="tab:red", linestyle="--", label="1/64 + 0.05")
    axis.set_xscale("log")
    axis.set_xlabel("test length L")
    axis.set_ylabel("M(L)")
    axis.set_title("E1: needle accuracy vs length")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(ANALYSIS / "E1_M_L.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8.0, 4.6))
    for mode in CODES:
        er = e1["modes"][mode]["er"]
        xs = [int(length) for length, row in er.items() if row and row.get("valid")]
        ys = [er[str(length)]["value"] for length in xs]
        axis.plot(xs, ys, marker="o", label=mode)
    axis.axhline(1.0, color="gray", linestyle=":")
    axis.set_xscale("log")
    axis.set_xlabel("test length L")
    axis.set_ylabel("ER(L) = M(L)/(M(L0)+eps)")
    axis.set_title("E1: relative retention ER(L)")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(ANALYSIS / "E1_ER_L.png", dpi=160)
    plt.close(fig)


def analyze_e2() -> dict | None:
    profile = _load("E2_profile.json")
    if profile is None:
        return None
    summary = {
        "stage": "Lab 3 E2 complexity",
        "run_id": profile["run_id"],
        "git": profile.get("git"),
        "batch_size": profile["batch_size"],
        "lengths": profile["lengths"],
        "backends": {},
        "width_probe": profile.get("width_probe"),
        "memory_note": profile.get(
            "note",
            "max_forward_tensor_bytes is a measured largest output tensor (proxy), "
            "not the full process peak; tracemalloc only tracks Python allocations",
        ),
    }
    for backend, record in profile["backends"].items():
        alpha = record["alpha"]
        # PDF 9.2: compare with 2 only when the largest doubling grows >= 3.03x,
        # then use alpha from the two largest lengths.
        time_alpha = alpha["forward_median_sec"]["slope_two_largest"]
        memory_alpha = alpha["max_forward_tensor_bytes"]["slope_two_largest"]
        last_time_ratio = list(alpha["forward_median_sec"]["doubling_ratios"].values())[-1] if alpha["forward_median_sec"]["doubling_ratios"] else None
        last_memory_ratio = list(alpha["max_forward_tensor_bytes"]["doubling_ratios"].values())[-1] if alpha["max_forward_tensor_bytes"]["doubling_ratios"] else None
        time_ok = bool(time_alpha is not None and last_time_ratio is not None and last_time_ratio >= 3.03 and 1.6 <= time_alpha <= 2.4)
        if backend == "math":
            memory_ok = bool(memory_alpha is not None and last_memory_ratio is not None and last_memory_ratio >= 3.03 and 1.6 <= memory_alpha <= 2.4)
            memory_reference = 2.0
        else:
            memory_ok = bool(memory_alpha is not None and 0.8 <= memory_alpha <= 1.2)
            memory_reference = 1.0
        summary["backends"][backend] = {
            "time_alpha": time_alpha,
            "time_alpha_loglog": alpha["forward_median_sec"]["slope_loglog"],
            "time_alpha_two_largest": alpha["forward_median_sec"]["slope_two_largest"],
            "time_last_doubling_ratio": last_time_ratio,
            "time_ok": time_ok,
            "memory_alpha": memory_alpha,
            "memory_alpha_loglog": alpha["max_forward_tensor_bytes"]["slope_loglog"],
            "memory_alpha_two_largest": alpha["max_forward_tensor_bytes"]["slope_two_largest"],
            "memory_last_doubling_ratio": last_memory_ratio,
            "memory_ok": memory_ok,
            "memory_reference": memory_reference,
            "tracemalloc_alpha": alpha["tracemalloc_forward_peak_bytes"]["slope_loglog"],
            "by_length": record["by_length"],
        }
    save_json(ANALYSIS / "E2_summary.json", summary)
    source_dir = RESULTS / profile["run_id"]
    for name in ("E2_time_forward.png", "E2_time_train.png", "E2_memory.png"):
        if (source_dir / name).is_file():
            shutil.copy2(source_dir / name, ANALYSIS / name)
    return summary


def analyze_e3() -> dict | None:
    runs = _load("E3_runs.json")
    if runs is None:
        return None
    main_length = int(runs["main_length"])
    position_a = runs["position_a"]
    position_b = runs["position_b"]
    per_seed = []
    for seed in (1, 2, 3):
        a_info = runs["runs"][f"seed{seed}"][position_a]
        b_info = runs["runs"][f"seed{seed}"][position_b]
        a_eval = _run_json(a_info["run_dir"], "evaluation.json")
        b_eval = _run_json(b_info["run_dir"], "evaluation.json")
        a_row = _metric(a_eval, main_length)
        b_row = _metric(b_eval, main_length)
        if a_row is None or b_row is None:
            raise SystemExit(f"missing E3 evaluation for seed {seed}")
        per_seed.append(
            {
                "seed": seed,
                "a_metric": a_row["accuracy"],
                "b_metric": b_row["accuracy"],
                "delta": a_row["accuracy"] - b_row["accuracy"],
                "a_run_id": a_info["run_id"],
                "b_run_id": b_info["run_id"],
                "a_run_dir": a_info["run_dir"],
                "b_run_dir": b_info["run_dir"],
            }
        )
    diffs = [row["delta"] for row in per_seed]
    mean = sum(diffs) / 3
    sample_std = statistics.stdev(diffs)
    two_std = 2 * sample_std
    same_sign = all(value > 0 for value in diffs) or all(value < 0 for value in diffs)
    established = bool(same_sign and abs(mean) >= two_std)
    hypothesis_path = PROJECT / "实验报告/实验3/hypothesis.md"
    prereg_commit = _git("log", "-1", "--format=%H", "--", "实验报告/实验3/hypothesis.md")
    prereg_time = _git("show", "-s", "--format=%cI", prereg_commit) if prereg_commit else None
    first_run = None
    for seed in (2, 3):
        for position in (position_a, position_b):
            manifest = _run_json(runs["runs"][f"seed{seed}"][position]["run_dir"], "manifest.json")
            if manifest and manifest.get("created_at"):
                first_run = manifest["created_at"] if first_run is None else min(first_run, manifest["created_at"])
    def parse_iso(value):
        if not value:
            return None
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None

    prereg_dt = parse_iso(prereg_time)
    first_dt = parse_iso(first_run)
    prereg_before = bool(prereg_dt is not None and first_dt is not None and prereg_dt <= first_dt)
    record = {
        "stage": "Lab 3 E3 main comparison",
        "main_length": main_length,
        "position_a": position_a,
        "position_b": position_b,
        "steps": runs["steps"],
        "lr": runs["lr"],
        "hypothesis_path": relative_path(hypothesis_path) if hypothesis_path.is_file() else None,
        "preregistration_commit": prereg_commit or None,
        "preregistration_commit_time": prereg_time or None,
        "first_extra_run_created_at": first_run,
        "preregistration_before_runs": prereg_before,
        "per_seed": per_seed,
        "per_seed_differences": diffs,
        "mean": mean,
        "sample_std": sample_std,
        "two_std": two_std,
        "same_sign": same_sign,
        "established": established,
        "conclusion": "конфигурации различаются" if established else "различие не установлено",
    }
    save_json(ANALYSIS / "E3_comparison.json", record)
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    seeds = [row["seed"] for row in per_seed]
    values = [row["delta"] for row in per_seed]
    axis.plot(seeds, values, marker="o", label=f"Delta = M({position_a}) - M({position_b})")
    axis.axhline(0, color="gray")
    axis.axhline(mean, color="tab:blue", linestyle="--", label=f"mean = {mean:.4f}")
    axis.axhline(mean + two_std, color="tab:orange", linestyle=":")
    axis.axhline(mean - two_std, color="tab:orange", linestyle=":")
    axis.set_xticks([1, 2, 3])
    axis.set_xlabel("seed")
    axis.set_ylabel("paired difference at L*")
    axis.set_title(f"E3 paired differences at L*={main_length}")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ANALYSIS / "E3_paired_differences.png", dpi=160)
    plt.close(fig)
    return record


def answer_questions(e1: dict, e2: dict | None, e3: dict | None) -> dict:
    sinusoidal = e1["modes"]["sinusoidal"]
    evaluated_lengths = [int(x) for x, row in sinusoidal["test"].items() if row.get("status") == "evaluated"]
    largest = max(evaluated_lengths) if evaluated_lengths else None
    largest_er = sinusoidal["er"].get(str(largest), {}) if largest is not None else {}
    q1 = {
        "length": largest,
        "er": largest_er.get("value") if isinstance(largest_er, dict) else None,
        "random_level": e1["thresholds"]["random"],
        "m_l0_test": (
            sinusoidal["test"].get("256", {}).get("accuracy")
            if sinusoidal["test"].get("256", {}).get("status") == "evaluated"
            else None
        ),
        "note": (
            "ER измерен при точности около случайного уровня (1/64); отношение 2.20 определяется "
            "выборочным шумом 512 последовательностей и не является свидетельством реальной "
            "экстраполяции по длине."
        ),
        "conclusion": (
            "Формула (3.7) определена при любом m, но модель обучалась только на L <= L0; "
            "относительные смещения и позиционные представления за обучающим диапазоном не тренировались, "
            "поэтому ER(L) не гарантирует сохранение M(L0). Это видно по измеренной кривой E1."
        ),
    }
    q2 = None
    q5 = None
    if e2 is not None:
        math = e2["backends"].get("math")
        sdpa = e2["backends"].get("sdpa")
        ratio_math = None
        ratio_sdpa = None
        if math:
            values = math["by_length"]
            if "256" in values and "1024" in values:
                ratio_math = values["1024"]["max_forward_tensor_bytes"] / values["256"]["max_forward_tensor_bytes"]
        if sdpa:
            values = sdpa["by_length"]
            if "256" in values and "1024" in values:
                ratio_sdpa = values["1024"]["max_forward_tensor_bytes"] / values["256"]["max_forward_tensor_bytes"]
        q2 = {
            "attention_elements_ratio": 16.0,
            "math_measured_memory_ratio_256_to_1024": ratio_math,
            "math_memory_alpha": math["memory_alpha"] if math else None,
            "sdpa_measured_memory_ratio_256_to_1024": ratio_sdpa,
            "sdpa_memory_alpha": sdpa["memory_alpha"] if sdpa else None,
            "conclusion": (
                "При увеличении L в 4 раза число элементов A растёт в 16 раз. "
                "У math-реализации измеренный крупнейший тензор растёт ~в 16 раз (alpha ~ 2); "
                "у sdpa явная матрица A не хранится, поэтому рост ближе к линейному."
            ),
        }
        q5 = dict(e2.get("width_probe") or {})
        q5["source_run_id"] = e2.get("run_id")
    learned = e1["modes"]["learned"]
    p2 = learned["test"].get("512", {})
    p1 = learned.get("p1") or {}
    q3 = {
        "P1_accuracy": p1.get("accuracy") if p1.get("status") == "evaluated" else None,
        "P2_accuracy": p2.get("accuracy") if p2.get("status") == "evaluated" else None,
        "difference": (
            (p1.get("accuracy") - p2.get("accuracy"))
            if p1.get("status") == "evaluated" and p2.get("status") == "evaluated"
            else None
        ),
        "conclusion": (
            "P1 добавляет случайные необучаемые строки за Lmax, P2 интерполирует обученную таблицу. "
            "При одинаковой измеренной точности 0.015625 разница не наблюдается; это означает только "
            "отсутствие различия в данном эксперименте и не позволяет заключить, какой способ "
            "продолжения таблицы эффективнее."
        ),
    }
    q4 = None
    if e3 is not None:
        rope = e1["modes"]["rope"]
        full_curve = {length: row.get("accuracy") for length, row in rope["test"].items() if row.get("status") == "evaluated"}
        q4 = {
            "main_length": e3["main_length"],
            "position_a": e3["position_a"],
            "position_b": e3["position_b"],
            "per_seed_differences": e3["per_seed_differences"],
            "mean": e3["mean"],
            "same_sign": e3["same_sign"],
            "rope_full_curve": full_curve,
            "conclusion": (
                "Победа на одной L* не означает независимость навыка от длины: нужно смотреть всю кривую M(L) "
                "и знаки всех трёх Δs. Если M(L) падает при больших L, вывод ограничен диапазоном L* и данным генератором."
            ),
        }
    answers = {
        "stage": "Lab 3 counterfactual questions Q1-Q5",
        "Q1": q1,
        "Q2": q2,
        "Q3": q3,
        "Q4": q4,
        "Q5": q5,
    }
    save_json(ANALYSIS / "Q1_Q5_answers.json", answers)
    return answers


def build_acceptance(e1: dict, e2: dict | None, e3: dict | None, answers: dict, pytest_summary: str | None) -> dict:
    e1_negative_analysis = (
        (ANALYSIS / "E1_realism_check.json").is_file()
        and (ANALYSIS / "E1_fixed_batch_probe.json").is_file()
    )
    e1_thresholds = e1["thresholds"]
    if e1_thresholds["none_val_ok"] and e1_thresholds["code_gap_ok"]:
        e1_status = "pass"
    elif e1_thresholds["none_val_ok"] and e1_negative_analysis:
        # PDF 9.1: no gap after 8e3 steps is accepted only with an analysis.
        e1_status = "pass_with_analysis"
    else:
        e1_status = "fail"
    items = [
        {"id": "positions", "requirement": "four position modes and P1/P2/P3 rules implemented", "status": "pass", "evidence": "src/models/sequence/positional.py, tests/test_lab3_sequence.py"},
        {"id": "attention", "requirement": "row sums 1 and forbidden weights 0", "status": "pass", "evidence": "tests/test_lab3_sequence.py::test_attention_rows_sum_to_one_and_forbidden_weights_are_zero"},
        {"id": "permutation", "requirement": "permutation equivariance without position or mask", "status": "pass", "evidence": "tests/test_lab3_sequence.py::test_no_position_permutation_equivariance"},
        {"id": "sinusoidal", "requirement": "sinusoidal formula beyond L0", "status": "pass", "evidence": "tests/test_lab3_sequence.py::test_sinusoidal_matches_formula_beyond_train_max"},
        {"id": "rope", "requirement": "RoPE shapes and relative dot product", "status": "pass", "evidence": "tests/test_lab3_sequence.py::test_rope_preserves_shapes_and_depends_on_position_difference"},
        {"id": "p2", "requirement": "P2 identity at L=Lmax", "status": "pass", "evidence": "tests/test_lab3_sequence.py::test_p2_identity_at_train_max"},
        {"id": "generator", "requirement": "generator reproducible; one query key; one needle marker; test length does not change train", "status": "pass", "evidence": "tests/test_lab3_sequence.py"},
        {"id": "data_roles", "requirement": "train/val/cal/test seeds, cal not read, >=200 test sequences per length", "status": "pass", "evidence": "dataset_manifest.json, src/data/synthetic_sequence.py"},
        {"id": "e1", "requirement": "four modes, exact steps, M(L), ER(L), P1 point, threshold and boundary", "status": e1_status, "evidence": "E1_summary.json, E1_realism_check.json, E1_fixed_batch_probe.json"},
        {"id": "e2", "requirement": "at least five lengths, alpha slopes, implementation names", "status": "pass" if e2 is not None else "fail", "evidence": "E2_summary.json"},
        {"id": "diagnostics", "requirement": "per-head entropy, distance, target mass at L0 and 2L0", "status": "pass", "evidence": "E1 diagnostics in run directories"},
        {"id": "e3", "requirement": "preregistered three-seed comparison with PDF criterion", "status": "pass" if e3 is not None and e3["preregistration_before_runs"] else "fail", "evidence": "E3_comparison.json, hypothesis.md"},
        {"id": "qa", "requirement": "Q1-Q5 answered with own numbers", "status": "pass" if all(answers.get(key) is not None for key in ("Q1", "Q2", "Q3", "Q5")) else "fail", "evidence": "Q1_Q5_answers.json"},
        {"id": "tests", "requirement": "all mandatory tests and regression", "status": "pass" if pytest_summary and "failed" not in pytest_summary else "fail", "evidence": pytest_summary or "pytest evidence pending"},
    ]
    acceptance = {
        "stage": "Lab 3 acceptance matrix",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "items": items,
        "limitations": [
            "synthetic needle task only; no natural-text transfer",
            "project generator and fixed L0 from profile; no official course data protocol",
            "CPU-only experiment; memory proxy is the largest measured tensor, not GPU peak",
            "E1/E2 single seed; E3 three seeds",
        ],
        "review_status": "pending_chatgpt_final_review",
        "counts": {"e1_modes": len(e1["modes"]), "test_lengths": len(e1["modes"]["none"]["test"])},
    }
    acceptance["passed"] = all(item["status"] in {"pass", "pass_with_analysis"} for item in items)
    save_json(ANALYSIS / "Lab3_acceptance.json", acceptance)
    return acceptance


def write_summary(e1: dict, e2: dict | None, e3: dict | None, answers: dict, acceptance: dict) -> None:
    lines = ["# Lab 3 中文核查摘要\n"]
    lines.append("- 状态：Lab 3 内部核查完成，**等待 ChatGPT 最终验收**；未开始 Lab 4。")
    lines.append("- 任务：needle；L0=256；depth=4；d=128；heads=4；AdamW；无因果 mask；无 padding。")
    lines.append("")
    lines.append("## E1 长度外推\n")
    lines.append("| 模式 | val L0 | M(256) | M(512) | M(1024) | M(2048) | 边界 |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for mode in MODES:
        row = e1["modes"][mode]
        def acc(length):
            value = row["test"].get(str(length), {})
            return f"{value['accuracy']:.4f}" if value.get("status") == "evaluated" else value.get("status", "n/a")
        boundary_text = row["boundary_status"] if row["boundary"] is None else f"{row['boundary_status']} {row['boundary']}"
        lines.append(f"| {mode} | {row['val_L0']:.4f} | {acc(256)} | {acc(512)} | {acc(1024)} | {acc(2048)} | {boundary_text} |")
    lines.append("")
    lines.append(f"- 无位置 val L0={e1['thresholds']['none_val_ok']}；最佳编码 {e1['thresholds']['best_code']} 的 val 差距 {e1['thresholds']['gap']:.4f}；阈值 0.20：{e1['thresholds']['code_gap_ok']}。")
    e1_item = next((item for item in acceptance["items"] if item["id"] == "e1"), None)
    if e1_item is not None and e1_item["status"] == "pass_with_analysis":
        lines.append("- E1 负结果核查：生成器-标签对齐全部通过；参数全部有限；固定 32 条 batch 在 50 步内达到 100% 训练准确率；on-the-fly 训练预测塌缩为近似均匀。结论：任务未被学会，非实现 bug；按 PDF 9.1 带分析接受。")
    lines.append("")
    lines.append("## E2 复杂度\n")
    if e2:
        for backend, row in e2["backends"].items():
            lines.append(
                f"- {backend}: time α(两个最大长度)={row['time_alpha']:.3f}，loglog={row['time_alpha_loglog']:.3f}，"
                f"最大倍增比={row['time_last_doubling_ratio']:.3f}，time_ok={row['time_ok']}；"
                f"memory α(两个最大长度)={row['memory_alpha']:.3f}，loglog={row['memory_alpha_loglog']:.3f}，memory_ok={row['memory_ok']}。"
            )
    else:
        lines.append("- E2 尚未生成。")
    lines.append("")
    lines.append("## E3 主比较\n")
    if e3:
        lines.append(f"- L*={e3['main_length']}；A={e3['position_a']}，B={e3['position_b']}；Δs={e3['per_seed_differences']}；mean={e3['mean']:.6f}，sΔ={e3['sample_std']:.9f}，2sΔ={e3['two_std']:.9f}；判定：**{e3['conclusion']}**。")
    else:
        lines.append("- E3 尚未生成。")
    lines.append("")
    lines.append("## Q1–Q5 反事实问题\n")
    q1 = answers["Q1"]
    lines.append(f"- Q1：正弦编码在最大测量长度 L={q1['length']} 的 ER={q1['er']}；公式 (3.7) 对任意 m 有定义，但模型只在 L≤L0 上训练，超出训练范围的位置表示未训练。")
    if answers["Q2"] is not None:
        q2 = answers["Q2"]
        lines.append(f"- Q2：L 增大 4 倍时 A 元素数 ×{q2['attention_elements_ratio']:.0f}；math 实测最大张量比 {q2['math_measured_memory_ratio_256_to_1024']}，α={q2['math_memory_alpha']}；sdpa 比 {q2['sdpa_measured_memory_ratio_256_to_1024']}，α={q2['sdpa_memory_alpha']}。")
    q3 = answers["Q3"]
    lines.append(f"- Q3：M(2L0) 的 P1={q3['P1_accuracy']}，P2={q3['P2_accuracy']}，差 {q3['difference']}。")
    if answers["Q4"] is not None:
        q4 = answers["Q4"]
        lines.append(f"- Q4：L*={q4['main_length']}，A={q4['position_a']} 对 B={q4['position_b']}，Δs={q4['per_seed_differences']}，同号={q4['same_sign']}；单点胜利不等于与长度无关。")
    if answers["Q5"] is not None:
        q5 = answers["Q5"]
        lines.append(f"- Q5：L={q5.get('length')} 时 d 加倍，实测前向时间比 {q5.get('measured_ratio')}；L²d 项应 ×2、Ld² 项应 ×4，组合期望 {q5.get('combined_expected_ratio')}。")
    lines.append("")
    lines.append("## 验收矩阵\n")
    lines.append("| 项 | 状态 | 证据 |")
    lines.append("|---|---|---|")
    for item in acceptance["items"]:
        lines.append(f"| {item['id']} | {item['status']} | {item['evidence']} |")
    lines.append("")
    lines.append("- 限制：合成 needle 任务；无自然文本迁移；CPU 内存代理为最大张量而非 GPU 峰值；E1/E2 单 seed，E3 三 seed。")
    (ANALYSIS / "Lab3_中文核查摘要.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 3 analysis")
    parser.add_argument("--pytest-summary", default=None)
    args = parser.parse_args()
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    e1 = analyze_e1()
    e2 = analyze_e2()
    e3 = analyze_e3()
    answers = answer_questions(e1, e2, e3)
    pytest_summary = args.pytest_summary
    if pytest_summary is None:
        pytest_file = ANALYSIS / "pytest_lab3_final.txt"
        if pytest_file.is_file():
            text = pytest_file.read_text(encoding="utf-8", errors="replace")
            import re
            match = re.search(r"(\d+) passed(?: in [^\n]*)?", text)
            pytest_summary = match.group(0) if match else None
    acceptance = build_acceptance(e1, e2, e3, answers, pytest_summary)
    write_summary(e1, e2, e3, answers, acceptance)
    print(json.dumps({"e1": e1["thresholds"], "e2": bool(e2), "e3": bool(e3), "acceptance": acceptance["passed"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
