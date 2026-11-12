# -*- coding: utf-8 -*-
"""Audit of the E1 working-eta selection against the Lab 6 PDF data protocol."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

from .diagnostics.density_metrics import median_bandwidth, sample_quality
from .generative.distributions import get_target, load_or_create_datasets
from .generative.samplers import langevin_sample
from .lab6_analysis import load_model, load_run
from .utils import load_json, resolve_project_path, save_json

ANALYSIS = resolve_project_path("实验结果/实验6/分析")
OUTPUT = ANALYSIS / "E1_eta_selection_audit.json"
AUDIT_SEEDS = [52001, 52002, 52003, 52004, 52005]
NUM_SAMPLES = 5000


def _find_run(tag: str) -> Path:
    root = resolve_project_path("实验结果/实验6/runs")
    for summary_path in root.glob("*/summary.json"):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("tag") == tag:
            return summary_path.parent
    raise FileNotFoundError(tag)


def build_audit() -> dict:
    e1 = load_json(ANALYSIS / "E1_summary.json")
    run_dir = _find_run("e1_ebm")
    summary, config = load_run(run_dir)
    model, _ = load_model(summary, run_dir)
    target = get_target("two_blobs")
    data = load_or_create_datasets("two_blobs", resolve_project_path("实验数据/数据集/lab6"))
    val_x = data["splits"]["val"]
    test_x = data["splits"]["test"]
    bandwidth = median_bandwidth(data["splits"]["train"], 2000, 1729)["h"]
    rows = []
    historical_rows = {round(row["eta"], 12): row for row in e1["eta_rows"]}
    for index, eta in enumerate(e1["profile_eta_grid"]):
        entry = {
            "eta": float(eta),
            "historical_stable": historical_rows[round(eta, 12)]["stable"],
            "historical_mixes": historical_rows[round(eta, 12)]["mixes"],
            "historical_test_mmd2": historical_rows[round(eta, 12)]["mmd2"],
        }
        for reference_name, reference in (("val", val_x), ("test", test_x)):
            values = []
            covs = []
            for seed in AUDIT_SEEDS:
                generator = torch.Generator().manual_seed(int(seed) + 10 * index)
                samples, _ = langevin_sample(
                    model,
                    torch.randn((NUM_SAMPLES, 2), generator=generator),
                    float(eta),
                    float(e1["temperature"]),
                    int(e1["langevin_steps"]),
                    boundary="reflect",
                    domain=target.domain,
                    generator=generator,
                    record_trajectory=False,
                )
                quality = sample_quality(target, samples.double(), reference, bandwidth)
                values.append(float(quality["mmd2"]))
                covs.append(float(quality["cov"]))
            entry[f"{reference_name}_mmd2_mean"] = statistics.mean(values)
            entry[f"{reference_name}_mmd2_std"] = statistics.stdev(values)
            entry[f"{reference_name}_cov_mean"] = statistics.mean(covs)
        rows.append(entry)
    stable_rows = [row for row in rows if row["historical_stable"]]
    val_fallback = min(stable_rows, key=lambda row: row["val_mmd2_mean"])
    test_fallback = min(stable_rows, key=lambda row: row["test_mmd2_mean"])
    historical_working = float(e1["regimes"]["working"])
    result = {
        "stage": "Lab 6 E1 working-eta selection audit",
        "pdf_notes": {
            "section_10_1": (
                "Для каждого η из lab6_eta при T=1 и K=50 посчитайте MMD2, Cov, DK "
                "и долю точек вне Ω. Рабочий шаг — наименьший η с тремя свойствами; "
                "если такого η нет, возьмите устойчивый шаг с наименьшим MMD2."
            ),
            "section_6_4": (
                "Качество примеров измеряют на N=5000 примерах и точках test; "
                "MMD2 сравнивает точки цели и точки модели."
            ),
            "lab0_rule": (
                "Общее правило ЛР0: test не используется для выбора. В ЛР6 метрика "
                "MMD2 определена через точки test, и запасное правило 10.1 не "
                "называет отдельного val-набора."
            ),
        },
        "rows": rows,
        "audit_seeds": AUDIT_SEEDS,
        "num_samples": NUM_SAMPLES,
        "historical_working_eta": historical_working,
        "historical_basis": "test-based MMD2 fallback (recorded in E1_summary.json)",
        "val_based_fallback_eta": float(val_fallback["eta"]),
        "test_based_fallback_eta": float(test_fallback["eta"]),
        "val_matches_historical": abs(float(val_fallback["eta"]) - historical_working) < 1e-12,
        "test_matches_historical": abs(float(test_fallback["eta"]) - historical_working) < 1e-12,
        "protocol_judgement_ru": (
            "Исторический выбор η=0.02 опирался на MMD2 относительно test, как "
            "определено в 6.4; запасное правило 10.1 не задаёт отдельного val. "
            "Это соответствует букве ЛР6, но расходится с общим принципом ЛР0 "
            "«test не для выбора». Выбор не изменяется задним числом; ограничение "
            "фиксируется, а проверка на val показывает, совпал бы выбор или нет."
        ),
        "protocol_judgement_zh": (
            "历史 η=0.02 使用 test MMD2 回退，符合 Lab 6 PDF 6.4/10.1 的字面定义，"
            "但与 Lab 0 的“test 不用于选择”原则冲突；不事后修改选择，记录限制，"
            "并用 val MMD2 做对照。"
        ),
    }
    return result


def main() -> None:
    result = build_audit()
    save_json(OUTPUT, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
