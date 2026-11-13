# -*- coding: utf-8 -*-
"""Independent consistency audit for the saved Lab 8 artifacts."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .utils import resolve_project_path, save_json

ANALYSIS = resolve_project_path("实验结果/实验8/分析")
RUNS = resolve_project_path("实验结果/实验8/runs")


def _load(name: str) -> dict:
    return json.loads((ANALYSIS / name).read_text(encoding="utf-8"))


def _run_ok(run_id: str) -> dict:
    run_dir = RUNS / run_id
    return {
        "run_id": run_id,
        "exists": run_dir.is_dir(),
        "summary": (run_dir / "summary.json").is_file(),
        "config": (run_dir / "config.resolved.yaml").is_file(),
        "run_json": (run_dir / "run.json").is_file(),
    }


def main() -> None:
    e1 = _load("E1_summary.json")
    e2 = _load("E2_summary.json")
    e3 = _load("E3_summary.json")
    ood = _load("Lab8_ood_summary.json")
    profiles = {
        path.stem.replace("reliability_", ""): json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(ANALYSIS.glob("reliability_*.json"))
    }
    answers = _load("Q1_Q5_answers.json")

    accuracy_rows = []
    for row in e1["rows"]:
        accuracy_rows.append({
            "label": row["label"],
            "recorded": row["test_accuracy_recorded"],
            "measured": row["test_t1"]["accuracy"],
            "absolute_difference": abs(row["test_accuracy_recorded"] - row["test_t1"]["accuracy"]),
        })
    accuracy_ok = all(row["absolute_difference"] <= 1e-6 for row in accuracy_rows)

    e1_row = next(row for row in e1["rows"] if row["label"] == "cnn_seed1")
    e2_row = next(row for row in e2["rows"] if row["label"] == "cnn_seed1")
    clean_consistency = {
        key: {
            "e1": e1_row["test_t1"][key],
            "e2_severity_0": e2_row["conditions"]["0"]["t1"][key],
            "absolute_difference": abs(e1_row["test_t1"][key] - e2_row["conditions"]["0"]["t1"][key]),
        }
        for key in ("accuracy", "nll", "brier")
    }
    clean_consistency["ece"] = {
        "e1": e1_row["test_t1"]["ece"]["value"],
        "e2_severity_0": e2_row["conditions"]["0"]["t1"]["ece"]["value"],
        "absolute_difference": abs(
            e1_row["test_t1"]["ece"]["value"] - e2_row["conditions"]["0"]["t1"]["ece"]["value"]
        ),
    }
    clean_ok = all(entry["absolute_difference"] <= 1e-6 for entry in clean_consistency.values())

    deltas = [row["delta"] for row in e2["rows"]]
    mean = float(np.mean(deltas))
    sample_std = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
    two_std = 2.0 * sample_std
    all_positive = all(value > 0 for value in deltas)
    all_negative = all(value < 0 for value in deltas)
    established = (all_positive and mean >= two_std) or (all_negative and abs(mean) >= two_std)
    conclusion = (
        "temperature helps more on clean data" if all_positive and mean >= two_std
        else "temperature helps more on corrupted data" if all_negative and abs(mean) >= two_std
        else "difference in transfer not established"
    )
    e2_rule = {
        "deltas": deltas,
        "mean": mean,
        "sample_std": sample_std,
        "two_std": two_std,
        "established": bool(established),
        "conclusion": conclusion,
        "matches_summary": bool(
            abs(mean - e2["difference"]["mean"]) < 1e-12
            and abs(sample_std - e2["difference"]["sample_std"]) < 1e-12
            and established == e2["difference"]["established"]
            and conclusion == e2["difference"]["conclusion"]
        ),
    }

    profile_rows = []
    for label, profile in profiles.items():
        undefined = {(entry["metric"], entry["data"]) for entry in profile["undefined"]}
        profile_rows.append({
            "label": label,
            "has_undefined": bool(profile["undefined"]),
            "svhn_available": bool(profile["ood"]["svhn"]["available"]),
            "svhn_clean_metrics_undefined": ("accuracy", "svhn") in undefined,
            "cifar100_auroc_undefined": ("auroc", "cifar100") in undefined,
            "has_clean": "clean" in profile,
            "has_selective": "selective" in profile,
            "has_adversarial": "adversarial" in profile,
        })

    ood_matches = []
    for row in ood["rows"]:
        profile = profiles[row["label"]]
        stored = profile["ood"]["svhn"]
        ood_matches.append({
            "label": row["label"],
            "num_id_match": stored["num_id"] == row["num_id"] == 10000,
            "num_ood_match": stored["num_ood"] == row["num_ood"] == 26032,
            "auroc_match": abs(
                stored["t1"]["umsp"]["auroc"] - row["t1"]["umsp"]["auroc"]
            ) < 1e-12,
            "ood_run_id_match": stored["run_id"] == ood["run_id"],
        })
    ood_ok = bool(
        all(ood["checks"].values())
        and all(all(value for key, value in row.items() if key != "label") for row in ood_matches)
    )

    runs = {
        "E1": _run_ok(e1["run_id"]),
        "E2": _run_ok(e2["run_id"]),
        "E3": _run_ok(e3["run_id"]),
        "OOD": _run_ok(ood["run_id"]),
    }
    runs_ok = all(all(value for key, value in row.items() if key != "run_id") for row in runs.values())

    checks = {
        "e1_checks": e1["checks"],
        "e1_checkpoint_accuracy": accuracy_rows,
        "e1_checkpoint_accuracy_ok": accuracy_ok,
        "e2_clean_vs_e1": clean_consistency,
        "e2_clean_vs_e1_ok": clean_ok,
        "e2_rule": e2_rule,
        "e3_checks": e3["checks"],
        "reliability_profiles": profile_rows,
        "ood_matches": ood_matches,
        "ood_ok": ood_ok,
        "counterfactuals_present": all(f"Q{index}" in answers for index in range(1, 6)),
        "runs": runs,
        "runs_ok": runs_ok,
    }
    checks["passed"] = bool(
        all(e1["checks"].values())
        and accuracy_ok
        and clean_ok
        and e2_rule["matches_summary"]
        and all(e3["checks"].values())
        and all(
            row["has_undefined"] and row["svhn_available"]
            and row["svhn_clean_metrics_undefined"] and row["cifar100_auroc_undefined"]
            for row in profile_rows
        )
        and ood_ok
        and checks["counterfactuals_present"]
        and runs_ok
    )
    save_json(ANALYSIS / "Lab8_consistency.json", checks)
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
