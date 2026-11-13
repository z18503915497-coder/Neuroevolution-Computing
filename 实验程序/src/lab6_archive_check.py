# -*- coding: utf-8 -*-
"""Local consistency audit for the final Lab 6 archive."""
from __future__ import annotations

import json
from pathlib import Path

from .utils import resolve_project_path, save_json

ANALYSIS = resolve_project_path("实验结果/实验6/分析")
OUTPUT = ANALYSIS / "Lab6_archive_consistency.json"


def main() -> None:
    limits = json.loads((ANALYSIS / "Lab6_energy_limits.json").read_text(encoding="utf-8"))
    noise = json.loads((ANALYSIS / "E3_sampling_noise.json").read_text(encoding="utf-8"))
    eta = json.loads((ANALYSIS / "E1_eta_selection_audit.json").read_text(encoding="utf-8"))
    e3 = json.loads((ANALYSIS / "E3_comparison.json").read_text(encoding="utf-8"))
    acceptance = json.loads((ANALYSIS / "Lab6_acceptance.json").read_text(encoding="utf-8"))
    report = json.loads((ANALYSIS / "Lab6_report_check.json").read_text(encoding="utf-8"))

    energy_ok = all(
        case["true_log_ratio"] > case["max_energy_contrast"] for case in limits["cases"]
    ) and all(
        row["center_at_lower_bound"] and row["bridge_at_upper_bound"] and row["zero_at_upper_bound"]
        for row in limits["trained_models"]
    )
    sampling_ok = bool(
        noise["all_cross_deltas"]["positive_fraction"] == 1.0
        and noise["paired_deltas_same_sampling_seed"]["positive_fraction"] == 1.0
        and e3["difference_mmd2"]["established"]
        and abs(noise["all_cross_deltas"]["min"] - 0.025141409426389094) < 1e-12
    )
    eta_ok = bool(
        eta["val_matches_historical"]
        and eta["test_matches_historical"]
        and abs(eta["historical_working_eta"] - 0.02) < 1e-12
    )
    acceptance_consistency = bool(
        acceptance["passed"]
        and acceptance["energy_limits"]["passed"]
        and acceptance["sampling_noise"]["passed"]
        and acceptance["eta_selection"]["passed"]
        and abs(
            acceptance["sampling_noise"]["min_cross_delta"]
            - noise["all_cross_deltas"]["min"]
        )
        < 1e-12
    )
    result = {
        "stage": "Lab 6 final archive consistency",
        "energy_limits_ok": energy_ok,
        "sampling_noise_ok": sampling_ok,
        "eta_selection_ok": eta_ok,
        "acceptance_consistency_ok": acceptance_consistency,
        "report_check_ok": bool(report["passed"]),
        "report_pages": report["pdf_pages"],
        "report_tables": report["table_count"],
        "checks": {
            "energy_cases": [
                {
                    "target": case["target"],
                    "true_log_ratio": case["true_log_ratio"],
                    "max_energy_contrast": case["max_energy_contrast"],
                }
                for case in limits["cases"]
            ],
            "sampling_cross_min": noise["all_cross_deltas"]["min"],
            "sampling_cross_positive_fraction": noise["all_cross_deltas"]["positive_fraction"],
            "e3_main_mean": e3["difference_mmd2"]["mean"],
            "e3_main_established": e3["difference_mmd2"]["established"],
            "eta_historical": eta["historical_working_eta"],
            "eta_val": eta["val_based_fallback_eta"],
            "eta_test": eta["test_based_fallback_eta"],
        },
        "passed": bool(
            energy_ok and sampling_ok and eta_ok and acceptance_consistency and report["passed"]
        ),
    }
    save_json(OUTPUT, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
