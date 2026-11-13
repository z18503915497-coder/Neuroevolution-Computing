# -*- coding: utf-8 -*-
"""Record the FPR@95 protocol correction without touching historical runs."""
from __future__ import annotations

import json

from .utils import resolve_project_path, save_json

ANALYSIS = resolve_project_path("实验结果/实验8/分析")


def main() -> None:
    old = json.loads((ANALYSIS / "Lab8_ood_summary_before_fpr95_fix.json").read_text(encoding="utf-8"))
    new = json.loads((ANALYSIS / "Lab8_ood_summary.json").read_text(encoding="utf-8"))
    rows = []
    for old_row, new_row in zip(old["rows"], new["rows"]):
        assert old_row["label"] == new_row["label"]
        for temperature in ("t1", "tstar"):
            for measure in ("umsp", "entropy", "margin"):
                old_value = float(old_row[temperature][measure]["fpr_at_95"])
                details = new_row[temperature][measure]["fpr_at_95_details"]
                rows.append({
                    "label": old_row["label"],
                    "temperature": temperature,
                    "measure": measure,
                    "old_fpr_at_95_void": old_value,
                    "new_fpr_at_95": float(details["id_fpr"]),
                    "new_ood_tpr": float(details["ood_tpr"]),
                    "new_threshold": float(details["threshold"]),
                    "id_count": int(details["id_count"]),
                    "ood_count": int(details["ood_count"]),
                })
    record = {
        "stage": "Lab 8 FPR@95 protocol correction",
        "status": "corrected; pending ChatGPT final acceptance",
        "pdf_definition": (
            "FPR@95 = Pr(U(X_ID) > tau95), where tau95 is the threshold at which "
            "95% of OOD objects are recognized"
        ),
        "error": (
            "The previous implementation used the 95th percentile of OOD scores as tau95. "
            "With larger scores meaning more OOD-like, that threshold detects only about "
            "5% of OOD objects; the old FPR@95 values therefore describe a TPR≈5% "
            "operating point and are void."
        ),
        "corrected_protocol": {
            "positive_class": "OOD",
            "score_direction": "higher score = more OOD-like",
            "threshold": (
                "highest observed OOD score whose inclusive rate P(U_OOD >= tau) is at least 0.95"
            ),
            "tie_rule": "scores equal to the threshold count as OOD for both TPR and FPR",
            "fpr": "share of ID scores >= tau95",
        },
        "old_run_id": old["run_id"],
        "new_run_id": new["run_id"],
        "old_summary_copy": "实验结果/实验8/分析/Lab8_ood_summary_before_fpr95_fix.json",
        "old_values_void": True,
        "rows": rows,
    }
    save_json(ANALYSIS / "Lab8_ood_fpr95_correction.json", record)
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
