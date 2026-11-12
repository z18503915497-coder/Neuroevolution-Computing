# -*- coding: utf-8 -*-
"""Cross-file consistency checks for the final Lab 4 deliverables."""
from __future__ import annotations

import json
import re
from pathlib import Path

import docx
import yaml

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "实验结果/实验4/分析"
REPORT_DIR = PROJECT / "实验报告/实验4"
OUT = ANALYSIS / "Lab4_consistency_check.json"


def load(name):
    return json.loads((ANALYSIS / name).read_text(encoding="utf-8"))


def report_text() -> str:
    document = docx.Document(str(REPORT_DIR / "实验4_正式报告.docx"))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    for table in document.tables:
        for row in table.rows:
            text += "\n" + "\t".join(cell.text for cell in row.cells)
    return text


def fmt(value, digits=4):
    return f"{float(value):.{digits}f}"


def optimizer_name(run_dir: str) -> str | None:
    path = PROJECT / run_dir.replace("\\", "/") / "config.resolved.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    return str(config.get("optimizer", {}).get("name"))


def main():
    q2 = load("Q2_color_control_frozen.json")
    q4 = load("Q4_probe_z_frozen.json")
    answers = load("Q1_Q5_answers.json")
    summary = (ANALYSIS / "Lab4_中文核查摘要.md").read_text(encoding="utf-8")
    e1 = load("E1_index.json")
    e2 = load("E2_augmentation.json")
    boundary = load("E2_boundary.json")
    report = report_text()
    report_check = load("Lab4_report_check.json")
    issues = []

    values = {
        "Q2_T": fmt(q2["t_accuracy"]),
        "Q2_no_color": fmt(q2["no_color_accuracy"]),
        "Q4_h": fmt(q4["h_accuracy"]),
        "Q4_z": fmt(q4["z_accuracy"]),
    }
    answer_values = {
        "Q2_T": fmt(answers["Q2"]["t_accuracy"]),
        "Q2_no_color": fmt(answers["Q2"]["no_color_accuracy"]),
        "Q4_h": fmt(answers["Q4"]["h_accuracy"]),
        "Q4_z": fmt(answers["Q4"]["z_accuracy"]),
    }
    for key, value in values.items():
        if answer_values[key] != value:
            issues.append(f"{key}: frozen {value} != Q1_Q5 {answer_values[key]}")
        if value not in summary:
            issues.append(f"{key}: {value} missing in Chinese summary")
        if value not in report:
            issues.append(f"{key}: {value} missing in DOCX")

    optimizer_runs = {name: optimizer_name(e1[name]["run_dir"]) for name in ("b0", "b1", "simclr")}
    optimizer_runs.update(
        {name: optimizer_name(item["run_dir"]) for name, item in e2["variants"].items()}
    )
    if any(value != "adamw" for value in optimizer_runs.values()):
        issues.append(f"optimizer mismatch: {optimizer_runs}")
    if "AdamW" not in report:
        issues.append("DOCX does not mention AdamW")
    if "SGD momentum" in report or "SGD с импульсом" in report:
        issues.append("DOCX still claims SGD momentum")

    boundary_values = {
        "only_crop_probe": fmt(boundary["variants"]["only_crop"]["evaluation"]["probe"]["test_accuracy"]),
        "only_crop_knn": fmt(boundary["variants"]["only_crop"]["evaluation"]["knn"]["accuracy"]),
        "none_probe": fmt(boundary["variants"]["none"]["evaluation"]["probe"]["test_accuracy"]),
        "none_knn": fmt(boundary["variants"]["none"]["evaluation"]["knn"]["accuracy"]),
        "b0_probe": fmt(e2["baseline_probe"]),
    }
    for key, value in boundary_values.items():
        if value not in report:
            issues.append(f"boundary {key}={value} missing in DOCX")
    none_z = boundary["variants"]["none"]["evaluation"]["diagnostics"].get("z_hat", {})
    if fmt(none_z.get("reff_over_d"), 3) not in report:
        issues.append("boundary none reff/d missing in DOCX")
    if "e2_only_crop" not in report or "e2_none" not in report:
        issues.append("boundary RUN_ID labels missing in DOCX")
    run_ids = re.findall(r"[0-9a-f]{64}_[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8}", report)
    if len(run_ids) != 10:
        issues.append(f"expected 10 complete RUN_IDs, found {len(run_ids)}")
    if not all(check.get("passed") for check in report_check.get("checks", {}).values()):
        issues.append("report check has failed items")
    if report_check.get("page_count_docx") != report_check.get("page_count_pdf"):
        issues.append("DOCX/PDF page count mismatch")

    record = {
        "stage": "Lab 4 cross-file consistency check",
        "q2_q4_frozen_values": values,
        "q2_q4_answer_values": answer_values,
        "optimizer_runs": optimizer_runs,
        "boundary_values": boundary_values,
        "boundary_none_reff_over_d": none_z.get("reff_over_d"),
        "run_id_count": len(run_ids),
        "report_pages": [report_check.get("page_count_docx"), report_check.get("page_count_pdf")],
        "issues": issues,
        "passed": not issues,
    }
    OUT.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: record[key] for key in ("passed", "issues", "q2_q4_frozen_values", "boundary_values", "run_id_count")}, ensure_ascii=False, indent=2))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
