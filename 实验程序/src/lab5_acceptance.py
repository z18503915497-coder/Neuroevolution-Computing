# -*- coding: utf-8 -*-
"""Audit Lab 5 against the PDF acceptance checklist and saved RUN_IDs."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .utils import load_yaml, resolve_program_path

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "实验结果/实验5/分析"
RUNS = PROJECT / "实验结果/实验5/runs"
OUT = ANALYSIS / "Lab5_acceptance.json"

EXPERIMENT_TAGS = [
    "e1_mlp", "e1_gcn", "e1_gat",
    *[f"e1_gcn_delete_p{p:g}" for p in (0.0, 0.1, 0.3, 0.5, 0.8, 1.0)],
    *[f"e2_gcn_g_s{s}" for s in (1, 2, 3)],
    *[f"e2_gcn_null_s{s}" for s in (1, 2, 3)],
    *[f"e2_mlp_s{s}" for s in (1, 2, 3)],
    "e2_gcn_erdos_s1",
    *[f"e3_gcn_d{d}" for d in (2, 4, 8, 16)],
    "e3_gcn_residual_d16", "q1_gat_null_s1", "q2_gcn_add_s1",
]


def load(name: str) -> dict:
    return json.loads((ANALYSIS / name).read_text(encoding="utf-8"))


def latest_summaries() -> dict:
    latest = {}
    for path in RUNS.glob("*/summary.json"):
        summary = json.loads(path.read_text(encoding="utf-8"))
        tag = summary.get("tag")
        if not tag:
            continue
        stamp = path.stat().st_mtime
        if tag not in latest or stamp > latest[tag][0]:
            latest[tag] = (stamp, summary, path)
    return {tag: value[1] for tag, value in latest.items()}


def main() -> None:
    selection = load("grid_selection.json")
    e1 = load("E1_index.json")
    e2 = load("E2_null_model.json")
    e3 = load("E3_depth.json")
    answers = load("Q1_Q5_answers.json")
    report = load("Lab5_report_check.json")
    profile = load_yaml(resolve_program_path("configs/profiles/P0de9b5.yaml"))["profile"]
    summaries = latest_summaries()
    required = set(EXPERIMENT_TAGS) | {entry["tag"] for entry in selection.values()}
    missing = sorted(tag for tag in required if tag not in summaries)
    dirty = sorted(tag for tag in required if tag in summaries and summaries[tag]["git"].get("dirty"))
    commits = sorted({summaries[tag]["git"]["commit"] for tag in required if tag in summaries})
    data_fingerprints = sorted({summaries[tag]["data"]["data_fingerprint"] for tag in EXPERIMENT_TAGS if tag in summaries})

    isolation_checks = []
    for row in e1["mode_eval_on_perturbed"]:
        p = round(float(row["p"]), 3)
        if p in (0.3, 0.5, 0.8):
            expected = float(row["isolated_expected"])
            observed = float(row["isolated_total"])
            relative = abs(observed - expected) / expected if expected else None
            isolation_checks.append({"p": p, "observed": observed, "expected": expected, "relative_gap": relative})
    isolation_passed = all(
        item["relative_gap"] is not None and item["relative_gap"] <= 0.2 for item in isolation_checks
    )
    p1_mode2 = next(row for row in e1["mode_train_on_perturbed"] if round(float(row["p"]), 1) == 1.0)
    p1_gap = abs(float(p1_mode2["test_accuracy"]) - float(e1["mlp"]["test_accuracy"]))
    null_success = [float(row["null_info"]["success_rate"]) for row in e2["rows"]]
    pytest_text = (ANALYSIS / "pytest_lab5_final.txt").read_text(encoding="utf-8", errors="replace")
    pytest_match = re.search(r"(\d+) passed", pytest_text)
    resume_text = (ANALYSIS / "pytest_lab5_resume.txt").read_text(encoding="utf-8", errors="replace")
    resume_match = re.search(r"(\d+) passed", resume_text)

    checks = [
        {"id": "profile", "passed": profile["lab5_dataset"] == "citeseer" and profile["lab5_second_gnn"] == "gat" and profile["lab5_depths"] == [2, 4, 8, 16], "evidence": {k: profile[k] for k in ("lab5_dataset", "lab5_second_gnn", "lab5_depths")}},
        {"id": "published_graph_stats", "passed": abs(e1["gcn"]["summary"]["data"]["base_stats"]["h_edge"] - 0.74) < 0.01 and e1["gcn"]["summary"]["data"]["base_stats"]["num_components"] == 438 and e1["gcn"]["summary"]["data"]["base_stats"]["num_isolated"] == 48, "evidence": {k: e1["gcn"]["summary"]["data"]["base_stats"][k] for k in ("h_edge", "num_components", "num_isolated")}},
        {"id": "e1_gtop", "passed": e1["Gtop_gcn"] > 0 and e1["Gtop_second"] > 0, "evidence": {"Gtop_gcn": e1["Gtop_gcn"], "Gtop_second": e1["Gtop_second"]}},
        {"id": "e1_isolated_formula", "passed": isolation_passed, "evidence": isolation_checks},
        {"id": "e1_p1_matches_mlp", "passed": p1_gap <= 0.05, "evidence": {"p1_mode2": p1_mode2["test_accuracy"], "mlp": e1["mlp"]["test_accuracy"], "gap": p1_gap}},
        {"id": "e2_criterion", "passed": bool(e2["same_sign"] and e2["established"] and e2["hdeg_check_passed"]), "evidence": {"deltas": e2["deltas"], "mean": e2["mean_delta"], "std": e2["std_delta"], "same_sign": e2["same_sign"], "established": e2["established"], "hdeg_check_passed": e2["hdeg_check_passed"]}},
        {"id": "null_success_rate", "passed": all(value >= 0.9 for value in null_success), "evidence": null_success},
        {"id": "e3_lstar_and_causes", "passed": all(row["cause"] for row in e3["rows"]) and e3["lstar"] is not None and e3["residual_d16"] is not None, "evidence": [{"depth": row["depth"], "val": row["val_accuracy"], "drop": row["drop"], "cause": row["cause"]} for row in e3["rows"]]},
        {"id": "counterfactuals", "passed": all(key in answers for key in ("Q1", "Q2", "Q3", "Q4", "Q5")), "evidence": list(answers.keys())},
        {"id": "report", "passed": bool(report.get("passed")), "evidence": {k: report.get(k) for k in ("passed", "pdf_pages", "figure_count", "table_count", "gost_table_captions", "e3_heuristic_wording")}},
        {"id": "checkpoint_resume", "passed": bool(resume_match and int(resume_match.group(1)) >= 1), "evidence": resume_text.strip().splitlines()[-1]},
        {"id": "tests", "passed": bool(pytest_match and int(pytest_match.group(1)) >= 117), "evidence": pytest_text.strip().splitlines()[-1]},
        {"id": "provenance", "passed": not missing and not dirty and len(commits) <= 4 and len(data_fingerprints) == 1, "evidence": {"missing": missing, "dirty": dirty, "commits": commits, "data_fingerprints": data_fingerprints}},
    ]
    passed = all(item["passed"] for item in checks)
    payload = {
        "stage": "Lab 5 acceptance matrix",
        "items": checks,
        "limitations": [
            "one graph (CiteSeer) and one profile",
            "the course split protocol file is absent; Planetoid standard masks are used",
            "E1 and E3 are exploratory with one seed; E2 uses three seeds on one split",
            "native PyTorch GCN/SAGE/GAT implementations; PyG is not installed",
            "CPU only; no GPU peak memory measurement",
            "E3 causes are heuristic diagnoses from E_hat, probe and rho_T, not causal proofs",
            "historical grid runs computed test metrics at the end of each run; selection used val only, and the future flow skips test",
            "the resume best-state/RNG defect was fixed after the historical runs; historical RUN_IDs and checkpoints were not modified",
        ],
        "review_status": "accepted_with_recorded_limitations",
        "passed": passed,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
