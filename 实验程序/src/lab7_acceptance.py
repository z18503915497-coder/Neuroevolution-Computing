# -*- coding: utf-8 -*-
"""Independent Lab 7 acceptance audit from saved RUN_ID artifacts."""
from __future__ import annotations

import json
import math
import re
import subprocess
from datetime import datetime
from pathlib import Path

from .analysis.generative_comparison import paired_difference, verdict
from .utils import load_json, save_json

PROGRAM_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PROGRAM_ROOT.parent
ANALYSIS = PROJECT_ROOT / "实验结果/实验7/分析"
RUNS_ROOT = PROJECT_ROOT / "实验结果/实验7/runs"
HYPOTHESIS = PROGRAM_ROOT / "hypothesis_lab7.md"


def registry() -> dict[str, Path]:
    latest = {}
    for summary_path in RUNS_ROOT.glob("*/summary.json"):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        tag = summary.get("tag")
        if not tag:
            continue
        stamp = summary_path.stat().st_mtime
        if tag not in latest or stamp > latest[tag][0]:
            latest[tag] = (stamp, summary_path.parent)
    return {tag: path for tag, (_, path) in latest.items()}


def git_show(commit: str, path: str) -> str | None:
    result = subprocess.run(
        ["git", "show", f"{commit}:{path}"], cwd=PROJECT_ROOT,
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    return result.stdout if result.returncode == 0 else None


def git_commit_time(commit: str) -> str | None:
    result = subprocess.run(
        ["git", "show", "-s", "--format=%cI", commit], cwd=PROJECT_ROOT,
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    return result.stdout.strip() if result.returncode == 0 else None


def main() -> None:
    e1 = load_json(ANALYSIS / "E1_summary.json")
    e2 = load_json(ANALYSIS / "E2_summary.json")
    e3 = load_json(ANALYSIS / "E3_comparison.json")
    diagnostics = load_json(ANALYSIS / "Lab7_diagnostics.json")
    answers = load_json(ANALYSIS / "Q1_Q5_answers.json")
    freeze = load_json(ANALYSIS / "E3_freeze.json")
    e2_audit = load_json(ANALYSIS / "E2_selection_audit.json")
    full_val = load_json(ANALYSIS / "Lab7_full_val_lsimple.json")
    dkl_correction = load_json(ANALYSIS / "Q1_dkl_correction.json")
    runs = registry()

    e1_ok = bool(
        all(row["alpha_bar_T"] <= 1e-3 for row in e1["rows"])
        and all(row["forward"]["passed"] for row in e1["rows"])
        and len(e1["rows"]) == 2
        and e1["acceptance"]["passed"]
    )
    e2_rows = e2["rows"]
    e2_ok = bool(
        all(row["NFE"] == row["K"] for row in e2_rows if row["sampler"] == "DDIM")
        and all(row["NFE"] == freeze["T"] for row in e2_rows if row["sampler"] == "DDPM")
        and e2["acceptance"]["passed"]
    )
    a_rows = sorted([row for row in e3["rows"] if row["schedule"] == "cosine"], key=lambda row: row["seed"])
    b_rows = sorted([row for row in e3["rows"] if row["schedule"] == "linear"], key=lambda row: row["seed"])
    difference = paired_difference([row["dmode"] for row in a_rows], [row["dmode"] for row in b_rows])
    decision = verdict(difference, noise_level=e3["noise"]["dmode_mean"])
    e3_ok = bool(
        len(a_rows) == 3
        and len(b_rows) == 3
        and abs(difference["mean"] - e3["difference"]["mean"]) < 1e-12
        and decision["established"] == e3["difference"]["established"]
    )

    diagnostics_ok = True
    for result in diagnostics["results"].values():
        for row in result["timestep_errors"]:
            if row.get("identity_with_cross", 0.0) > 1e-6:
                diagnostics_ok = False

    tags = ["e1_linear", "e1_cosine"]
    tags += [f"e3_cosine_s{seed}" for seed in (1, 2, 3)]
    tags += [f"e3_linear_s{seed}" for seed in (1, 2, 3)]
    tags += ["q1_T5000"]
    artifacts = []
    for tag in tags:
        run_dir = runs.get(tag)
        if run_dir is None:
            artifacts.append({"tag": tag, "exists": False})
            continue
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        artifacts.append({
            "tag": tag,
            "run_id": summary["run_id"],
            "exists": True,
            "manifest": (run_dir / "manifest.json").is_file(),
            "config": (run_dir / "config.resolved.yaml").is_file(),
            "environment": (run_dir / "environment.txt").is_file(),
            "summary": True,
            "metrics": (run_dir / "checkpoints" / "metrics.jsonl").is_file(),
            "model": (run_dir / "checkpoints" / "model.pt").is_file(),
            "git_commit": summary["git"]["commit"],
            "git_dirty": summary["git"]["dirty"],
        })
    artifacts_ok = all(
        row.get("exists") and row.get("manifest") and row.get("config")
        and row.get("environment") and row.get("metrics") and row.get("model")
        for row in artifacts
    )

    e3_tags = [f"e3_cosine_s{seed}" for seed in (1, 2, 3)] + [f"e3_linear_s{seed}" for seed in (1, 2, 3)]
    e3_created = [json.loads((runs[tag] / "manifest.json").read_text(encoding="utf-8"))["created_at"] for tag in e3_tags]
    first_run = min(e3_created)
    first_run_time = datetime.fromisoformat(first_run)
    commits = {
        json.loads((runs[tag] / "summary.json").read_text(encoding="utf-8"))["git"]["commit"]
        for tag in e3_tags
    }
    timing = []
    for commit in commits:
        content = git_show(commit, "实验程序/hypothesis_lab7.md") if commit else None
        commit_time = git_commit_time(commit) if commit else None
        commit_dt = datetime.fromisoformat(commit_time) if commit_time else None
        timing.append({
            "commit": commit,
            "commit_time": commit_time,
            "first_e3_run": first_run,
            "hypothesis_has_e3_section": bool(content and "E3 —" in content),
            "hypothesis_committed_before_runs": bool(commit_dt is not None and commit_dt < first_run_time),
        })

    test_file = ANALYSIS / "pytest_lab7_final.txt"
    test_text = test_file.read_text(encoding="utf-8", errors="replace") if test_file.is_file() else ""
    passed_match = re.search(r"(\d+) passed", test_text)
    failed_match = re.search(r"(\d+) failed", test_text)
    tests_passed = bool(passed_match and int(passed_match.group(1)) > 0 and not failed_match)

    dkl_ok = bool(
        dkl_correction["new_value"] > 0
        and abs(dkl_correction["new_value"] / dkl_correction["alpha_bar_T"] - 1.0) < 1e-6
        and dkl_correction["old_value"] != dkl_correction["new_value"]
        and dkl_correction["conclusion_unchanged"]
    )
    e2_audit_ok = bool(
        e2_audit["K20_within_2s_test"]
        and e2_audit["K20_within_2s_val"]
        and e2_audit["selected_K"] == 20
    )
    full_val_rows = full_val["rows"]
    full_val_ok = bool(
        full_val.get("protocol_version") == 2
        and len(full_val_rows) == 9
        and all(
            row["uniform_t"]["draws_per_point"] == full_val["settings"]["draws_per_point"]
            and row["uniform_t"]["num_val_points"] == 5000
            and row["uniform_t"]["num_evaluations"]
            == row["uniform_t"]["num_val_points"] * row["uniform_t"]["draws_per_point"]
            and row["uniform_t"]["t_distribution"] == "Uniform{1,...,T}"
            and math.isfinite(row["uniform_t"]["lsimple"])
            and row["uniform_t"]["standard_error"] > 0
            and row["legacy_log_grid"]["num_distinct_t"] == len(set(row["legacy_log_grid"]["t_grid"]))
            and row["legacy_log_grid"]["reproduced"]
            for row in full_val_rows
        )
    )
    checks = {
        "E1": {"passed": e1_ok, "rows": e1["rows"]},
        "E2": {"passed": e2_ok, "selected_K": e2["selected_K"], "s_mmd": e2["s_mmd"]},
        "E3": {
            "passed": e3_ok,
            "deltas": difference["deltas"],
            "mean": difference["mean"],
            "sample_std": difference["sample_std"],
            "established": decision["established"],
            "hypothesis": timing,
        },
        "diagnostics_ok": diagnostics_ok,
        "hypothesis_ok": all(
            item["hypothesis_has_e3_section"] and item["hypothesis_committed_before_runs"] for item in timing
        ),
        "artifacts": artifacts,
        "artifacts_ok": artifacts_ok,
        "artifacts_clean_git": all(not row.get("git_dirty", True) for row in artifacts),
        "counterfactuals_complete": all(f"Q{index}" in answers for index in range(1, 6)),
        "tests_passed": tests_passed,
        "dkl_correction": {"passed": dkl_ok, "old": dkl_correction["old_value"],
                           "new": dkl_correction["new_value"],
                           "alpha_bar_T": dkl_correction["alpha_bar_T"]},
        "e2_selection_audit": {"passed": e2_audit_ok,
                               "K20_within_2s_test": e2_audit["K20_within_2s_test"],
                               "K20_within_2s_val": e2_audit["K20_within_2s_val"],
                               "ddpm_dmode": e2_audit["DDPM_reference_from_E2"]["dmode"],
                               "K20_dmode": next(row["dmode"] for row in e2_audit["rows"] if row["K"] == 20 and row["reference"] == "test")},
        "full_val_audit": {
            "passed": full_val_ok,
            "protocol_version": full_val["protocol_version"],
            "draws_per_point": full_val["settings"]["draws_per_point"],
            "data_role": full_val["settings"]["data_role"],
            "e1_ordering": full_val["e1_ordering"],
            "rows": full_val_rows,
        },
    }
    checks["passed"] = all([
        checks["E1"]["passed"], checks["E2"]["passed"], checks["E3"]["passed"],
        checks["diagnostics_ok"], checks["hypothesis_ok"], checks["artifacts_ok"],
        checks["counterfactuals_complete"], checks["tests_passed"],
        checks["dkl_correction"]["passed"], checks["e2_selection_audit"]["passed"],
        checks["full_val_audit"]["passed"],
    ])
    checks["review_status"] = (
        "accepted_with_documented_limits" if checks["passed"] else "pending_chatgpt_final_review"
    )
    checks["acceptance_basis"] = (
        "Independent-review remediation closed the Q1 DKL numerical error, "
        "documented the E2 K-selection scope and data role, re-audited the full-val "
        "L_simple under the training timestep distribution and added resume/config guards; the preregistered E3 verdict "
        "remains 'difference not established'. The original training code was "
        "not line-by-line certified externally."
    )
    save_json(ANALYSIS / "Lab7_acceptance.json", checks)
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
