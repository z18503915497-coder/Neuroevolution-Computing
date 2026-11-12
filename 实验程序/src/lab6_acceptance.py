# -*- coding: utf-8 -*-
"""Independent Lab 6 acceptance audit from saved RUN_ID artifacts."""
from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

from .analysis.generative_comparison import paired_difference, verdict
from .diagnostics.density_metrics import flow_nll
from .diagnostics.mcmc import quadratic_chain_variance
from .generative.distributions import load_or_create_datasets
from .lab6_analysis import load_model, load_run
from .utils import load_json, resolve_project_path, save_json

PROGRAM_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PROGRAM_ROOT.parent
ANALYSIS = PROJECT_ROOT / "实验结果/实验6/分析"
RUNS_ROOT = PROJECT_ROOT / "实验结果/实验6/runs"
HYPOTHESIS = PROGRAM_ROOT / "hypothesis_lab6.md"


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
        ["git", "show", f"{commit}:{path}"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.stdout if result.returncode == 0 else None


def git_commit_time(commit: str) -> str | None:
    result = subprocess.run(
        ["git", "show", "-s", "--format=%cI", commit],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.stdout.strip() if result.returncode == 0 else None


def main() -> None:
    e1 = load_json(ANALYSIS / "E1_summary.json")
    e2 = load_json(ANALYSIS / "E2_summary.json")
    e3 = load_json(ANALYSIS / "E3_comparison.json")
    answers = load_json(ANALYSIS / "Q1_Q5_answers.json")
    freeze = load_json(ANALYSIS / "E3_freeze.json")
    runs = registry()

    # --- E1 independent recomputation -------------------------------------
    variance_errors = []
    for index, eta in enumerate(e1["profile_eta_grid"]):
        result = quadratic_chain_variance(
            eta, e1["temperature"], chains=8, steps=200000, burn=10000, seed=5000 + index
        )
        expected = next(
            row for row in e1["variance_rows"] if abs(row["eta"] - eta) < 1e-12
        )
        variance_errors.append(abs(result["measured_variance_mean"] - expected["measured_variance_mean"]))
    e1_recompute = {
        "variance_max_abs_difference": max(variance_errors),
        "variance_errors_match": max(variance_errors) < 1e-9,
        "energy_centers_below_zero": all(
            value < e1["energy_at_zero"] for value in e1["energy_at_centers"]
        ),
        "tail_bound": e1["tail"]["analytic_bound"],
        "tail_ok": e1["tail"]["analytic_bound"] <= 0.01,
        "eta_rows_complete": len(e1["eta_rows"]) == 4,
        "regimes_named": all(key in e1["regimes"] for key in ("too_small", "working", "too_large")),
    }

    # --- E2 independent NLL recomputation ---------------------------------
    e2_recompute = []
    for row in e2["rows"]:
        tag = f"e2_flow_kf{row['kf']}"
        run_dir = runs[tag]
        summary, config = load_run(run_dir)
        model, _ = load_model(summary, run_dir)
        data = load_or_create_datasets(
            str(config["lab6"]["target"]), resolve_project_path(config["data"]["root"])
        )
        metrics = flow_nll(model, data["splits"]["val"].float())
        e2_recompute.append(
            {
                "kf": row["kf"],
                "stored_nll": row["nll_val"],
                "recomputed_nll": metrics["nll"],
                "difference": abs(metrics["nll"] - row["nll_val"]),
            }
        )
    e2_nll_match = all(item["difference"] < 1e-6 for item in e2_recompute)

    # --- E3 independent paired statistics ---------------------------------
    ebm_mmd = [row["ebm_mmd2"] for row in e3["rows"]]
    flow_mmd = [row["flow_mmd2"] for row in e3["rows"]]
    difference = paired_difference(ebm_mmd, flow_mmd)
    decision = verdict(difference, noise_level=e3["noise"]["mmd2_mean"])
    e3_recompute = {
        "deltas_match": all(
            abs(a - b) < 1e-12
            for a, b in zip(difference["deltas"], e3["difference_mmd2"]["deltas"])
        ),
        "mean_match": abs(difference["mean"] - e3["difference_mmd2"]["mean"]) < 1e-12,
        "std_match": abs(difference["sample_std"] - e3["difference_mmd2"]["sample_std"]) < 1e-12,
        "verdict_match": decision["established"] == e3["difference_mmd2"]["established"],
        "parameter_ratio_ok": all(
            abs(row["parameter_ratio"] - 1.0) <= 0.20 for row in e3["rows"]
        ),
        "parameter_ratio_max_deviation": max(
            abs(row["parameter_ratio"] - 1.0) for row in e3["rows"]
        ),
        "three_seeds": len(e3["rows"]) == 3,
        "bridge_rows": len(e3["bridge"]) == 3,
    }

    # --- Hypothesis timing -------------------------------------------------
    e3_tags = [f"e3_ebm_s{seed}" for seed in (1, 2, 3)] + [
        f"e3_flow_s{seed}" for seed in (1, 2, 3)
    ]
    e3_summaries = [json.loads((runs[tag] / "summary.json").read_text(encoding="utf-8")) for tag in e3_tags]
    commits = {summary["git"]["commit"] for summary in e3_summaries}
    first_run = min(summary["created_at"] for summary in e3_summaries)
    first_run_time = datetime.fromisoformat(first_run)
    timing = []
    for commit in commits:
        content = git_show(commit, "实验程序/hypothesis_lab6.md") if commit else None
        commit_time = git_commit_time(commit) if commit else None
        commit_dt = datetime.fromisoformat(commit_time) if commit_time else None
        timing.append(
            {
                "commit": commit,
                "commit_time": commit_time,
                "first_e3_run": first_run,
                "hypothesis_has_e3_section": bool(content and "E3 —" in content),
                "hypothesis_committed_before_runs": bool(
                    commit_dt is not None and commit_dt < first_run_time
                ),
            }
        )

    # --- Run artifact completeness ----------------------------------------
    artifact_rows = []
    for tag in ["e1_ebm"] + [f"e2_flow_kf{kf}" for kf in (2, 4, 8, 16)] + e3_tags:
        run_dir = runs.get(tag)
        if run_dir is None:
            artifact_rows.append({"tag": tag, "exists": False})
            continue
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        artifact_rows.append(
            {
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
                "num_parameters": summary["num_parameters"],
            }
        )

    # --- Test evidence -----------------------------------------------------
    test_file = ANALYSIS / "pytest_lab6_final.txt"
    test_text = test_file.read_text(encoding="utf-8", errors="replace") if test_file.is_file() else ""
    passed_match = re.search(r"(\d+) passed", test_text)
    failed_match = re.search(r"(\d+) failed", test_text)
    tests_passed = bool(passed_match and int(passed_match.group(1)) > 0 and not failed_match)

    checks = {
        "E1": {
            **e1_recompute,
            "acceptance_claimed": e1["acceptance"]["passed"],
            "passed": bool(
                e1_recompute["variance_errors_match"]
                and e1_recompute["energy_centers_below_zero"]
                and e1_recompute["tail_ok"]
                and e1_recompute["eta_rows_complete"]
                and e1_recompute["regimes_named"]
                and e1["acceptance"]["passed"]
            ),
        },
        "E2": {
            "nll_recomputed": e2_recompute,
            "nll_match": e2_nll_match,
            "all_depths": len(e2["rows"]) == 4,
            "invertibility_ok": all(row["inv_passed"] for row in e2["rows"]),
            "logdet_ok": all(row["logdet_passed"] for row in e2["rows"]),
            "selected_kf": e2["selected_kf"],
            "acceptance_claimed": e2["acceptance"]["passed"],
            "passed": bool(
                e2_nll_match
                and len(e2["rows"]) == 4
                and all(row["inv_passed"] for row in e2["rows"])
                and all(row["logdet_passed"] for row in e2["rows"])
                and e2["acceptance"]["passed"]
            ),
        },
        "E3": {
            **e3_recompute,
            "acceptance_claimed": e3["acceptance"]["passed"],
            "passed": bool(
                e3_recompute["deltas_match"]
                and e3_recompute["mean_match"]
                and e3_recompute["std_match"]
                and e3_recompute["verdict_match"]
                and e3_recompute["parameter_ratio_ok"]
                and e3_recompute["three_seeds"]
                and e3["acceptance"]["passed"]
            ),
        },
        "hypothesis": timing,
        "hypothesis_ok": all(
            item["hypothesis_has_e3_section"] and item["hypothesis_committed_before_runs"]
            for item in timing
        ),
        "artifacts": artifact_rows,
        "artifacts_ok": all(
            row.get("exists")
            and row.get("manifest")
            and row.get("config")
            and row.get("environment")
            and row.get("summary")
            and row.get("metrics")
            and row.get("model")
            for row in artifact_rows
        ),
        "artifacts_clean_git": all(not row.get("git_dirty", True) for row in artifact_rows),
        "counterfactuals_complete": all(f"Q{index}" in answers for index in range(1, 6)),
        "tests_passed": tests_passed,
        "review_status": "pending_chatgpt_final_review",
    }
    checks["passed"] = all(
        [
            checks["E1"]["passed"],
            checks["E2"]["passed"],
            checks["E3"]["passed"],
            checks["hypothesis_ok"],
            checks["artifacts_ok"],
            checks["counterfactuals_complete"],
            checks["tests_passed"],
        ]
    )
    save_json(ANALYSIS / "Lab6_acceptance.json", checks)
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
