# -*- coding: utf-8 -*-
"""Independent Lab 6 acceptance audit from saved RUN_ID artifacts."""
from __future__ import annotations

import json
import re
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

import torch
import yaml

from .analysis.generative_comparison import paired_difference, verdict
from .diagnostics.density_metrics import flow_nll, median_bandwidth, sample_quality
from .diagnostics.mcmc import quadratic_chain_variance
from .generative.distributions import get_target, load_or_create_datasets
from .generative.samplers import langevin_sample
from .lab6_analysis import load_model, load_run
from .utils import load_json, relative_path, resolve_project_path, save_json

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
    limits = load_json(ANALYSIS / "Lab6_energy_limits.json")
    sampling_noise = load_json(ANALYSIS / "E3_sampling_noise.json")
    eta_audit = load_json(ANALYSIS / "E1_eta_selection_audit.json")
    generation_timing = load_json(ANALYSIS / "Lab6_generation_timing.json")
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

    # --- E3 independent sample-metric re-estimate --------------------------
    target = get_target(e3["target"])
    data = load_or_create_datasets(
        e3["target"], resolve_project_path("实验数据/数据集/lab6")
    )
    bandwidth = median_bandwidth(data["splits"]["train"], 2000, 1729)["h"]
    test_x = data["splits"]["test"]
    reestimate = []
    tolerance = max(5.0 * e3["noise"]["mmd2_abs_mean"], 0.002)
    for row in e3["rows"]:
        for model_class, tag, key in (
            ("ebm", f"e3_ebm_s{row['seed']}", "ebm_mmd2"),
            ("flow", f"e3_flow_s{row['seed']}", "flow_mmd2"),
        ):
            run_dir = runs[tag]
            summary, config = load_run(run_dir)
            model, _ = load_model(summary, run_dir)
            generator = torch.Generator().manual_seed(
                31000 + 10 * row["seed"] + (0 if model_class == "ebm" else 1)
            )
            if model_class == "ebm":
                samples, _ = langevin_sample(
                    model,
                    torch.randn((5000, 2), generator=generator),
                    float(config["lab6"]["eta"]),
                    float(config["lab6"]["temperature"]),
                    int(config["lab6"]["langevin_steps"]),
                    boundary="reflect",
                    domain=target.domain,
                    generator=generator,
                )
            else:
                samples = model.sample(5000, generator=generator)
            quality = sample_quality(target, samples.double(), test_x, bandwidth)
            reestimate.append(
                {
                    "seed": int(row["seed"]),
                    "model_class": model_class,
                    "tag": tag,
                    "stored_mmd2": float(row[key]),
                    "recomputed_mmd2": float(quality["mmd2"]),
                    "difference": abs(float(quality["mmd2"]) - float(row[key])),
                    "recomputed_cov": float(quality["cov"]),
                    "within_tolerance": abs(float(quality["mmd2"]) - float(row[key]))
                    <= tolerance,
                }
            )
    e3_reestimate_ok = all(item["within_tolerance"] for item in reestimate)

    # --- Hypothesis timing -------------------------------------------------
    e3_tags = [f"e3_ebm_s{seed}" for seed in (1, 2, 3)] + [
        f"e3_flow_s{seed}" for seed in (1, 2, 3)
    ]
    e3_summaries = [json.loads((runs[tag] / "summary.json").read_text(encoding="utf-8")) for tag in e3_tags]
    commits = {summary["git"]["commit"] for summary in e3_summaries}
    e3_created = [
        json.loads((runs[tag] / "manifest.json").read_text(encoding="utf-8"))["created_at"]
        for tag in e3_tags
    ]
    first_run = min(e3_created)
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

    energy_limits = {
        "two_blobs": next(case for case in limits["cases"] if case["target"] == "two_blobs"),
        "four_corners": next(case for case in limits["cases"] if case["target"] == "four_corners"),
    }
    models_at_bounds = all(
        item["center_at_lower_bound"]
        and item["bridge_at_upper_bound"]
        and item["zero_at_upper_bound"]
        for item in limits["trained_models"]
    )
    energy_limits_ok = bool(
        all(case["true_log_ratio"] > case["max_energy_contrast"] for case in energy_limits.values())
        and models_at_bounds
        and energy_limits["two_blobs"]["deficit_nats"] > 19.0
        and energy_limits["four_corners"]["deficit_nats"] > 32.0
    )

    penalty_values = []
    for cfg_path in RUNS_ROOT.glob("*/config.resolved.yaml"):
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        tag = cfg.get("experiment", {}).get("tag", "")
        if tag.startswith(("e1", "e3")):
            penalty_values.append(float(cfg.get("lab6", {}).get("energy_penalty", 0.0)))
    source_train = (PROGRAM_ROOT / "src" / "train_lab6.py").read_text(encoding="utf-8")
    penalty_block = source_train.split("penalty = None", 1)[1][:400]
    penalty_gradient_fixed = "with torch.no_grad():" not in penalty_block
    trajectory_fixed = "if record_trajectory:" in (
        PROGRAM_ROOT / "src" / "generative" / "samplers.py"
    ).read_text(encoding="utf-8")

    code_fixes = {
        "energy_penalty_values_formal_runs": penalty_values,
        "energy_penalty_zero_in_all_formal_runs": all(value == 0.0 for value in penalty_values),
        "energy_penalty_gradient_bug_fixed": penalty_gradient_fixed,
        "record_trajectory_bug_fixed": trajectory_fixed,
        "historical_impact": (
            "energy_penalty was 0 in every formal E1/E3 config, so the no_grad "
            "defect could not affect the historical runs; the trajectory flag only "
            "affected memory/time, not the sampled values"
        ),
    }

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
            "sample_metric_reestimate": reestimate,
            "reestimate_tolerance": tolerance,
            "reestimate_ok": e3_reestimate_ok,
            "acceptance_claimed": e3["acceptance"]["passed"],
            "passed": bool(
                e3_recompute["deltas_match"]
                and e3_recompute["mean_match"]
                and e3_recompute["std_match"]
                and e3_recompute["verdict_match"]
                and e3_recompute["parameter_ratio_ok"]
                and e3_recompute["three_seeds"]
                and e3_reestimate_ok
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
    checks["energy_limits"] = {
        "cases": energy_limits,
        "models_at_bounds": models_at_bounds,
        "passed": energy_limits_ok,
    }
    checks["sampling_noise"] = {
        "paired_positive_fraction": sampling_noise["paired_deltas_same_sampling_seed"][
            "positive_fraction"
        ],
        "cross_positive_fraction": sampling_noise["all_cross_deltas"]["positive_fraction"],
        "min_cross_delta": sampling_noise["all_cross_deltas"]["min"],
        "mean_delta": sampling_noise["paired_deltas_same_sampling_seed"]["mean"],
        "fixed_checkpoint_std_mean_ebm": statistics.mean(
            row["mmd2_std"]
            for row in sampling_noise["per_checkpoint"]
            if row["model_class"] == "ebm"
        ),
        "seed3_reestimate_difference": sampling_noise["ebm_seed3_reestimate"]["difference"],
        "main_verdict_unchanged": e3["difference_mmd2"]["established"],
        "passed": bool(
            sampling_noise["all_cross_deltas"]["positive_fraction"] == 1.0
            and sampling_noise["paired_deltas_same_sampling_seed"]["min"] > 0.0
            and e3["difference_mmd2"]["established"]
        ),
    }
    checks["eta_selection"] = {
        "historical_working_eta": eta_audit["historical_working_eta"],
        "val_based_fallback_eta": eta_audit["val_based_fallback_eta"],
        "test_based_fallback_eta": eta_audit["test_based_fallback_eta"],
        "val_matches_historical": eta_audit["val_matches_historical"],
        "test_matches_historical": eta_audit["test_matches_historical"],
        "historical_basis": eta_audit["historical_basis"],
        "protocol_note": eta_audit["protocol_judgement_ru"],
        "passed": bool(
            eta_audit["val_matches_historical"] and eta_audit["test_matches_historical"]
        ),
    }
    checks["code_fixes"] = {**code_fixes, "passed": bool(
        code_fixes["energy_penalty_zero_in_all_formal_runs"]
        and code_fixes["energy_penalty_gradient_bug_fixed"]
        and code_fixes["record_trajectory_bug_fixed"]
    )}
    checks["generation_timing"] = {
        "old_protocol": generation_timing["old_protocol"],
        "new_protocol": generation_timing["new_protocol"],
        "rows": generation_timing["rows"],
        "passed": all(row["new_median_sec"] > 0 for row in generation_timing["rows"]),
    }
    checks["scientific_limitations"] = [
        "energy (6.2) with s=3 and |r|<1 bounds the representable log density ratio by exp(1.7778) for two_blobs and exp(1.6528) for four_corners, while the true contrasts are 21.529 and 34.029 nats",
        "the trained energies sit on the r=-1/r=+1 bounds, so the EBM's expressiveness is saturated independently of the sampler",
        "K=50 short-run Langevin sampling gives Cov=0 at every eta in E1",
        "the historical E1 eta=0.02 fallback used test-based MMD2, consistent with PDF 6.4/10.1 but not with the general Lab 0 test-not-for-selection principle",
        "fixed-checkpoint sampling noise is comparable to the training-seed 2s_delta, so 2s_delta understates total uncertainty",
        "the flow bridge log-density is strongly seed-dependent (-59.4 to -16.5 nats)",
    ]
    checks["unproven_causal_explanations"] = [
        "the exact decomposition of the EBM error into expressiveness and sampling components is not identified",
        "whether a longer chain or longer training would fix the EBM is not tested and is not claimed",
        "the cause of the flow bridge seed variability is not isolated",
        "the flow's bridge behaviour is not generalized beyond Kf=4, c=4 and four_corners",
    ]
    checks["passed"] = all(
        [
            checks["E1"]["passed"],
            checks["E2"]["passed"],
            checks["E3"]["passed"],
            checks["hypothesis_ok"],
            checks["artifacts_ok"],
            checks["counterfactuals_complete"],
            checks["tests_passed"],
            checks["energy_limits"]["passed"],
            checks["sampling_noise"]["passed"],
            checks["eta_selection"]["passed"],
            checks["code_fixes"]["passed"],
            checks["generation_timing"]["passed"],
        ]
    )
    save_json(ANALYSIS / "Lab6_acceptance.json", checks)

    reusable = {"stage": "Lab 6 artifacts reusable by Lab 7+", "targets": {}, "checkpoints": []}
    for name in ("two_blobs", "eight_gaussians", "four_corners", "three_blobs"):
        reusable["targets"][name] = {
            "definition": "实验程序/src/generative/distributions.py",
            "data_root": "实验数据/数据集/lab6",
            "notes": "实验数据/数据划分/lab6_targets.json",
            "generator_seeds": {"train": 601, "val": 602, "test": 603},
        }
    purposes = {
        "e1_ebm": "EBM trained on two_blobs (E1), reference for Lab 7 comparisons",
        "e2_flow_kf4": "flow selected by E2 (Kf=4) on two_blobs",
        "e3_ebm_s1": "EBM on four_corners, seed 1",
        "e3_ebm_s2": "EBM on four_corners, seed 2",
        "e3_ebm_s3": "EBM on four_corners, seed 3",
        "e3_flow_s1": "flow on four_corners, seed 1",
        "e3_flow_s2": "flow on four_corners, seed 2",
        "e3_flow_s3": "flow on four_corners, seed 3",
    }
    for tag, purpose in purposes.items():
        run_dir = runs[tag]
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        reusable["checkpoints"].append(
            {
                "tag": tag,
                "run_id": summary["run_id"],
                "model_class": summary["model_class"],
                "target": summary["target"],
                "num_parameters": summary["num_parameters"],
                "path": relative_path(run_dir / "checkpoints" / "model.pt"),
                "purpose": purpose,
            }
        )
    save_json(ANALYSIS / "Lab6_artifacts.json", reusable)
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
