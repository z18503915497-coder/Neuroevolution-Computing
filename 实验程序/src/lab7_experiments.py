# -*- coding: utf-8 -*-
"""Lab 7 experiment driver: prepare, E1, E2, freeze E3, E3, diagnostics."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .engine.progress import ProgressTracker, build_plan, mark_completed
from .lab7_analysis import (
    data_from_config,
    e1_analysis,
    e2_analysis,
    e3_analysis,
    load_run,
    schedule_from_config,
    target_from_config,
)
from .utils import load_json, load_yaml, resolve_project_path, save_json, save_yaml

PROGRAM_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PROGRAM_ROOT.parent
OUTPUT_ROOT = PROJECT_ROOT / "实验结果/实验7"
RUNS_ROOT = OUTPUT_ROOT / "runs"
ANALYSIS = OUTPUT_ROOT / "分析"
LOG_ROOT = PROJECT_ROOT / "实验数据/缓存/lab7_logs"
DATA_NOTES = PROJECT_ROOT / "实验数据/数据划分/lab7_targets.json"
CONFIG_E1 = "configs/lab7_e1.yaml"
CONFIG_E2 = "configs/lab7_e2.yaml"
CONFIG_E3 = "configs/lab7_e3.yaml"
SEEDS = [1, 2, 3]
TRAIN_STEPS = 20000

PROFILE = load_yaml(PROGRAM_ROOT / load_yaml(PROGRAM_ROOT / CONFIG_E1)["profile"]["path"])["profile"]
PROFILE_T_BETA = PROFILE["lab7_T_beta"]
PROFILE_MODES = PROFILE["lab7_modes"]
PROFILE_RARE = PROFILE["lab7_rare_weight"]

PLAN_RUNS = [
    {"name": "e1_linear", "steps": TRAIN_STEPS, "weight": 600},
    {"name": "e1_cosine", "steps": TRAIN_STEPS, "weight": 600},
    {"name": "e1_analysis", "steps": 1, "weight": 120},
    {"name": "e2_analysis", "steps": 1, "weight": 600},
]
for _schedule in ("cosine", "linear"):
    for _seed in SEEDS:
        PLAN_RUNS.append({"name": f"e3_{_schedule}_s{_seed}", "steps": TRAIN_STEPS, "weight": 600})
PLAN_RUNS += [
    {"name": "e3_analysis", "steps": 1, "weight": 120},
    {"name": "diagnostics", "steps": 1, "weight": 300},
    {"name": "q1_T5000", "steps": TRAIN_STEPS, "weight": 600},
    {"name": "q1_analysis", "steps": 1, "weight": 300},
]


def ensure_plan(force: bool = False) -> str:
    path = OUTPUT_ROOT / "进度计划.json"
    if path.is_file() and not force:
        return str(path)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    return build_plan("Lab 7", OUTPUT_ROOT, PLAN_RUNS)["path"]


def summary_for_tag(tag: str) -> dict | None:
    matches = []
    for path in RUNS_ROOT.glob("*/summary.json"):
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if summary.get("tag") == tag:
            matches.append((path.stat().st_mtime, summary))
    return max(matches, key=lambda item: item[0])[1] if matches else None


def _run(command: list[str], log_path: Path) -> None:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    print("[lab7] " + " ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command, cwd=PROGRAM_ROOT, stdout=log, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8",
        )
    if result.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise RuntimeError(f"command failed with exit code {result.returncode}: {' '.join(command)}\n{tail}")


def train(tag: str, *, config: str, seed: int, schedule: str, steps: int | None = None,
          T: int | None = None, plan: str | None = None, force: bool = False) -> dict:
    existing = summary_for_tag(tag)
    if existing is not None and not force:
        print(f"[lab7] reuse {tag} -> {existing['run_id']}", flush=True)
        if plan:
            mark_completed(plan, tag)
        return existing
    command = [sys.executable, "-X", "utf8", "-m", "src.train_lab7", "--config", config,
               "--tag", tag, "--seed", str(int(seed)), "--schedule", schedule]
    if steps is not None:
        command.extend(["--steps", str(int(steps))])
    if T is not None:
        command.extend(["--T", str(int(T))])
    if plan:
        command.extend(["--progress-plan", plan, "--progress-run", tag])
    log_path = LOG_ROOT / f"{tag}.log"
    _run(command, log_path)
    lines = [line for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
             if line.strip().startswith("{")]
    records = [json.loads(line) for line in lines if '"run_id"' in line]
    if not records:
        raise RuntimeError(f"no run summary in {log_path}")
    if plan:
        mark_completed(plan, tag)
    return records[-1]["summary"]


def _analysis_tracker(plan: str, name: str) -> ProgressTracker:
    return ProgressTracker(plan, name, min_interval_sec=5.0)


def phase_prepare() -> dict:
    plan = ensure_plan(force=True)
    config = load_yaml(PROGRAM_ROOT / CONFIG_E1)
    from .data.gmm2d import GMM2DTarget, load_or_create_datasets
    from .diagnostics.density_metrics import median_bandwidth

    payload = {"profile": {"T_beta": PROFILE_T_BETA, "modes": PROFILE_MODES, "rare_weight": PROFILE_RARE},
               "targets": {}}
    for name, M, rho, rare in (("profile", PROFILE_MODES[0], PROFILE_MODES[1], PROFILE_RARE),
                               ("reduced_rare_2x", PROFILE_MODES[0], PROFILE_MODES[1], PROFILE_RARE / 2.0),
                               ("reduced_rare_4x", PROFILE_MODES[0], PROFILE_MODES[1], PROFILE_RARE / 4.0)):
        target = GMM2DTarget(num_modes=int(M), rho=float(rho), rare_weight=float(rare))
        data = load_or_create_datasets(target, resolve_project_path("实验数据/数据集/lab7"))
        bandwidth = median_bandwidth(data["splits"]["train"], 2000, 1729)
        payload["targets"][name] = {
            "num_modes": int(M), "rho": float(rho), "rare_weight": float(rare),
            "centers": target.centers.tolist(), "weights": target.weights.tolist(),
            "standardizer": data["standardizer"].to_dict(),
            "bandwidth": bandwidth["h"], "bandwidth_seed": bandwidth["selection_seed"],
            "generator_seeds": data["meta"]["generator_seeds"],
            "sha256": data["meta"]["sha256"],
            "data_fingerprint": data["meta"]["data_fingerprint"],
        }
    save_json(DATA_NOTES, payload)
    save_json(ANALYSIS / "prepare.json", {"plan": plan, "data_notes": str(DATA_NOTES)})
    return {"plan": plan, "data_notes": str(DATA_NOTES), "profile": payload["profile"]}


def phase_e1(plan: str | None = None) -> dict:
    plan = plan or ensure_plan()
    linear = train("e1_linear", config=CONFIG_E1, seed=1, schedule="linear", plan=plan)
    cosine = train("e1_cosine", config=CONFIG_E1, seed=1, schedule="cosine", plan=plan)
    tracker = _analysis_tracker(plan, "e1_analysis")
    try:
        result = e1_analysis(resolve_project_path(linear["run_dir"]),
                             resolve_project_path(cosine["run_dir"]), ANALYSIS)
        tracker.finish()
    except Exception as error:  # noqa: BLE001
        tracker.fail(str(error))
        raise
    mark_completed(plan, "e1_analysis")
    return result


def phase_e2(plan: str | None = None) -> dict:
    plan = plan or ensure_plan()
    linear = summary_for_tag("e1_linear")
    if linear is None:
        raise RuntimeError("e1_linear run not found")
    tracker = _analysis_tracker(plan, "e2_analysis")
    try:
        result = e2_analysis(resolve_project_path(linear["run_dir"]), ANALYSIS)
        tracker.finish()
    except Exception as error:  # noqa: BLE001
        tracker.fail(str(error))
        raise
    mark_completed(plan, "e2_analysis")
    return result


def phase_freeze_e3() -> dict:
    e1 = load_json(ANALYSIS / "E1_summary.json")
    e2 = load_json(ANALYSIS / "E2_summary.json")
    config = load_yaml(PROGRAM_ROOT / CONFIG_E3)
    config["lab7"]["e3_A"] = "cosine"
    config["lab7"]["e3_B"] = "linear"
    config["lab7"]["e2_selected_K"] = int(e2["selected_K"]) if e2["selected_K"] else None
    save_yaml(PROGRAM_ROOT / CONFIG_E3, config)
    result = {
        "A": "cosine", "B": "linear", "metric": "Dmode",
        "target": {"M": PROFILE_MODES[0], "rho": PROFILE_MODES[1], "rare_weight": PROFILE_RARE},
        "T": int(PROFILE_T_BETA[0]), "beta_min": float(PROFILE_T_BETA[1]), "beta_max": float(PROFILE_T_BETA[2]),
        "training_steps": TRAIN_STEPS, "seeds": SEEDS,
        "sigma_mode": "beta_tilde", "sampler": "DDPM", "K": int(PROFILE_T_BETA[0]),
        "eta": None,
        "selected_K_from_E2": e2["selected_K"],
        "e1_run_ids": [row["run_id"] for row in e1["rows"]],
        "frozen_config": CONFIG_E3,
    }
    save_json(ANALYSIS / "E3_freeze.json", result)
    return result


def phase_e3(plan: str | None = None) -> dict:
    plan = plan or ensure_plan()
    run_dirs = {"cosine": {}, "linear": {}}
    for schedule in ("cosine", "linear"):
        for seed in SEEDS:
            summary = train(f"e3_{schedule}_s{seed}", config=CONFIG_E3, seed=seed,
                            schedule=schedule, plan=plan)
            run_dirs[schedule][seed] = resolve_project_path(summary["run_dir"])
    tracker = _analysis_tracker(plan, "e3_analysis")
    try:
        result = e3_analysis(run_dirs, ANALYSIS)
        tracker.finish()
    except Exception as error:  # noqa: BLE001
        tracker.fail(str(error))
        raise
    mark_completed(plan, "e3_analysis")
    return result


def phase_replot() -> dict:
    from .lab7_analysis import _plot_e1, _plot_e2, _plot_e3
    from .lab7_diagnostics import _plot as plot_diagnostics
    from .diffusion.schedules import make_schedule

    e1 = load_json(ANALYSIS / "E1_summary.json")
    schedules = {
        row["schedule"]: make_schedule(
            row["schedule"], row["T"], row["beta_min"], row["beta_max"]
        )
        for row in e1["rows"]
    }
    _plot_e1(e1, schedules, {}, ANALYSIS)
    _plot_e2(load_json(ANALYSIS / "E2_summary.json"), ANALYSIS)
    _plot_e3(load_json(ANALYSIS / "E3_comparison.json"), ANALYSIS)
    plot_diagnostics(load_json(ANALYSIS / "Lab7_diagnostics.json")["results"], ANALYSIS)
    return {"replot": ["E1", "E2", "E3", "diagnostics"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 7 experiment driver")
    parser.add_argument("phase", choices=["prepare", "e1", "e2", "freeze-e3", "e3", "diagnostics", "counterfactuals", "replot", "plan-status"])
    args = parser.parse_args()
    if args.phase == "prepare":
        result = phase_prepare()
    elif args.phase == "e1":
        result = phase_e1()
    elif args.phase == "e2":
        result = phase_e2()
    elif args.phase == "freeze-e3":
        result = phase_freeze_e3()
    elif args.phase == "e3":
        result = phase_e3()
    elif args.phase == "diagnostics":
        from .lab7_diagnostics import phase_diagnostics
        result = phase_diagnostics()
    elif args.phase == "counterfactuals":
        from .lab7_counterfactuals import phase_counterfactuals
        result = phase_counterfactuals()
    elif args.phase == "replot":
        result = phase_replot()
    else:
        result = load_json(ensure_plan())
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
