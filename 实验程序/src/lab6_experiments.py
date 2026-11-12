# -*- coding: utf-8 -*-
"""Lab 6 experiment driver: prepare, E1, E2, freeze E3, E3, counterfactuals."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .engine.progress import ProgressTracker, build_plan, mark_completed
from .lab6_analysis import (
    counterfactual_answers,
    e1_analysis,
    e2_analysis,
    e3_analysis,
    replot_e1_from_saved,
    replot_e2_from_saved,
)
from .train_lab6 import build_flow, load_lab6_config
from .utils import load_json, load_yaml, resolve_project_path, save_json, save_yaml

PROGRAM_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PROGRAM_ROOT.parent
OUTPUT_ROOT = PROJECT_ROOT / "实验结果/实验6"
RUNS_ROOT = OUTPUT_ROOT / "runs"
ANALYSIS = OUTPUT_ROOT / "分析"
LOG_ROOT = PROJECT_ROOT / "实验数据/缓存/lab6_logs"
DATA_NOTES = PROJECT_ROOT / "实验数据/数据划分/lab6_targets.json"
CONFIG_E1 = "configs/lab6_e1.yaml"
CONFIG_E2 = "configs/lab6_e2.yaml"
CONFIG_E3 = "configs/lab6_e3.yaml"

PROFILE = load_yaml(PROGRAM_ROOT / load_yaml(PROGRAM_ROOT / CONFIG_E3)["profile"]["path"])["profile"]
PROFILE_TARGET = str(PROFILE["lab6_target"])
PROFILE_ETAS = [float(value) for value in PROFILE["lab6_eta"]]
PROFILE_SCALE = float(PROFILE["lab6_scale"])
E2_DEPTHS = [2, 4, 8, 16]
SEEDS = [1, 2, 3]

PLAN_RUNS = [
    {"name": "e1_ebm", "steps": 5000, "weight": 170},
    {"name": "e1_analysis", "steps": 2050000, "weight": 95},
    {"name": "e2_flow_kf2", "steps": 5000, "weight": 15},
    {"name": "e2_flow_kf4", "steps": 5000, "weight": 25},
    {"name": "e2_flow_kf8", "steps": 5000, "weight": 45},
    {"name": "e2_flow_kf16", "steps": 5000, "weight": 90},
    {"name": "e2_analysis", "steps": 1, "weight": 20},
    {"name": "e3_ebm_s1", "steps": 5000, "weight": 170},
    {"name": "e3_ebm_s2", "steps": 5000, "weight": 170},
    {"name": "e3_ebm_s3", "steps": 5000, "weight": 170},
    {"name": "e3_flow_s1", "steps": 5000, "weight": 45},
    {"name": "e3_flow_s2", "steps": 5000, "weight": 45},
    {"name": "e3_flow_s3", "steps": 5000, "weight": 45},
    {"name": "e3_analysis", "steps": 1, "weight": 30},
]


def ensure_plan(force: bool = False) -> str:
    path = OUTPUT_ROOT / "进度计划.json"
    if path.is_file() and not force:
        return str(path)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    return build_plan("Lab 6", OUTPUT_ROOT, PLAN_RUNS)["path"]


def summary_for_tag(tag: str) -> dict | None:
    matches = []
    for path in RUNS_ROOT.glob("*/summary.json"):
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if summary.get("tag") == tag:
            matches.append((path.stat().st_mtime, summary))
    if not matches:
        return None
    return max(matches, key=lambda item: item[0])[1]


def _run(command: list[str], log_path: Path) -> None:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    print("[lab6] " + " ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command,
            cwd=PROGRAM_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        )
    if result.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise RuntimeError(
            f"command failed with exit code {result.returncode}: {' '.join(command)}\n{tail}"
        )


def train(
    tag: str,
    *,
    config: str,
    seed: int,
    target: str | None = None,
    model: str | None = None,
    eta: float | None = None,
    kf: int | None = None,
    width: int | None = None,
    plan: str | None = None,
    force: bool = False,
) -> dict:
    existing = summary_for_tag(tag)
    if existing is not None and not force:
        print(f"[lab6] reuse {tag} -> {existing['run_id']}", flush=True)
        if plan:
            mark_completed(plan, tag)
        return existing
    command = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "src.train_lab6",
        "--config",
        config,
        "--tag",
        tag,
        "--seed",
        str(int(seed)),
    ]
    if target:
        command.extend(["--target", target])
    if model:
        command.extend(["--model", model])
    if eta is not None:
        command.extend(["--eta", repr(float(eta))])
    if kf is not None:
        command.extend(["--kf", str(int(kf))])
    if width is not None:
        command.extend(["--width", str(int(width))])
    if plan:
        command.extend(["--progress-plan", plan, "--progress-run", tag])
    log_path = LOG_ROOT / f"{tag}.log"
    _run(command, log_path)
    lines = [
        line
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip().startswith("{")
    ]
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
    from .lab6_analysis import _data_for_config

    config = load_lab6_config(CONFIG_E1)
    data = _data_for_config(config)
    payload = {
        "targets": {},
        "bandwidth_seed": int(config["lab6"]["bandwidth_seed"]),
        "bandwidth_points": int(config["lab6"]["bandwidth_points"]),
    }
    for name in ("two_blobs", "eight_gaussians", "four_corners", "three_blobs"):
        from .lab6_analysis import _data_for_config as _data

        entry = _data(config, name)
        meta = entry["datasets"]["meta"]
        payload["targets"][name] = {
            "num_modes": int(entry["datasets"]["target"].num_modes),
            "centers": meta["centers"],
            "sigma": meta["sigma"],
            "generator_seeds": meta["generator_seeds"],
            "counts": meta["counts"],
            "sha256": meta["sha256"],
            "data_fingerprint": meta["data_fingerprint"],
            "bandwidth": entry["bandwidth"]["h"],
            "bandwidth_seed": entry["bandwidth"]["selection_seed"],
        }
    save_json(DATA_NOTES, payload)
    result = {
        "plan": plan,
        "profile_target": PROFILE_TARGET,
        "profile_etas": PROFILE_ETAS,
        "profile_scale": PROFILE_SCALE,
        "data_notes": str(DATA_NOTES),
    }
    save_json(ANALYSIS / "prepare.json", result)
    return result


def phase_e1(plan: str | None = None) -> dict:
    plan = plan or ensure_plan()
    summary = train("e1_ebm", config=CONFIG_E1, seed=1, target="two_blobs", plan=plan)
    run_dir = resolve_project_path(summary["run_dir"])
    tracker = _analysis_tracker(plan, "e1_analysis")
    try:
        result = e1_analysis(run_dir, ANALYSIS, progress=tracker)
        tracker.finish()
    except Exception as error:  # noqa: BLE001
        tracker.fail(str(error))
        raise
    mark_completed(plan, "e1_analysis")
    return result


def phase_e2(plan: str | None = None) -> dict:
    plan = plan or ensure_plan()
    run_dirs = {}
    for kf in E2_DEPTHS:
        summary = train(
            f"e2_flow_kf{kf}",
            config=CONFIG_E2,
            seed=1,
            target="two_blobs",
            model="flow",
            kf=kf,
            plan=plan,
        )
        run_dirs[kf] = resolve_project_path(summary["run_dir"])
    tracker = _analysis_tracker(plan, "e2_analysis")
    try:
        result = e2_analysis(run_dirs, ANALYSIS)
        tracker.finish()
    except Exception as error:  # noqa: BLE001
        tracker.fail(str(error))
        raise
    mark_completed(plan, "e2_analysis")
    return result


def _flow_parameter_count(kf: int, width: int = 64, hidden_layers: int = 2) -> int:
    per_layer = 0
    for _ in range(2):  # s-net and t-net
        last = 1
        for _ in range(int(hidden_layers)):
            per_layer += last * width + width
            last = width
        per_layer += last * 1 + 1
    return per_layer * int(kf)


def _energy_width_for(flow_params: int, hidden_layers: int = 3, input_dim: int = 2) -> int:
    best = None
    for width in range(16, 512):
        params = input_dim * width + width
        params += (int(hidden_layers) - 1) * (width * width + width)
        params += width + 1
        deviation = abs(params / float(flow_params) - 1.0)
        if deviation <= 0.20 and (best is None or deviation < best[0]):
            best = (deviation, width, params)
    if best is None:
        raise RuntimeError("no EBM width matched the flow parameter count within 20%")
    return int(best[1])


def phase_freeze_e3() -> dict:
    e1 = load_json(ANALYSIS / "E1_summary.json")
    e2 = load_json(ANALYSIS / "E2_summary.json")
    eta = float(e1["regimes"]["working"])
    kf = int(e2["selected_kf"])
    flow_params = _flow_parameter_count(kf, width=int(load_yaml(PROGRAM_ROOT / CONFIG_E2)["lab6"]["flow_width"]))
    width = _energy_width_for(flow_params)
    config = load_yaml(PROGRAM_ROOT / CONFIG_E3)
    config["lab6"]["eta"] = eta
    config["lab6"]["flow_kf"] = kf
    config["lab6"]["energy_width"] = width
    config["model"]["width"] = width
    save_yaml(PROGRAM_ROOT / CONFIG_E3, config)
    result = {
        "selected_eta_from_E1": eta,
        "e1_run_id": e1["run_id"],
        "selected_kf_from_E2": kf,
        "e2_run_ids": [row["run_id"] for row in e2["rows"]],
        "flow_parameters": flow_params,
        "energy_width": width,
        "energy_parameters": _energy_parameters(width),
        "parameter_ratio": _energy_parameters(width) / float(flow_params),
        "target": PROFILE_TARGET,
        "scale_limit": PROFILE_SCALE,
        "seeds": SEEDS,
        "frozen_config": CONFIG_E3,
    }
    save_json(ANALYSIS / "E3_freeze.json", result)
    return result


def _energy_parameters(width: int, hidden_layers: int = 3, input_dim: int = 2) -> int:
    params = input_dim * width + width
    params += (int(hidden_layers) - 1) * (width * width + width)
    params += width + 1
    return int(params)


def phase_e3(plan: str | None = None) -> dict:
    plan = plan or ensure_plan()
    freeze = load_json(ANALYSIS / "E3_freeze.json")
    ebm_runs = {}
    flow_runs = {}
    for seed in SEEDS:
        summary = train(
            f"e3_ebm_s{seed}",
            config=CONFIG_E3,
            seed=seed,
            target=PROFILE_TARGET,
            model="ebm",
            eta=float(freeze["selected_eta_from_E1"]),
            width=int(freeze["energy_width"]),
            plan=plan,
        )
        ebm_runs[seed] = resolve_project_path(summary["run_dir"])
        summary = train(
            f"e3_flow_s{seed}",
            config=CONFIG_E3,
            seed=seed,
            target=PROFILE_TARGET,
            model="flow",
            kf=int(freeze["selected_kf_from_E2"]),
            plan=plan,
        )
        flow_runs[seed] = resolve_project_path(summary["run_dir"])
    tracker = _analysis_tracker(plan, "e3_analysis")
    try:
        result = e3_analysis(ebm_runs, flow_runs, ANALYSIS)
        tracker.finish()
    except Exception as error:  # noqa: BLE001
        tracker.fail(str(error))
        raise
    mark_completed(plan, "e3_analysis")
    return result


def phase_counterfactuals() -> dict:
    e1 = load_json(ANALYSIS / "E1_summary.json")
    e2 = load_json(ANALYSIS / "E2_summary.json")
    e3 = load_json(ANALYSIS / "E3_comparison.json")
    result = counterfactual_answers(e1, e2, e3)
    save_json(ANALYSIS / "Q1_Q5_answers.json", result)
    return result


def phase_replot() -> dict:
    summary = summary_for_tag("e1_ebm")
    if summary is None:
        raise RuntimeError("e1_ebm run not found")
    run_dir = resolve_project_path(summary["run_dir"])
    replot_e1_from_saved(run_dir, ANALYSIS)
    replot_e2_from_saved(ANALYSIS)
    return {"replot": ["E1_energy_density_maps", "E1_metrics_vs_eta", "E1_variance_vs_eta", "E2_depth_summary"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 6 experiment driver")
    parser.add_argument(
        "phase",
        choices=[
            "prepare",
            "e1",
            "e2",
            "freeze-e3",
            "e3",
            "counterfactuals",
            "replot",
            "plan-status",
        ],
    )
    parser.add_argument("--force-plan", action="store_true")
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
    elif args.phase == "counterfactuals":
        result = phase_counterfactuals()
    elif args.phase == "replot":
        result = phase_replot()
    else:
        path = ensure_plan(force=args.force_plan)
        result = load_json(path)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
