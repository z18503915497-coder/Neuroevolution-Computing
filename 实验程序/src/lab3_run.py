# -*- coding: utf-8 -*-
"""Lab 3 experiment driver: LR selection, E1, E2 and E3 extra seeds."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

from .data.synthetic_sequence import prepare_dataset
from .lab3_common import dataset_dir, load_lab3_config
from .utils import load_json, load_yaml, save_json

PROGRAM_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PROGRAM_ROOT.parent
LOG_ROOT = PROJECT_ROOT / "实验数据/缓存/lab3_logs"
OUTPUT_ROOT = "实验结果/实验3"
ANALYSIS = PROJECT_ROOT / OUTPUT_ROOT / "分析"
LR_GRID = [0.0003, 0.001, 0.003]
MODES = ["none", "learned", "sinusoidal", "rope"]
STEP_LEVELS = [2000, 4000, 8000]
STEPS_THRESHOLD = 0.20


def _run_training(tag: str, overrides: list[str], config: str = "configs/lab3_e1.yaml") -> dict:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = LOG_ROOT / f"{tag}.log"
    command = [sys.executable, "-X", "utf8", "-m", "src.train_lab3", "--config", config]
    for item in overrides:
        if item.startswith("--"):
            command.append(item)
        else:
            command.extend(["--set", item])
    print(f"[lab3] start {tag}", flush=True)
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=PROGRAM_ROOT, stdout=log, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"training failed: {tag}, see {log_path}")
    lines = [line for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip().startswith("{")]
    records = []
    for line in lines:
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "run_id" in item and "summary" in item:
            records.append(item)
    if not records:
        raise RuntimeError(f"no run record in {log_path}")
    output = records[-1]
    output["elapsed_sec"] = time.time() - started
    print(f"[lab3] done {tag} in {output['elapsed_sec']:.0f}s -> {output['run_id']}", flush=True)
    return output


def _run_eval(tag: str, run_dir: str, lengths: list[int], *, diagnostics: bool = False, out: str | None = None) -> dict:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = LOG_ROOT / f"{tag}_eval.log"
    command = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "src.lab3_eval",
        "--run",
        run_dir,
        "--batch-size",
        "32",
        "--lengths",
        *[str(x) for x in lengths],
    ]
    if diagnostics:
        command.extend(["--diagnostics", "--diagnostic-count", "64", "--diagnostic-batch-size", "8"])
    if out is not None:
        command.extend(["--out", out])
    print(f"[lab3] eval {tag}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=PROGRAM_ROOT, stdout=log, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"evaluation failed: {tag}, see {log_path}")
    return {"tag": tag, "run_dir": run_dir, "log": str(log_path)}


def _collect_runs(experiment_name: str) -> list[dict]:
    root = PROJECT_ROOT / OUTPUT_ROOT
    runs = []
    for run_dir in sorted(root.iterdir()):
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("kind") != "lab3_train":
            continue
        config = load_yaml(run_dir / "config.resolved.yaml")
        if config["experiment"]["name"] != experiment_name:
            continue
        summary["_dir"] = run_dir
        summary["_config"] = config
        runs.append(summary)
    return runs


def phase_data(force: bool = False) -> dict:
    config = load_lab3_config("configs/lab3_e1.yaml")
    out_dir = dataset_dir(config)
    manifest_path = out_dir / "dataset_manifest.json"
    if manifest_path.is_file() and not force:
        print(f"[lab3] dataset exists: {manifest_path}", flush=True)
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = prepare_dataset(
        out_dir,
        task=str(config["lab3"]["task"]),
        train_max=int(config["lab3"]["train_max"]),
        base_seed=int(config["profile"]["base_seed"]),
        train_seeds=[1, 2, 3],
        save_train=False,
        train_per_length=128,
        val_count=512,
        cal_count=256,
        test_count=512,
        test_lengths=[int(x) for x in config["lab3"]["test_lengths"]],
    )
    print(json.dumps({"dataset": str(out_dir), "files": sorted(manifest["files"])}, ensure_ascii=False, indent=2), flush=True)
    return manifest


def phase_lr() -> dict:
    candidates = []
    selected_lr = None
    for lr in LR_GRID:
        try:
            record = _run_training(
                f"lr_sinusoidal_{lr:g}",
                [
                    "experiment.name=lab3_lr_selection",
                    "experiment.seed=1",
                    "model.position_mode=sinusoidal",
                    f"optimizer.lr={lr:g}",
                    "train.steps=2000",
                    f"experiment.output_root={OUTPUT_ROOT}",
                ],
            )
        except Exception as error:  # noqa: BLE001
            candidates.append({"lr": float(lr), "status": "failed", "error": str(error)})
            continue
        summary = record["summary"]
        candidates.append(
            {
                "lr": float(lr),
                "run_id": summary["run_id"],
                "run_dir": summary["run_dir"],
                "status": summary["status"],
                "final_val_accuracy": summary["final_val_accuracy"],
                "final_val_loss": summary["final_val_loss"],
                "train_time_sec": summary["train_time_sec"],
                "git": summary["git"],
            }
        )
    eligible = [
        item
        for item in candidates
        if item["status"] == "completed"
        and math.isfinite(float(item["final_val_accuracy"]))
        and math.isfinite(float(item["final_val_loss"]))
    ]
    if not eligible:
        raise RuntimeError(f"all LR candidates failed or are non-finite: {candidates}")
    best = sorted(eligible, key=lambda item: (-item["final_val_accuracy"], item["final_val_loss"], item["lr"]))[0]
    selected_lr = float(best["lr"])
    record = {
        "stage": "Lab 3 LR selection on sinusoidal encoding (val at L0, lengths > L0 not used)",
        "rule": "highest final val accuracy; ties -> lower val loss; then smaller LR",
        "grid": LR_GRID,
        "candidates": candidates,
        "selected": {"lr": selected_lr, "run_id": best["run_id"], "final_val_accuracy": best["final_val_accuracy"]},
    }
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    save_json(ANALYSIS / "LR_selection.json", record)
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
    return record


def _latest_by_mode(runs: list[dict]) -> dict[str, dict]:
    latest = {}
    for run in runs:
        mode = str(run["position_mode"])
        if mode not in latest or run["_dir"].stat().st_mtime > latest[mode]["_dir"].stat().st_mtime:
            latest[mode] = run
    return latest


def phase_e1() -> dict:
    lr_record = load_json(ANALYSIS / "LR_selection.json")
    lr = float(lr_record["selected"]["lr"])
    current = {}
    selection = []
    final_steps = STEP_LEVELS[0]
    for level_index, steps in enumerate(STEP_LEVELS):
        for mode in MODES:
            if steps == STEP_LEVELS[0]:
                record = _run_training(
                    f"e1_{mode}_{steps}",
                    [
                        "experiment.name=lab3_e1_position",
                        "experiment.seed=1",
                        f"model.position_mode={mode}",
                        f"optimizer.lr={lr:g}",
                        f"train.steps={steps}",
                        f"experiment.output_root={OUTPUT_ROOT}",
                    ],
                )
            else:
                previous = current[mode]
                record = _run_training(
                    f"e1_{mode}_{steps}",
                    [
                        "experiment.name=lab3_e1_position",
                        "experiment.seed=1",
                        f"model.position_mode={mode}",
                        f"optimizer.lr={lr:g}",
                        f"train.steps={steps}",
                        f"experiment.output_root={OUTPUT_ROOT}",
                        f"--resume-from={previous['summary']['run_dir']}",
                    ],
                )
            current[mode] = record
        summaries = {mode: current[mode]["summary"] for mode in MODES}
        none_accuracy = float(summaries["none"]["final_val_accuracy"])
        code_accuracies = {mode: float(summaries[mode]["final_val_accuracy"]) for mode in MODES if mode != "none"}
        best_mode = max(code_accuracies, key=code_accuracies.get)
        gap = code_accuracies[best_mode] - none_accuracy
        selection.append(
            {
                "steps": steps,
                "val_at_L0": {mode: float(summaries[mode]["final_val_accuracy"]) for mode in MODES},
                "none": none_accuracy,
                "best_code": best_mode,
                "best_code_accuracy": code_accuracies[best_mode],
                "gap": gap,
                "threshold": STEPS_THRESHOLD,
                "gap_reached": gap >= STEPS_THRESHOLD,
                "runs": {mode: {"run_id": summaries[mode]["run_id"], "run_dir": summaries[mode]["run_dir"]} for mode in MODES},
            }
        )
        final_steps = steps
        if gap >= STEPS_THRESHOLD:
            break
    record = {
        "stage": "Lab 3 E1 step-count selection",
        "threshold": STEPS_THRESHOLD,
        "step_levels": STEP_LEVELS,
        "final_steps": final_steps,
        "selection": selection,
        "final_runs": {mode: {"run_id": current[mode]["summary"]["run_id"], "run_dir": current[mode]["summary"]["run_dir"]} for mode in MODES},
        "note": "all four position modes use the same step count and the same seed 1",
    }
    save_json(ANALYSIS / "E1_step_selection.json", record)
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
    return record


def phase_eval_e1(diagnostics: bool = True) -> dict:
    step_record = load_json(ANALYSIS / "E1_step_selection.json")
    lengths = [256, 512, 1024, 2048]
    evaluations = {}
    for mode, info in step_record["final_runs"].items():
        _run_eval(f"e1_{mode}", info["run_dir"], lengths, diagnostics=False)
        evaluations[mode] = info
    best_mode = None
    best_accuracy = -1.0
    for mode, info in step_record["final_runs"].items():
        eval_path = PROJECT_ROOT / info["run_dir"] / "evaluation.json"
        if not eval_path.is_file():
            continue
        evaluation = json.loads(eval_path.read_text(encoding="utf-8"))
        row = evaluation["metrics"].get(str(evaluation["train_max"]))
        if row and row.get("status") == "evaluated" and row["accuracy"] > best_accuracy:
            best_accuracy = row["accuracy"]
            best_mode = mode
    if diagnostics and best_mode is not None:
        run_dir = step_record["final_runs"][best_mode]["run_dir"]
        _run_eval(
            f"e1_{best_mode}_diagnostics",
            run_dir,
            [256, 512],
            diagnostics=True,
            out=str(PROJECT_ROOT / run_dir / "evaluation_diagnostics.json"),
        )
    save_json(ANALYSIS / "E1_eval_index.json", {"evaluations": evaluations, "diagnostic_mode": best_mode})
    return {"evaluations": evaluations, "diagnostic_mode": best_mode}


def phase_e2() -> None:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = LOG_ROOT / "e2_profile.log"
    command = [sys.executable, "-X", "utf8", "-m", "src.lab3_profile", "--config", "configs/lab3_e2.yaml"]
    print("[lab3] start e2 profile", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=PROGRAM_ROOT, stdout=log, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"E2 profiling failed, see {log_path}")
    print(f"[lab3] E2 done, log {log_path}", flush=True)


def phase_e3_extra() -> dict:
    e1 = load_json(ANALYSIS / "E1_step_selection.json")
    lr_record = load_json(ANALYSIS / "LR_selection.json")
    e3_config = load_yaml(PROGRAM_ROOT / "configs/lab3_e3.yaml")
    main_length = e3_config["lab3"].get("main_length")
    position_a = e3_config["lab3"].get("position_a")
    position_b = e3_config["lab3"].get("position_b")
    if main_length is None or position_a is None or position_b is None:
        raise SystemExit("E3 config is not frozen: main_length/position_a/position_b must be set")
    steps = int(e1["final_steps"])
    lr = float(lr_record["selected"]["lr"])
    runs = {"seed1": {}, "seed2": {}, "seed3": {}}
    for position in (position_a, position_b):
        if position not in e1["final_runs"]:
            raise SystemExit(f"position {position} has no E1 run")
        runs["seed1"][position] = e1["final_runs"][position]
    for seed in (2, 3):
        for position in (position_a, position_b):
            record = _run_training(
                f"e3_{position}_s{seed}",
                [
                    "experiment.name=lab3_e3_main_comparison",
                    f"experiment.seed={seed}",
                    f"model.position_mode={position}",
                    f"optimizer.lr={lr:g}",
                    f"train.steps={steps}",
                    f"experiment.output_root={OUTPUT_ROOT}",
                ],
                config="configs/lab3_e3.yaml",
            )
            runs[f"seed{seed}"][position] = {"run_id": record["summary"]["run_id"], "run_dir": record["summary"]["run_dir"]}
    record = {
        "stage": "Lab 3 E3 three-seed runs",
        "main_length": int(main_length),
        "position_a": position_a,
        "position_b": position_b,
        "steps": steps,
        "lr": lr,
        "runs": runs,
    }
    save_json(ANALYSIS / "E3_runs.json", record)
    for seed in (2, 3):
        for position in (position_a, position_b):
            _run_eval(f"e3_{position}_s{seed}", runs[f"seed{seed}"][position]["run_dir"], [int(main_length)], diagnostics=False)
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 3 experiment driver")
    parser.add_argument("phase", choices=["data", "lr", "e1", "eval-e1", "e2", "e3-extra", "all-pre-e3"])
    parser.add_argument("--force-data", action="store_true")
    args = parser.parse_args()
    if args.phase == "data":
        phase_data(force=args.force_data)
    elif args.phase == "lr":
        phase_lr()
    elif args.phase == "e1":
        phase_e1()
    elif args.phase == "eval-e1":
        phase_eval_e1()
    elif args.phase == "e2":
        phase_e2()
    elif args.phase == "e3-extra":
        phase_e3_extra()
    elif args.phase == "all-pre-e3":
        phase_data(force=args.force_data)
        phase_lr()
        phase_e1()
        phase_eval_e1()
        phase_e2()


if __name__ == "__main__":
    main()
