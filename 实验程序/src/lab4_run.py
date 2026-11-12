# -*- coding: utf-8 -*-
"""Lab 4 experiment driver: E1, E2, E3 and counterfactual runs."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from .analysis.label_efficiency import assert_nested, build_label_subsets
from .engine.progress import build_plan, mark_completed
from .evaluation.linear_probe import train_linear_probe
from .lab4_data import load_lab4_datasets
from .train_lab4 import load_lab4_config
from .utils import load_json, load_yaml, resolve_project_path, save_json

PROGRAM_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PROGRAM_ROOT.parent
LOG_ROOT = PROJECT_ROOT / "实验数据/缓存/lab4_logs"
OUTPUT_ROOT = PROJECT_ROOT / "实验结果/实验4"
ANALYSIS = OUTPUT_ROOT / "分析"
E1_EPOCHS = 20
B1_EPOCHS = 5
E2_EPOCHS = 5
Q1_EPOCHS = 1
Q5_EPOCHS = 50
STEPS_PER_EPOCH = 43000 // 256

PLAN_RUNS = [
    {"name": "b0", "steps": 1, "weight": 1},
    {"name": "b1", "steps": B1_EPOCHS * STEPS_PER_EPOCH, "weight": B1_EPOCHS * 43000},
    {"name": "simclr", "steps": E1_EPOCHS * STEPS_PER_EPOCH, "weight": E1_EPOCHS * 43000 * 2},
    {"name": "e2_T", "steps": E2_EPOCHS * STEPS_PER_EPOCH, "weight": E2_EPOCHS * 43000 * 2},
    {"name": "e2_no_crop", "steps": E2_EPOCHS * STEPS_PER_EPOCH, "weight": E2_EPOCHS * 43000 * 2},
    {"name": "e2_no_color", "steps": E2_EPOCHS * STEPS_PER_EPOCH, "weight": E2_EPOCHS * 43000 * 2},
    {"name": "q1_n64", "steps": 43000 // 64, "weight": 43000},
    {"name": "q5_b1_rmin", "steps": Q5_EPOCHS, "weight": 430 * Q5_EPOCHS},
]


def _run(command: list[str], log_path: Path) -> None:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    print("[lab4] " + " ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=PROGRAM_ROOT, stdout=log, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(command)}; see {log_path}")


def _train(
    tag: str,
    *,
    config: str,
    mode: str = "simclr",
    epochs: int,
    remove_aug: list[str] | None = None,
    subset: str | None = None,
    overrides: list[str] | None = None,
    plan: str | None = None,
) -> Path:
    command = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "src.train_lab4",
        "--config",
        config,
        "--mode",
        mode,
        "--epochs",
        str(int(epochs)),
        "--tag",
        tag,
    ]
    for item in overrides or []:
        command.extend(["--set", item])
    for item in remove_aug or []:
        command.extend(["--remove-aug", item])
    if subset:
        command.extend(["--subset-indices", subset])
    if plan:
        command.extend(["--progress-plan", plan, "--progress-run", tag])
    log_path = LOG_ROOT / f"{tag}.log"
    _run(command, log_path)
    lines = [line for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip().startswith("{")]
    records = [json.loads(line) for line in lines if '"run_id"' in line and '"summary"' in line]
    if not records:
        raise RuntimeError(f"no run summary in {log_path}")
    return resolve_project_path(records[-1]["summary"]["run_dir"])


def _evaluate(tag: str, run_dir: Path) -> dict:
    command = [sys.executable, "-X", "utf8", "-m", "src.lab4_eval", "--run", str(run_dir)]
    log_path = LOG_ROOT / f"{tag}_eval.log"
    _run(command, log_path)
    return json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))


def _ensure_plan() -> str:
    path = OUTPUT_ROOT / "进度计划.json"
    if path.is_file():
        return str(path)
    info = build_plan("Lab 4", OUTPUT_ROOT, PLAN_RUNS)
    return info["path"]


def phase_e1() -> dict:
    plan = _ensure_plan()
    b1_dir = _train("b1", config="configs/lab4_e1.yaml", mode="supervised", epochs=B1_EPOCHS, plan=plan)
    mark_completed(plan, "b1")
    b0_dir = _train("b0", config="configs/lab4_e1.yaml", mode="simclr", epochs=0, plan=plan)
    mark_completed(plan, "b0")
    simclr_dir = _train("simclr", config="configs/lab4_e1.yaml", mode="simclr", epochs=E1_EPOCHS, plan=plan)
    mark_completed(plan, "simclr")
    index = {
        "stage": "Lab 4 E1 encoders",
        "b0": {"run_dir": str(b0_dir.relative_to(PROJECT_ROOT)), "run_id": json.loads((b0_dir / "summary.json").read_text(encoding="utf-8"))["run_id"]},
        "b1": {"run_dir": str(b1_dir.relative_to(PROJECT_ROOT)), "run_id": json.loads((b1_dir / "summary.json").read_text(encoding="utf-8"))["run_id"]},
        "simclr": {"run_dir": str(simclr_dir.relative_to(PROJECT_ROOT)), "run_id": json.loads((simclr_dir / "summary.json").read_text(encoding="utf-8"))["run_id"]},
    }
    for tag, run_dir in (("b0", b0_dir), ("b1", b1_dir), ("simclr", simclr_dir)):
        index[tag]["evaluation"] = _evaluate(f"e1_{tag}", run_dir)
    save_json(ANALYSIS / "E1_index.json", index)
    return index


def phase_e2() -> dict:
    e1 = load_json(ANALYSIS / "E1_index.json")
    plan = _ensure_plan()
    variants = {
        "T": [],
        "no_crop": ["random_resized_crop"],
        "no_color": ["color_jitter"],
    }
    results = {}
    for name, removed in variants.items():
        tag = f"e2_{name}"
        run_dir = _train(tag, config="configs/lab4_e2.yaml", epochs=E2_EPOCHS, remove_aug=removed, plan=plan)
        mark_completed(plan, tag)
        results[name] = {"run_dir": str(run_dir.relative_to(PROJECT_ROOT)), "evaluation": _evaluate(tag, run_dir)}
    baseline = float(e1["b0"]["evaluation"]["probe"]["test_accuracy"])
    full = float(results["T"]["evaluation"]["probe"]["test_accuracy"])
    g0 = full - baseline
    deltas = {}
    for name in ("no_crop", "no_color"):
        accuracy = float(results[name]["evaluation"]["probe"]["test_accuracy"])
        delta = full - accuracy
        diagnostics = results[name]["evaluation"].get("diagnostics", {})
        z_stats = diagnostics.get("z_hat", {})
        collapse = bool(
            z_stats.get("collapse_scale")
            or float(z_stats.get("mean_zhat_norm", 0.0)) >= 0.9
            or (z_stats.get("reff_over_d") is not None and float(z_stats["reff_over_d"]) < 0.2)
        )
        if collapse or (g0 > 0 and delta >= g0 / 2):
            group = "critical"
        elif g0 > 0 and delta <= -g0 / 2:
            group = "harmful"
        else:
            group = "indistinguishable"
        deltas[name] = {
            "delta_probe": delta,
            "accuracy": accuracy,
            "collapse": collapse,
            "group": group,
            "knn": results[name]["evaluation"]["knn"]["accuracy"],
        }
    record = {
        "stage": "Lab 4 E2 augmentation contribution",
        "g0": g0,
        "full_probe": full,
        "baseline_probe": baseline,
        "variants": results,
        "deltas": deltas,
        "knn_deltas": {
            name: float(results["T"]["evaluation"]["knn"]["accuracy"]) - float(results[name]["evaluation"]["knn"]["accuracy"])
            for name in ("no_crop", "no_color")
        },
        "note": "CPU protocol removes two operations (crop and color jitter), not all three",
    }
    save_json(ANALYSIS / "E2_augmentation.json", record)
    return record


def _rows_for_indices(features: dict, subset: list[int]) -> torch.LongTensor:
    mapping = {int(index): row for row, index in enumerate(features["indices"].tolist())}
    return torch.tensor([mapping[int(index)] for index in subset], dtype=torch.long)


def _git(*args: str) -> str:
    result = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8")
    return result.stdout.strip() if result.returncode == 0 else ""


def phase_e3() -> dict:
    config = load_lab4_config("configs/lab4_e3.yaml")
    e1 = load_json(ANALYSIS / "E1_index.json")
    datasets = load_lab4_datasets(config)
    labels = datasets["train_full"].targets
    fractions = [float(x) for x in config["profile"]["lab4_label_fractions"]]
    seeds = [int(x) for x in config["e3"]["seeds"]]
    subsets = build_label_subsets(datasets["train_indices"], labels, fractions, seeds)
    assert_nested(subsets)
    save_json(ANALYSIS / "E3_label_subsets.json", subsets)
    encoders = {
        "simclr": e1["simclr"]["run_dir"],
        "b0": e1["b0"]["run_dir"],
        "b1": e1["b1"]["run_dir"],
    }
    features = {
        name: torch.load(resolve_project_path(run_dir) / "features.pt", map_location="cpu", weights_only=False)
        for name, run_dir in encoders.items()
    }
    probe_cfg = config["probe"]
    curves = {name: {} for name in encoders}
    for name, feature in features.items():
        for seed in seeds:
            curves[name][str(seed)] = {}
            for fraction in fractions:
                subset = subsets["subsets"][seed][f"{fraction:g}"]
                rows = _rows_for_indices(feature["train"], subset)
                result = train_linear_probe(
                    feature["train"]["h"][rows],
                    feature["train"]["labels"][rows],
                    feature["val"]["h"],
                    feature["val"]["labels"],
                    feature["test"]["h"],
                    feature["test"]["labels"],
                    epochs=int(probe_cfg.get("epochs", 100)),
                    batch_size=int(probe_cfg.get("batch_size", 512)),
                    lr=float(probe_cfg.get("lr", 0.1)),
                    weight_decay_grid=tuple(probe_cfg.get("weight_decay_grid", [1e-4, 1e-3, 1e-2])),
                    seed=seed,
                )
                result.pop("state_dict", None)
                result["subset_size"] = len(subset)
                curves[name][str(seed)][f"{fraction:g}"] = result
    r_min = f"{min(fractions):g}"
    deltas = []
    for seed in seeds:
        a = float(curves["simclr"][str(seed)][r_min]["test_accuracy"])
        b = float(curves["b0"][str(seed)][r_min]["test_accuracy"])
        deltas.append(a - b)
    mean = sum(deltas) / len(deltas)
    std = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
    same_sign = all(value > 0 for value in deltas) or all(value < 0 for value in deltas)
    established = bool(same_sign and abs(mean) >= 2 * std)
    g1 = []
    for seed in seeds:
        a = float(curves["simclr"][str(seed)]["1"]["test_accuracy"])
        b = float(curves["b0"][str(seed)]["1"]["test_accuracy"])
        g1.append(a - b)
    prereg_commit = _git("log", "-1", "--format=%H", "--", "实验报告/实验4/hypothesis.md")
    prereg_time = _git("show", "-s", "--format=%cI", prereg_commit) if prereg_commit else None
    from datetime import datetime, timezone

    prereg_before = bool(
        prereg_time and datetime.fromisoformat(prereg_time.replace("Z", "+00:00")) <= datetime.now(timezone.utc)
    )
    record = {
        "stage": "Lab 4 E3 label efficiency",
        "seeds": seeds,
        "fractions": fractions,
        "r_min": float(min(fractions)),
        "curve": curves,
        "deltas_rmin": deltas,
        "mean": mean,
        "sample_std": std,
        "two_std": 2 * std,
        "same_sign": same_sign,
        "established": established,
        "conclusion": "SimCLR лучше B0 при r_min" if established else "различие не установлено",
        "deltas_r1": g1,
        "preregistration_commit": prereg_commit or None,
        "preregistration_commit_time": prereg_time or None,
        "preregistration_before_runs": prereg_before,
    }
    save_json(ANALYSIS / "E3_label_efficiency.json", record)
    return record


def phase_e2_boundary() -> dict:
    plan_path = OUTPUT_ROOT / "进度计划_E2边界.json"
    if not plan_path.is_file():
        plan = {
            "lab": "Lab 4 E2 boundary",
            "output_root": str(OUTPUT_ROOT),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "completed": [],
            "runs": [
                {"name": "e2_only_crop", "steps": E2_EPOCHS * STEPS_PER_EPOCH, "weight": E2_EPOCHS * 43000 * 2},
                {"name": "e2_none", "steps": E2_EPOCHS * STEPS_PER_EPOCH, "weight": E2_EPOCHS * 43000 * 2},
            ],
        }
        plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    only_crop_dir = _train(
        "e2_only_crop",
        config="configs/lab4_e2.yaml",
        epochs=E2_EPOCHS,
        remove_aug=["color_jitter", "blur"],
        plan=str(plan_path),
    )
    mark_completed(str(plan_path), "e2_only_crop")
    none_dir = _train(
        "e2_none",
        config="configs/lab4_e2.yaml",
        epochs=E2_EPOCHS,
        remove_aug=["random_resized_crop", "color_jitter", "blur"],
        plan=str(plan_path),
    )
    mark_completed(str(plan_path), "e2_none")
    results = {}
    for name, run_dir in (("only_crop", only_crop_dir), ("none", none_dir)):
        results[name] = {"run_dir": str(run_dir.relative_to(PROJECT_ROOT)), "evaluation": _evaluate(f"e2_{name}", run_dir)}
    record = {
        "stage": "Lab 4 E2 boundary conditions",
        "note": "PDF 9.2: keep only the most important operation, then remove all",
        "variants": results,
    }
    save_json(ANALYSIS / "E2_boundary.json", record)
    return record


def phase_q1() -> dict:
    plan = _ensure_plan()
    run_dir = _train(
        "q1_n64",
        config="configs/lab4_e1.yaml",
        epochs=Q1_EPOCHS,
        overrides=["train.batch_size=64"],
        plan=plan,
    )
    mark_completed(plan, "q1_n64")
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    losses = [row["loss"] for row in metrics if "loss" in row]
    record = {
        "stage": "Lab 4 Q1 batch-size comparison",
        "run_dir": str(run_dir.relative_to(PROJECT_ROOT)),
        "batch_size": 64,
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "ln_2n_minus_1": float(math.log(2 * 64 - 1)),
        "epochs": Q1_EPOCHS,
    }
    save_json(ANALYSIS / "Q1_N64.json", record)
    return record


def phase_q5() -> dict:
    e1 = load_json(ANALYSIS / "E1_index.json")
    config = load_lab4_config("configs/lab4_e3.yaml")
    fractions = [float(x) for x in config["profile"]["lab4_label_fractions"]]
    datasets = load_lab4_datasets(config)
    subsets = build_label_subsets(
        datasets["train_indices"],
        datasets["train_full"].targets,
        fractions,
        [1],
    )
    r_min = f"{min(fractions):g}"
    subset = subsets["subsets"][1][r_min]
    subset_path = ANALYSIS / "Q5_b1_rmin_indices.json"
    save_json(subset_path, {"indices": subset, "fraction": float(min(fractions)), "seed": 1})
    plan = _ensure_plan()
    run_dir = _train(
        "q5_b1_rmin",
        config="configs/lab4_e1.yaml",
        mode="supervised",
        epochs=Q5_EPOCHS,
        subset=str(subset_path),
        plan=plan,
    )
    mark_completed(plan, "q5_b1_rmin")
    evaluation = _evaluate("q5_b1_rmin", run_dir)
    record = {
        "stage": "Lab 4 Q5 fair B1 on r_min",
        "run_dir": str(run_dir.relative_to(PROJECT_ROOT)),
        "subset_size": len(subset),
        "probe": evaluation["probe"],
        "knn": evaluation["knn"],
    }
    save_json(ANALYSIS / "Q5_b1_rmin.json", record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 4 driver")
    parser.add_argument("phase", choices=["e1", "e2", "e2-boundary", "e3", "q1", "q5", "all"])
    args = parser.parse_args()
    if args.phase in {"e1", "all"}:
        phase_e1()
    if args.phase in {"e2", "all"}:
        phase_e2()
    if args.phase in {"e2-boundary", "all"}:
        phase_e2_boundary()
    if args.phase in {"e3", "all"}:
        phase_e3()
    if args.phase in {"q1", "all"}:
        phase_q1()
    if args.phase in {"q5", "all"}:
        phase_q5()


if __name__ == "__main__":
    main()
