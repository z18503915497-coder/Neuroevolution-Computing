# -*- coding: utf-8 -*-
"""Lab 5 experiment driver: hyperparameter grid, E1, E2, E3 and Q extras."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

from .engine.progress import build_plan, mark_completed
from .utils import load_json, load_yaml, resolve_project_path, save_json

PROGRAM_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PROGRAM_ROOT.parent
OUTPUT_ROOT = PROJECT_ROOT / "实验结果/实验5"
RUNS_ROOT = OUTPUT_ROOT / "runs"
ANALYSIS = OUTPUT_ROOT / "分析"
LOG_ROOT = PROJECT_ROOT / "实验数据/缓存/lab5_logs"
HYPOTHESIS = PROJECT_ROOT / "实验报告/实验5/hypothesis.md"
CONFIG_E1 = "configs/lab5_e1.yaml"
CONFIG_E2 = "configs/lab5_e2.yaml"
CONFIG_E3 = "configs/lab5_e3.yaml"

GRID_LRS = [0.01, 0.005]
GRID_WDS = [5e-4, 5e-3]
_DEFAULT_PROFILE = load_yaml(PROGRAM_ROOT / load_yaml(PROGRAM_ROOT / CONFIG_E3)["profile"]["path"])
PROFILE = _DEFAULT_PROFILE["profile"]
SECOND_GNN = str(PROFILE["lab5_second_gnn"])
PROFILE_DEPTHS = [int(value) for value in PROFILE["lab5_depths"]]
MODELS = ["mlp", "gcn", SECOND_GNN]
DELETE_P = [0.0, 0.1, 0.3, 0.5, 0.8, 1.0]
SEEDS = [1, 2, 3]


def _grid_name(model: str, lr: float, wd: float) -> str:
    return f"grid_{model}_lr{lr:g}_wd{wd:g}"


PLAN_RUNS = []
for _model in MODELS:
    for _lr in GRID_LRS:
        for _wd in GRID_WDS:
            PLAN_RUNS.append({"name": _grid_name(_model, _lr, _wd), "steps": 200, "weight": 200 * (2 if _model == "gat" else 1)})
PLAN_RUNS += [
    {"name": "e1_mlp", "steps": 200, "weight": 200},
    {"name": "e1_gcn", "steps": 200, "weight": 200},
    {"name": f"e1_{SECOND_GNN}", "steps": 200, "weight": 400},
]
for _p in DELETE_P:
    PLAN_RUNS.append({"name": f"e1_gcn_delete_p{_p:g}", "steps": 200, "weight": 200})
for _seed in SEEDS:
    PLAN_RUNS.append({"name": f"e2_gcn_g_s{_seed}", "steps": 200, "weight": 200})
    PLAN_RUNS.append({"name": f"e2_gcn_null_s{_seed}", "steps": 200, "weight": 200})
    PLAN_RUNS.append({"name": f"e2_mlp_s{_seed}", "steps": 200, "weight": 200})
PLAN_RUNS.append({"name": "e2_gcn_erdos_s1", "steps": 200, "weight": 200})
for _depth in PROFILE_DEPTHS:
    PLAN_RUNS.append({"name": f"e3_gcn_d{_depth}", "steps": 200, "weight": 200})
PLAN_RUNS.append({"name": "e3_gcn_residual_d16", "steps": 200, "weight": 200})
PLAN_RUNS.append({"name": f"q1_{SECOND_GNN}_null_s1", "steps": 200, "weight": 400})
PLAN_RUNS.append({"name": "q2_gcn_add_s1", "steps": 200, "weight": 200})


def _run(command: list[str], log_path: Path) -> None:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    print("[lab5] " + " ".join(command), flush=True)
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
        raise RuntimeError(f"command failed: {' '.join(command)}; see {log_path}")


def _summary_for_tag(tag: str) -> dict | None:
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


def _ensure_plan(force: bool = False) -> str:
    path = OUTPUT_ROOT / "进度计划.json"
    if path.is_file() and not force:
        return str(path)
    info = build_plan("Lab 5", OUTPUT_ROOT, PLAN_RUNS)
    return info["path"]


def _train(
    tag: str,
    *,
    config: str,
    seed: int,
    model: str,
    lr: float,
    weight_decay: float,
    depth: int = 2,
    graph_mode: str | None = None,
    delete_p: float | None = None,
    add_p: float | None = None,
    residual: bool = False,
    extra: list[str] | None = None,
    plan: str | None = None,
    force: bool = False,
) -> dict:
    existing = _summary_for_tag(tag)
    if existing is not None and not force:
        print(f"[lab5] reuse {tag} -> {existing['run_id']}", flush=True)
        if plan:
            mark_completed(plan, tag)
        return existing
    command = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "src.lab5_train",
        "--config",
        config,
        "--tag",
        tag,
        "--seed",
        str(int(seed)),
        "--model",
        model,
        "--lr",
        repr(float(lr)),
        "--weight-decay",
        repr(float(weight_decay)),
        "--depth",
        str(int(depth)),
    ]
    if graph_mode:
        command.extend(["--graph-mode", graph_mode])
    if delete_p is not None:
        command.extend(["--delete-p", repr(float(delete_p))])
    if add_p is not None:
        command.extend(["--add-p", repr(float(add_p))])
    if residual:
        command.append("--residual")
    for item in extra or []:
        command.extend(["--set", item])
    if plan:
        command.extend(["--progress-plan", plan, "--progress-run", tag])
    log_path = LOG_ROOT / f"{tag}.log"
    _run(command, log_path)
    lines = [line for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip().startswith("{")]
    records = [json.loads(line) for line in lines if '"run_id"' in line]
    if not records:
        raise RuntimeError(f"no run summary in {log_path}")
    if plan:
        mark_completed(plan, tag)
    return records[-1]["summary"]


def phase_grid(plan: str, force: bool = False) -> dict:
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in MODELS:
        for lr in GRID_LRS:
            for wd in GRID_WDS:
                tag = _grid_name(model, lr, wd)
                summary = _train(
                    tag,
                    config=CONFIG_E1,
                    seed=1,
                    model=model,
                    lr=lr,
                    weight_decay=wd,
                    extra=["graph.eval_sweep_p=[]", "train.evaluate_test=false"],
                    plan=plan,
                    force=force,
                )
                rows.append(
                    {
                        "tag": tag,
                        "model": model,
                        "lr": lr,
                        "weight_decay": wd,
                        "run_id": summary["run_id"],
                        "val_accuracy": summary["best_val_accuracy"],
                        "test_accuracy": (
                            summary["final_test"]["accuracy"]
                            if summary.get("final_test") is not None
                            else None
                        ),
                        "best_epoch": summary["best_epoch"],
                    }
                )
    selection = {}
    for model in MODELS:
        candidates = [row for row in rows if row["model"] == model]
        best = max(
            candidates,
            key=lambda row: (
                float(row["val_accuracy"] if row["val_accuracy"] is not None else -1.0),
                -float(row["weight_decay"]),
                -float(row["lr"]),
            ),
        )
        selection[model] = {
            "lr": float(best["lr"]),
            "weight_decay": float(best["weight_decay"]),
            "val_accuracy": best["val_accuracy"],
            "test_accuracy": best["test_accuracy"],
            "run_id": best["run_id"],
            "tag": best["tag"],
        }
    save_json(ANALYSIS / "grid_runs.json", {"rows": rows})
    save_json(ANALYSIS / "grid_selection.json", selection)
    return selection


def _selection() -> dict:
    path = ANALYSIS / "grid_selection.json"
    if not path.is_file():
        raise RuntimeError("grid selection is missing; run --phase grid first")
    return load_json(path)


def phase_e1(plan: str, force: bool = False) -> dict:
    selection = _selection()
    mlp = _train(
        "e1_mlp", config=CONFIG_E1, seed=1, model="mlp",
        lr=selection["mlp"]["lr"], weight_decay=selection["mlp"]["weight_decay"],
        extra=["graph.eval_sweep_p=[]"], plan=plan, force=force,
    )
    gcn = _train(
        "e1_gcn", config=CONFIG_E1, seed=1, model="gcn",
        lr=selection["gcn"]["lr"], weight_decay=selection["gcn"]["weight_decay"],
        plan=plan, force=force,
    )
    second = _train(
        f"e1_{SECOND_GNN}", config=CONFIG_E1, seed=1, model=SECOND_GNN,
        lr=selection[SECOND_GNN]["lr"], weight_decay=selection[SECOND_GNN]["weight_decay"],
        extra=["graph.eval_sweep_p=[]"], plan=plan, force=force,
    )
    delete_runs = []
    for p in DELETE_P:
        summary = _train(
            f"e1_gcn_delete_p{p:g}",
            config=CONFIG_E1,
            seed=1,
            model="gcn",
            lr=selection["gcn"]["lr"],
            weight_decay=selection["gcn"]["weight_decay"],
            graph_mode="delete",
            delete_p=p,
            extra=["graph.eval_sweep_p=[]"],
            plan=plan,
            force=force,
        )
        delete_runs.append({"p": p, "run_id": summary["run_id"], "summary": summary})
    index = {
        "stage": "Lab 5 E1 graph helps?",
        "mlp": {"run_id": mlp["run_id"], "test_accuracy": mlp["final_test"]["accuracy"], "summary": mlp},
        "gcn": {"run_id": gcn["run_id"], "test_accuracy": gcn["final_test"]["accuracy"], "summary": gcn},
        "second": {
            "model": SECOND_GNN,
            "run_id": second["run_id"],
            "test_accuracy": second["final_test"]["accuracy"],
            "summary": second,
        },
        "Gtop_gcn": _difference(gcn["final_test"]["accuracy"], mlp["final_test"]["accuracy"]),
        "Gtop_second": _difference(second["final_test"]["accuracy"], mlp["final_test"]["accuracy"]),
        "mode_eval_on_perturbed": gcn.get("eval_sweep", []),
        "mode_train_on_perturbed": [
            {
                "p": row["p"],
                "run_id": row["run_id"],
                "test_accuracy": row["summary"]["final_test"]["accuracy"],
                "best_val_accuracy": row["summary"]["best_val_accuracy"],
                "isolated_total": row["summary"]["graph"]["stats"]["num_isolated"],
                "isolated_expected": row["summary"]["graph"].get("expected_isolated"),
                "h_edge": row["summary"]["graph"]["stats"]["h_edge"],
                "num_edges": row["summary"]["graph"]["stats"]["num_edges"],
            }
            for row in delete_runs
        ],
    }
    index["mode_train_on_perturbed"].sort(key=lambda row: row["p"])
    save_json(ANALYSIS / "E1_index.json", index)
    return index


def _difference(a, b):
    if a is None or b is None:
        return None
    return float(a) - float(b)


def _check_hypothesis_committed() -> dict:
    if not HYPOTHESIS.is_file():
        raise RuntimeError(f"hypothesis.md is missing: {HYPOTHESIS}")
    status = subprocess.run(
        ["git", "status", "--porcelain", "--", str(HYPOTHESIS.relative_to(PROJECT_ROOT))],
        cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8",
    )
    if status.returncode != 0:
        raise RuntimeError("cannot read git status for hypothesis.md")
    if status.stdout.strip():
        raise RuntimeError("hypothesis.md is not committed; commit it before E2")
    log = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", str(HYPOTHESIS.relative_to(PROJECT_ROOT))],
        cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8",
    )
    if log.returncode != 0 or not log.stdout.strip():
        raise RuntimeError("hypothesis.md has no Git history; commit it before E2")
    return {"commit": log.stdout.strip(), "path": str(HYPOTHESIS.relative_to(PROJECT_ROOT))}


def phase_e2(plan: str, force: bool = False) -> dict:
    selection = _selection()
    hypothesis = _check_hypothesis_committed()
    rows = []
    for seed in SEEDS:
        gcn_g = _train(
            f"e2_gcn_g_s{seed}", config=CONFIG_E2, seed=seed, model="gcn",
            lr=selection["gcn"]["lr"], weight_decay=selection["gcn"]["weight_decay"],
            extra=["graph.eval_sweep_p=[]"], plan=plan, force=force,
        )
        gcn_null = _train(
            f"e2_gcn_null_s{seed}", config=CONFIG_E2, seed=seed, model="gcn",
            lr=selection["gcn"]["lr"], weight_decay=selection["gcn"]["weight_decay"],
            graph_mode="null", extra=["graph.eval_sweep_p=[]"], plan=plan, force=force,
        )
        mlp = _train(
            f"e2_mlp_s{seed}", config=CONFIG_E2, seed=seed, model="mlp",
            lr=selection["mlp"]["lr"], weight_decay=selection["mlp"]["weight_decay"],
            extra=["graph.eval_sweep_p=[]"], plan=plan, force=force,
        )
        rows.append(
            {
                "seed": seed,
                "gcn_g": {"run_id": gcn_g["run_id"], "test_accuracy": gcn_g["final_test"]["accuracy"], "val_accuracy": gcn_g["best_val_accuracy"]},
                "gcn_null": {"run_id": gcn_null["run_id"], "test_accuracy": gcn_null["final_test"]["accuracy"], "val_accuracy": gcn_null["best_val_accuracy"]},
                "mlp": {"run_id": mlp["run_id"], "test_accuracy": mlp["final_test"]["accuracy"], "val_accuracy": mlp["best_val_accuracy"]},
                "null_stats": gcn_null["graph"]["stats"],
                "null_info": gcn_null["graph"],
                "delta": _difference(gcn_g["final_test"]["accuracy"], gcn_null["final_test"]["accuracy"]),
            }
        )
    deltas = [row["delta"] for row in rows if row["delta"] is not None]
    mean_delta = float(statistics.mean(deltas)) if deltas else None
    std_delta = float(statistics.stdev(deltas)) if len(deltas) > 1 else None
    same_sign = bool(deltas) and (all(value > 0 for value in deltas) or all(value < 0 for value in deltas))
    established = bool(
        same_sign and mean_delta is not None and std_delta is not None and abs(mean_delta) >= 2.0 * std_delta
    )
    erdos = _train(
        "e2_gcn_erdos_s1", config=CONFIG_E2, seed=1, model="gcn",
        lr=selection["gcn"]["lr"], weight_decay=selection["gcn"]["weight_decay"],
        graph_mode="erdos_renyi", extra=["graph.eval_sweep_p=[]"], plan=plan, force=force,
    )
    hdeg_check = []
    for row in rows:
        stats = row["null_stats"]
        gap = None
        if stats.get("h_edge") is not None and stats.get("h_degree"):
            gap = abs(stats["h_edge"] - stats["h_degree"]) / abs(stats["h_degree"])
        hdeg_check.append({"seed": row["seed"], "h_edge": stats.get("h_edge"), "h_degree": stats.get("h_degree"), "relative_gap": gap})
    result = {
        "stage": "Lab 5 E2 degree-preserving null model",
        "hypothesis": hypothesis,
        "rows": rows,
        "deltas": deltas,
        "mean_delta": mean_delta,
        "std_delta": std_delta,
        "same_sign": same_sign,
        "established": established,
        "criterion": "all three deltas same sign and |mean| >= 2 * sample std",
        "hdeg_check": hdeg_check,
        "hdeg_check_passed": all(row["relative_gap"] is not None and row["relative_gap"] <= 0.2 for row in hdeg_check),
        "erdos_renyi": {
            "run_id": erdos["run_id"],
            "test_accuracy": erdos["final_test"]["accuracy"],
            "stats": erdos["graph"]["stats"],
            "info": erdos["graph"],
        },
    }
    save_json(ANALYSIS / "E2_null_model.json", result)
    return result


def _classify_cause(row: dict, lstar: dict, gi_margin: float = 0.5) -> str:
    if row.get("depth") == lstar.get("depth"):
        return "reference_lstar"
    rho = row.get("median_rho_T")
    gi = row.get("median_GI")
    gi_star = lstar.get("median_GI")
    energy = row.get("smoothing_last_energy")
    energy_star = lstar.get("smoothing_last_energy")
    probe = row.get("probe_last")
    probe_star = lstar.get("probe_last")
    if rho is not None and rho >= 0.9:
        return "not_trained"
    # GI depends on layer role, so the reference depth itself can have GI > 1.
    # A depth is called gradient-limited only when its GI exceeds GI(l*) by
    # 0.5 dex; this avoids classifying l* as gradient attenuation.
    if gi is not None and gi_star is not None and gi >= float(gi_star) + gi_margin:
        return "gradient_attenuation"
    if rho is not None and rho <= 0.5 and energy is not None and energy_star is not None and energy >= energy_star:
        return "overfitting"
    if (
        rho is not None
        and rho <= 0.5
        and energy is not None
        and energy_star is not None
        and energy < energy_star
        and probe is not None
        and probe_star is not None
        and probe < probe_star
    ):
        return "oversmoothing"
    return "mixed"


def phase_e3(plan: str, force: bool = False) -> dict:
    selection = _selection()
    rows = []
    for depth in PROFILE_DEPTHS:
        summary = _train(
            f"e3_gcn_d{depth}", config=CONFIG_E3, seed=1, model="gcn", depth=depth,
            lr=selection["gcn"]["lr"], weight_decay=selection["gcn"]["weight_decay"],
            extra=["graph.eval_sweep_p=[]"], plan=plan, force=force,
        )
        rows.append(_e3_row(summary))
    residual = _train(
        "e3_gcn_residual_d16", config=CONFIG_E3, seed=1, model="gcn", depth=16,
        lr=selection["gcn"]["lr"], weight_decay=selection["gcn"]["weight_decay"],
        residual=True, extra=["graph.eval_sweep_p=[]"], plan=plan, force=force,
    )
    lstar = max(rows, key=lambda row: row["val_accuracy"] if row["val_accuracy"] is not None else -1)
    e2_path = ANALYSIS / "E2_null_model.json"
    s_m = None
    if e2_path.is_file():
        e2 = load_json(e2_path)
        vals = [row["gcn_g"]["val_accuracy"] for row in e2["rows"] if row["gcn_g"]["val_accuracy"] is not None]
        if len(vals) > 1:
            s_m = float(statistics.stdev(vals))
    for row in rows:
        row["drop"] = float(lstar["val_accuracy"] - row["val_accuracy"]) if lstar["val_accuracy"] is not None and row["val_accuracy"] is not None else None
        row["noticeable"] = bool(row["drop"] is not None and s_m is not None and row["drop"] > 2.0 * s_m)
        row["cause"] = _classify_cause(row, lstar)
        row["cause_is_heuristic"] = True
    by_depth = {int(row["depth"]): row for row in rows}
    depth2 = by_depth.get(2)
    depth4 = by_depth.get(4)
    depth4_vs_depth2 = None
    if depth2 is not None and depth4 is not None:
        depth4_vs_depth2 = {
            "depth2_test_accuracy": depth2.get("test_accuracy"),
            "depth4_test_accuracy": depth4.get("test_accuracy"),
            "absolute_difference": (
                abs(float(depth4["test_accuracy"]) - float(depth2["test_accuracy"]))
                if depth4.get("test_accuracy") is not None and depth2.get("test_accuracy") is not None
                else None
            ),
            "note": (
                "Depth-4 test accuracy is very close to depth-2; the noticeable "
                "drop is measured on val, not test."
            ),
        }
    last_layer_s = [
        {"depth": int(row["depth"]), "S": row.get("smoothing_last_S"), "probe": row.get("probe_last")}
        for row in rows
    ]
    s_values = [item["S"] for item in last_layer_s if item["S"] is not None]
    last_s_monotone = all(
        s_values[index] <= s_values[index + 1] + 1e-12 for index in range(len(s_values) - 1)
    ) if len(s_values) > 1 else None
    result = {
        "stage": "Lab 5 E3 depth and oversmoothing",
        "rows": rows,
        "lstar": lstar,
        "lstar_by_test": max(rows, key=lambda row: row["test_accuracy"] if row["test_accuracy"] is not None else -1),
        "sm_e2_val_std": s_m,
        "noticeable_threshold": None if s_m is None else 2.0 * s_m,
        "residual_d16": _e3_row(residual),
        "gi_margin": 0.5,
        "gi_threshold_note": (
            "Analysis convention: GI is called large only when it exceeds GI(l*) "
            "by 0.5 dex; an absolute threshold would classify l* itself because "
            "GI depends on layer role. The PDF does not fix a numeric threshold, "
            "and this is not a preregistered main criterion."
        ),
        "cause_interpretation": {
            "status": "heuristic_diagnostic",
            "causal_claim": False,
            "inputs": ["rho_T", "GI", "E_hat", "linear_probe_val_accuracy"],
            "note": (
                "The named cause is a heuristic diagnosis from the listed "
                "diagnostics, not a causal proof. Other mechanisms are not excluded."
            ),
        },
        "depth4_vs_depth2_test": depth4_vs_depth2,
        "last_layer_S": last_layer_s,
        "last_layer_S_monotone_increasing": last_s_monotone,
        "limitations": [
            "Depth 4 and depth 8 are called oversmoothing only as a heuristic diagnosis from E_hat, probe and rho_T; this is not a causal identification.",
            "Depth 4 test accuracy is very close to depth 2; the noticeable drop is a val-based rule.",
            "Last-layer S is not monotone across depths, so a single S trend cannot establish oversmoothing.",
            "GI +0.5 dex is an analysis convention, not a PDF fixed number or the preregistered main criterion.",
        ],
    }
    save_json(ANALYSIS / "E3_depth.json", result)
    return result


def _e3_row(summary: dict) -> dict:
    smoothing = summary.get("smoothing", [])
    last = smoothing[-1] if smoothing else {}
    best_probe = max(
        [row["probe_val_accuracy"] for row in smoothing if row.get("probe_val_accuracy") is not None],
        default=None,
    )
    return {
        "depth": summary["depth"],
        "run_id": summary["run_id"],
        "train_accuracy": summary["final_train"]["accuracy"],
        "val_accuracy": summary["final_val"]["accuracy"],
        "test_accuracy": summary["final_test"]["accuracy"],
        "best_epoch": summary["best_epoch"],
        "median_rho_T": summary.get("median_rho_T"),
        "median_GI": summary.get("median_GI"),
        "smoothing_last_energy": last.get("E_hat"),
        "smoothing_last_S": last.get("S"),
        "probe_last": last.get("probe_val_accuracy"),
        "probe_best": best_probe,
        "smoothing": smoothing,
        "smoothing_untrained": summary.get("smoothing_untrained", []),
        "summary_path": summary.get("run_dir"),
    }


def phase_extras(plan: str, force: bool = False) -> dict:
    selection = _selection()
    q1 = _train(
        f"q1_{SECOND_GNN}_null_s1", config=CONFIG_E2, seed=1, model=SECOND_GNN,
        lr=selection[SECOND_GNN]["lr"], weight_decay=selection[SECOND_GNN]["weight_decay"],
        graph_mode="null", extra=["graph.eval_sweep_p=[]"], plan=plan, force=force,
    )
    q2 = _train(
        "q2_gcn_add_s1", config=CONFIG_E2, seed=1, model="gcn",
        lr=selection["gcn"]["lr"], weight_decay=selection["gcn"]["weight_decay"],
        graph_mode="add", add_p=0.5, extra=["graph.eval_sweep_p=[]"], plan=plan, force=force,
    )
    result = {
        "Q1_gat_null": {"run_id": q1["run_id"], "test_accuracy": q1["final_test"]["accuracy"], "summary": q1},
        "Q2_gcn_add": {"run_id": q2["run_id"], "test_accuracy": q2["final_test"]["accuracy"], "summary": q2},
    }
    save_json(ANALYSIS / "Q_extras.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lab 5 experiments")
    parser.add_argument("--phase", required=True, choices=["grid", "e1", "e2", "e3", "extras", "all"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--rebuild-plan", action="store_true")
    args = parser.parse_args()
    plan = _ensure_plan(force=args.rebuild_plan)
    if args.phase in ("grid", "all"):
        phase_grid(plan, force=args.force)
    if args.phase in ("e1", "all"):
        phase_e1(plan, force=args.force)
    if args.phase in ("e2", "all"):
        phase_e2(plan, force=args.force)
    if args.phase in ("e3", "all"):
        phase_e3(plan, force=args.force)
    if args.phase in ("extras", "all"):
        phase_extras(plan, force=args.force)


if __name__ == "__main__":
    main()
