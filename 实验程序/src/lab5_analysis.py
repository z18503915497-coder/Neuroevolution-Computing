# -*- coding: utf-8 -*-
"""Assemble Lab 5 counterfactual answers and the graph-quality map."""
from __future__ import annotations

import json
from pathlib import Path

from .utils import load_json, save_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT_ROOT / "实验结果/实验5/分析"


def _load(name: str) -> dict:
    return load_json(ANALYSIS / name)


def _accuracy(summary: dict, split: str = "test") -> float | None:
    return summary.get(f"final_{split}", {}).get("accuracy")


def _find_sweep_row(rows: list[dict], p: float) -> dict | None:
    for row in rows:
        if abs(float(row["p"]) - float(p)) < 1e-12:
            return row
    return None


def answer_q1(e2: dict, extras: dict) -> dict:
    mlp = [row["mlp"]["test_accuracy"] for row in e2["rows"]]
    gcn_null = [row["gcn_null"]["test_accuracy"] for row in e2["rows"]]
    gcn_graph = [row["gcn_g"]["test_accuracy"] for row in e2["rows"]]
    q1_extra = extras["Q1_gat_null"]
    return {
        "mlp_on_null_test": mlp,
        "gcn_on_null_test": gcn_null,
        "gcn_on_graph_test": gcn_graph,
        "gcn_minus_mlp_on_null": [
            (None if a is None or b is None else float(a - b)) for a, b in zip(gcn_null, mlp)
        ],
        "self_weight_formula": "1 / (d_i + 1)",
        "explanation": (
            "GCN on the null graph averages each vertex with random neighbors. "
            "The vertex itself receives weight 1/(d_i+1), so high-degree vertices "
            "are dominated by unrelated neighbors; a perceptron on the same features "
            "has no such averaging term."
        ),
        "second_model_on_null": {
            "model": q1_extra["summary"].get("model", "gat"),
            "run_id": q1_extra["run_id"],
            "test_accuracy": q1_extra["test_accuracy"],
            "gcn_null_reference": gcn_null,
        },
    }


def answer_q2(e1: dict, extras: dict) -> dict:
    base = e1["gcn"]["summary"]["data"]["base_stats"]
    q2 = extras["Q2_gcn_add"]
    stats = q2["summary"]["graph"]["stats"]
    info = q2["summary"]["graph"]["info"]
    m = float(base["num_edges"])
    k = float(info["num_edges_added"])
    h_edge = float(base["h_edge"])
    h_zero = float(base["h_random"])
    predicted = (m * h_edge + k * h_zero) / (m + k) if m + k > 0 else None
    deletion = _find_sweep_row(e1["mode_train_on_perturbed"], 0.5)
    return {
        "base_h_edge": h_edge,
        "h_random": h_zero,
        "added_edges": int(k),
        "predicted_h_edge": predicted,
        "observed_h_edge": stats["h_edge"],
        "prediction_gap": None if predicted is None else abs(float(stats["h_edge"]) - predicted),
        "gcn_added_test": q2["test_accuracy"],
        "gcn_deleted_half_test": None if deletion is None else deletion["test_accuracy"],
        "deletion_run_id": None if deletion is None else deletion["run_id"],
        "addition_run_id": q2["run_id"],
        "answer": "Both perturbations hurt; compare the two test accuracies and the h_E shift above.",
    }


def answer_q3(e1: dict) -> dict:
    base_acc = e1["gcn"]["test_accuracy"]
    eval_row = _find_sweep_row(e1["mode_eval_on_perturbed"], 0.5)
    train_row = _find_sweep_row(e1["mode_train_on_perturbed"], 0.5)
    test_count = e1["gcn"]["summary"]["data"]["mask_counts"]["test"]
    return {
        "base_test_accuracy": base_acc,
        "p05_eval_on_perturbed": eval_row,
        "p05_train_on_perturbed": train_row,
        "test_nodes": test_count,
        "isolated_test_fraction_eval": None if eval_row is None else eval_row["isolated_test"] / max(1, test_count),
        "isolated_test_fraction_train": None if train_row is None else train_row["isolated_test"] / max(1, test_count),
        "interpretation": (
            "A small drop does not prove the graph is unused: it can also mean that "
            "features are redundant or that the model relies on a few strong neighbors. "
            "Compare the drop with the null-model gap in E2 before drawing that conclusion."
        ),
    }


def answer_q4(e3: dict) -> dict:
    best = None
    for row in e3["rows"]:
        measurements = row.get("smoothing", [])
        best_probe = max(
            [item["probe_val_accuracy"] for item in measurements if item.get("probe_val_accuracy") is not None],
            default=None,
        )
        if best_probe is None:
            continue
        for item in measurements:
            similarity = item.get("S")
            probe = item.get("probe_val_accuracy")
            if similarity is not None and probe is not None and similarity >= 0.8 and probe >= best_probe - 0.01:
                candidate = {
                    "depth": row["depth"],
                    "layer": item["layer"],
                    "S": similarity,
                    "E_hat": item.get("E_hat"),
                    "probe_val_accuracy": probe,
                    "best_probe": best_probe,
                }
                if best is None or candidate["S"] > best["S"]:
                    best = candidate
                break
    return {
        "first_high_S_close_probe": best,
        "answer": (
            "High S alone only says that directions are similar. E_hat adds whether "
            "neighbouring vertices still differ after degree normalisation, and the "
            "linear probe checks whether the remaining directions are class-readable."
        ),
    }


def answer_q5(e3: dict) -> dict:
    lstar_val = e3["lstar"]
    lstar_test = e3["lstar_by_test"]
    return {
        "lstar_by_val": lstar_val["depth"],
        "lstar_by_test": lstar_test["depth"],
        "same": lstar_val["depth"] == lstar_test["depth"],
        "val_accuracy_at_val_choice": lstar_val["val_accuracy"],
        "test_accuracy_at_val_choice": lstar_val["test_accuracy"],
        "test_accuracy_at_test_choice": lstar_test["test_accuracy"],
        "answer": (
            "Test labels must not participate in any choice, including depth selection. "
            "Choosing the depth by test accuracy would leak the evaluation labels and "
            "inflate the reported result even though transductive training sees test "
            "features and edges."
        ),
    }


def build_quality_map(e1: dict, e2: dict, e3: dict, extras: dict) -> dict:
    base = e1["gcn"]
    deletion = _find_sweep_row(e1["mode_train_on_perturbed"], 0.5)
    evaluation = _find_sweep_row(e1["mode_eval_on_perturbed"], 0.5)
    q2 = extras["Q2_gcn_add"]
    rows = [
        {"condition": "perceptron (no graph)", "test_accuracy": e1["mlp"]["test_accuracy"], "run_id": e1["mlp"]["run_id"]},
        {"condition": "GCN on G", "test_accuracy": base["test_accuracy"], "run_id": base["run_id"]},
        {"condition": "GCN on G_p=0.5 (train on G_p)", "test_accuracy": None if deletion is None else deletion["test_accuracy"], "run_id": None if deletion is None else deletion["run_id"]},
        {"condition": "GCN on G_p=0.5 (train on G)", "test_accuracy": None if evaluation is None else evaluation["test_accuracy"], "run_id": base["run_id"]},
        {"condition": "GCN on degree-preserving null (seed 1)", "test_accuracy": e2["rows"][0]["gcn_null"]["test_accuracy"] if e2.get("rows") else None, "run_id": e2["rows"][0]["gcn_null"]["run_id"] if e2.get("rows") else None},
        {"condition": "GCN on Erdos-Renyi (same |E|)", "test_accuracy": e2["erdos_renyi"]["test_accuracy"], "run_id": e2["erdos_renyi"]["run_id"]},
        {"condition": f"GCN depth l* = {e3['lstar']['depth']}", "test_accuracy": e3["lstar"]["test_accuracy"], "run_id": e3["lstar"]["run_id"]},
        {"condition": f"GCN max depth Lmax = {max(row['depth'] for row in e3['rows'])}", "test_accuracy": max(e3["rows"], key=lambda row: row["depth"])["test_accuracy"], "run_id": max(e3["rows"], key=lambda row: row["depth"])["run_id"]},
        {"condition": "GCN with added random edges", "test_accuracy": q2["test_accuracy"], "run_id": q2["run_id"]},
        {"condition": f"second model on G ({e1['second']['model']})", "test_accuracy": e1["second"]["test_accuracy"], "run_id": e1["second"]["run_id"]},
    ]
    return {
        "stage": "Lab 5 graph-quality map",
        "rows": rows,
        "fixed_factors": [
            "transductive protocol",
            "Planetoid standard masks (course split file absent)",
            "width 64, dropout 0.5, Adam, up to 200 epochs",
            "hyperparameters selected by val accuracy of the same model",
            "test labels never used for any choice",
        ],
    }


def main() -> None:
    e1 = _load("E1_index.json")
    e2 = _load("E2_null_model.json")
    e3 = _load("E3_depth.json")
    extras = _load("Q_extras.json")
    answers = {
        "Q1": answer_q1(e2, extras),
        "Q2": answer_q2(e1, extras),
        "Q3": answer_q3(e1),
        "Q4": answer_q4(e3),
        "Q5": answer_q5(e3),
    }
    save_json(ANALYSIS / "Q1_Q5_answers.json", answers)
    save_json(ANALYSIS / "graph_quality_map.json", build_quality_map(e1, e2, e3, extras))
    print(json.dumps({"answers": answers, "map_rows": build_quality_map(e1, e2, e3, extras)["rows"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
