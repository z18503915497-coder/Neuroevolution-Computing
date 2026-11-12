# -*- coding: utf-8 -*-
"""Assemble Lab 5 counterfactual answers and the graph-quality map."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .graph.datasets import load_planetoid
from .graph.perturb import delete_edges
from .utils import load_json, resolve_project_path, save_json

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
            "GCN на нулевом графе усредняет вершину со случайными соседями. "
            "Собственное представление вершины получает вес 1/(d_i+1), поэтому "
            "у вершин с большой степенью вклад несвязанных соседей доминирует; "
            "у перцептрона такого усреднения нет."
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
    info = q2["summary"]["graph"]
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
        "answer": "Обе операции вредят; сравните две точности на test и сдвиг h_E выше.",
    }


def _isolated_test_at_p(e1: dict, p: float) -> int | None:
    summary = e1["gcn"]["summary"]
    data_info = summary["data"]
    seed = int(summary["seed"])
    try:
        data = load_planetoid(
            resolve_project_path(data_info["root"]), data_info["name"]
        )
    except FileNotFoundError:
        return None
    edge_index, _ = delete_edges(
        data.edge_index, float(p), seed, num_nodes=data.num_nodes, y=data.y
    )
    degree = (
        torch.bincount(edge_index[0], minlength=data.num_nodes)
        if edge_index.numel()
        else torch.zeros(data.num_nodes, dtype=torch.long)
    )
    return int(((degree == 0) & data.test_mask).sum().item())


def answer_q3(e1: dict) -> dict:
    base_acc = e1["gcn"]["test_accuracy"]
    eval_row = _find_sweep_row(e1["mode_eval_on_perturbed"], 0.5)
    train_row = _find_sweep_row(e1["mode_train_on_perturbed"], 0.5)
    test_count = e1["gcn"]["summary"]["data"]["mask_counts"]["test"]
    isolated_train = _isolated_test_at_p(e1, 0.5)
    return {
        "base_test_accuracy": base_acc,
        "p05_eval_on_perturbed": eval_row,
        "p05_train_on_perturbed": train_row,
        "test_nodes": test_count,
        "isolated_test_eval": None if eval_row is None else eval_row["isolated_test"],
        "isolated_test_train": isolated_train,
        "isolated_test_fraction_eval": None if eval_row is None else eval_row["isolated_test"] / max(1, test_count),
        "isolated_test_fraction_train": None if isolated_train is None else isolated_train / max(1, test_count),
        "interpretation": (
            "Малое падение само по себе не доказывает, что граф не используется: "
            "признаки могут быть избыточными, или модель может опираться на несколько "
            "сильных соседей. Сравните падение с разрывом в E2, прежде чем делать вывод."
        ),
    }


def answer_q4(e3: dict) -> dict:
    all_probes = [
        item["probe_val_accuracy"]
        for row in e3["rows"]
        for item in row.get("smoothing", [])
        if item.get("probe_val_accuracy") is not None
    ]
    global_best = max(all_probes) if all_probes else None
    best = None
    if global_best is not None:
        for row in e3["rows"]:
            for item in row.get("smoothing", []):
                similarity = item.get("S")
                probe = item.get("probe_val_accuracy")
                if (
                    similarity is not None
                    and probe is not None
                    and similarity >= 0.8
                    and probe >= global_best - 0.01
                ):
                    candidate = {
                        "depth": row["depth"],
                        "layer": item["layer"],
                        "S": similarity,
                        "E_hat": item.get("E_hat"),
                        "probe_val_accuracy": probe,
                        "best_probe": global_best,
                    }
                    if best is None or candidate["S"] > best["S"]:
                        best = candidate
    return {
        "first_high_S_close_probe": best,
        "global_best_probe": global_best,
        "answer": (
            "Высокая S означает только, что направления похожи. E_hat добавляет, "
            "различаются ли соседние вершины после нормировки по степеням, а линейный "
            "зонд проверяет, читаемы ли оставшиеся направления. Если ни один слой не "
            "имеет S ≥ 0.8 одновременно с зондом около глобального лучшего, значит "
            "высокая близость появляется уже после потери читаемого сигнала."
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
            "Метки test нельзя использовать ни для какого выбора, включая выбор "
            "глубины. Выбор глубины по test утёк бы метки оценки и завысил бы результат, "
            "хотя трансдуктивное обучение видит признаки и рёбра test."
        ),
    }


def build_quality_map(e1: dict, e2: dict, e3: dict, extras: dict) -> dict:
    base = e1["gcn"]
    deletion = _find_sweep_row(e1["mode_train_on_perturbed"], 0.5)
    evaluation = _find_sweep_row(e1["mode_eval_on_perturbed"], 0.5)
    q2 = extras["Q2_gcn_add"]
    rows = [
        {"condition": "перцептрон (без графа)", "test_accuracy": e1["mlp"]["test_accuracy"], "run_id": e1["mlp"]["run_id"]},
        {"condition": "GCN на G", "test_accuracy": base["test_accuracy"], "run_id": base["run_id"]},
        {"condition": "GCN на G_p=0.5 (обучение на G_p)", "test_accuracy": None if deletion is None else deletion["test_accuracy"], "run_id": None if deletion is None else deletion["run_id"]},
        {"condition": "GCN на G_p=0.5 (обучение на G)", "test_accuracy": None if evaluation is None else evaluation["test_accuracy"], "run_id": base["run_id"]},
        {"condition": "GCN на нулевом графе (seed 1)", "test_accuracy": e2["rows"][0]["gcn_null"]["test_accuracy"] if e2.get("rows") else None, "run_id": e2["rows"][0]["gcn_null"]["run_id"] if e2.get("rows") else None},
        {"condition": "GCN на Эрдёша–Реньи (|E| тот же)", "test_accuracy": e2["erdos_renyi"]["test_accuracy"], "run_id": e2["erdos_renyi"]["run_id"]},
        {"condition": f"GCN, глубина l* = {e3['lstar']['depth']}", "test_accuracy": e3["lstar"]["test_accuracy"], "run_id": e3["lstar"]["run_id"]},
        {"condition": f"GCN, максимальная глубина Lmax = {max(row['depth'] for row in e3['rows'])}", "test_accuracy": max(e3["rows"], key=lambda row: row["depth"])["test_accuracy"], "run_id": max(e3["rows"], key=lambda row: row["depth"])["run_id"]},
        {"condition": "GCN с добавленными рёбрами", "test_accuracy": q2["test_accuracy"], "run_id": q2["run_id"]},
        {"condition": f"вторая модель на G ({e1['second']['model']})", "test_accuracy": e1["second"]["test_accuracy"], "run_id": e1["second"]["run_id"]},
    ]
    return {
        "stage": "Lab 5 graph-quality map",
        "rows": rows,
        "fixed_factors": [
            "трансдуктивный протокол",
            "стандартные маски Planetoid (файл протокола курса отсутствует)",
            "ширина 64, dropout 0.5, Adam, до 200 эпох",
            "гиперпараметры выбраны по val для той же модели",
            "метки test не используются ни для какого выбора",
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
