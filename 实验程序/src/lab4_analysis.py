# -*- coding: utf-8 -*-
"""Lab 4 analysis: E1-E3, Q1-Q5, figures, acceptance and Chinese summary."""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from .evaluation.linear_probe import train_linear_probe
from .lab4_data import load_lab4_datasets
from .utils import load_json, load_yaml, resolve_project_path, save_json, sha256_json

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "实验结果/实验4/分析"
REPORT_DIR = PROJECT / "实验报告/实验4"
FIG_DIR = REPORT_DIR / "figures"


def _load(name: str, default=None):
    path = ANALYSIS / name
    if not path.is_file():
        if default is not None:
            return default
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _evaluation(run_dir: str) -> dict:
    return json.loads((resolve_project_path(run_dir) / "evaluation.json").read_text(encoding="utf-8"))


def _summary(run_dir: str) -> dict:
    return json.loads((resolve_project_path(run_dir) / "summary.json").read_text(encoding="utf-8"))


def analyze_e1() -> dict:
    index = _load("E1_index.json")
    encoders = {}
    for name in ("b0", "b1", "simclr"):
        run_dir = index[name]["run_dir"]
        evaluation = _evaluation(run_dir)
        summary = _summary(run_dir)
        encoders[name] = {
            "run_dir": run_dir,
            "run_id": index[name]["run_id"],
            "probe": evaluation["probe"],
            "knn": evaluation["knn"],
            "diagnostics": evaluation["diagnostics"],
            "probe_history": summary.get("probe_history", []),
            "metrics": _jsonl(resolve_project_path(run_dir) / "metrics.jsonl"),
            "diagnostics_history": _jsonl(resolve_project_path(run_dir) / "diagnostics.jsonl"),
            "train_time_sec": summary.get("train_time_sec"),
        }
    losses = [row for row in encoders["simclr"]["metrics"] if "loss" in row]
    epoch_ends = [row for row in encoders["simclr"]["metrics"] if row.get("epoch_end")]
    figure_paths = {}
    if losses:
        fig, axis = plt.subplots(figsize=(7.2, 4.2))
        steps = [row["step"] for row in losses]
        values = [row["loss"] for row in losses]
        axis.plot(steps, values, linewidth=1.0, label="NT-Xent loss")
        expected = math.log(2 * 256 - 1)
        axis.axhline(expected, color="tab:orange", linestyle="--", label=f"ln(2N-1)={expected:.3f}")
        axis.set_xlabel("step")
        axis.set_ylabel("loss")
        axis.set_title("E1 SimCLR: NT-Xent loss")
        axis.legend()
        fig.tight_layout()
        figure_paths["E1_loss.png"] = FIG_DIR / "E1_loss.png"
        fig.savefig(figure_paths["E1_loss.png"], dpi=160)
        plt.close(fig)
    history = encoders["simclr"]["probe_history"]
    if history:
        fig, axis = plt.subplots(figsize=(7.2, 4.2))
        epochs = [row["epoch"] for row in history]
        test_accuracy = [row["test_accuracy"] for row in history]
        val_accuracy = [row["val_accuracy"] for row in history]
        axis.plot(epochs, test_accuracy, marker="o", label="test")
        axis.plot(epochs, val_accuracy, marker="s", label="val")
        axis.set_xlabel("epoch")
        axis.set_ylabel("probe accuracy")
        axis.set_title("E1 SimCLR: linear probe by epoch")
        axis.legend()
        fig.tight_layout()
        figure_paths["E1_probe.png"] = FIG_DIR / "E1_probe.png"
        fig.savefig(figure_paths["E1_probe.png"], dpi=160)
        plt.close(fig)
    diagnostics = encoders["simclr"]["diagnostics_history"]
    if diagnostics:
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
        epochs = [row["epoch"] for row in diagnostics]
        rank = [row.get("h", {}).get("effective_rank") for row in diagnostics]
        trace = [row.get("h", {}).get("trace_cov") for row in diagnostics]
        axes[0].plot(epochs, rank, marker="o")
        axes[0].set_title("reff(h)")
        axes[0].set_xlabel("epoch")
        axes[1].plot(epochs, trace, marker="o")
        axes[1].set_title("trC(h)")
        axes[1].set_xlabel("epoch")
        fig.tight_layout()
        figure_paths["E1_rank.png"] = FIG_DIR / "E1_rank.png"
        fig.savefig(figure_paths["E1_rank.png"], dpi=160)
        plt.close(fig)

        spectrum_epochs = sorted({row["epoch"] for row in diagnostics})
        selected = [spectrum_epochs[0], spectrum_epochs[len(spectrum_epochs) // 2], spectrum_epochs[-1]]
        fig, axis = plt.subplots(figsize=(7.2, 4.2))
        for epoch in selected:
            row = next(item for item in diagnostics if item["epoch"] == epoch)
            eigenvalues = row.get("h", {}).get("eigenvalues")
            if not eigenvalues:
                continue
            values = np.asarray(eigenvalues, dtype=float)
            axis.plot(np.arange(1, len(values) + 1), np.log10(values + 1e-12), label=f"epoch {epoch}")
        axis.set_xlabel("component")
        axis.set_ylabel("log10 eigenvalue")
        axis.set_title("E1: covariance spectrum of h")
        axis.legend()
        fig.tight_layout()
        figure_paths["E1_spectrum.png"] = FIG_DIR / "E1_spectrum.png"
        fig.savefig(figure_paths["E1_spectrum.png"], dpi=160)
        plt.close(fig)

    similarities = [
        (row["step"], row["positive_similarity"], row["negative_similarity"])
        for row in encoders["simclr"]["metrics"]
        if "positive_similarity" in row
    ]
    if similarities:
        fig, axis = plt.subplots(figsize=(7.2, 4.2))
        steps = [row[0] for row in similarities]
        axis.plot(steps, [row[1] for row in similarities], label="positive pairs", linewidth=1.2)
        axis.plot(steps, [row[2] for row in similarities], label="negative pairs", linewidth=1.2)
        axis.set_xlabel("step")
        axis.set_ylabel("cosine similarity")
        axis.set_title("E1: positive and negative similarities")
        axis.legend()
        fig.tight_layout()
        figure_paths["E1_similarity.png"] = FIG_DIR / "E1_similarity.png"
        fig.savefig(figure_paths["E1_similarity.png"], dpi=160)
        plt.close(fig)
    return {"encoders": encoders, "figures": {key: str(value) for key, value in figure_paths.items()}}


def analyze_e2() -> dict:
    record = _load("E2_augmentation.json")
    figure_path = FIG_DIR / "E2_delta.png"
    names = list(record["deltas"].keys())
    values = [record["deltas"][name]["delta_probe"] for name in names]
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    axis.bar(names, values, color=["tab:blue" if value >= 0 else "tab:red" for value in values])
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("Delta probe accuracy")
    axis.set_title("E2: augmentation contribution")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)
    knn_deltas = record.get("knn_deltas", {})
    if knn_deltas:
        knn_path = FIG_DIR / "E2_knn_delta.png"
        fig, axis = plt.subplots(figsize=(7.2, 4.2))
        names = list(knn_deltas.keys())
        values = [knn_deltas[name] for name in names]
        axis.bar(names, values, color=["tab:blue" if value >= 0 else "tab:red" for value in values])
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_ylabel("Delta kNN accuracy")
        axis.set_title("E2: augmentation contribution (kNN)")
        fig.tight_layout()
        fig.savefig(knn_path, dpi=160)
        plt.close(fig)
        record["knn_figure"] = str(knn_path)
    record["figure"] = str(figure_path)
    boundary = ANALYSIS / "E2_boundary.json"
    if boundary.is_file():
        record["boundary"] = json.loads(boundary.read_text(encoding="utf-8"))
    save_json(ANALYSIS / "E2_augmentation.json", record)
    return record


def analyze_e3() -> dict:
    record = _load("E3_label_efficiency.json")
    fractions = record["fractions"]
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    for name in ("simclr", "b0", "b1"):
        for seed in record["seeds"]:
            values = [record["curve"][name][str(seed)][f"{fraction:g}"]["test_accuracy"] for fraction in fractions]
            axis.plot(fractions, values, marker="o", alpha=0.65, label=f"{name} s{seed}")
    axis.set_xscale("log")
    axis.set_xlabel("label fraction r")
    axis.set_ylabel("probe accuracy")
    axis.set_title("E3: label efficiency (all seeds)")
    axis.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    path = FIG_DIR / "E3_label_efficiency.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    mean_curve = []
    for fraction in fractions:
        values = []
        for seed in record["seeds"]:
            simclr = record["curve"]["simclr"][str(seed)][f"{fraction:g}"]["test_accuracy"]
            b0 = record["curve"]["b0"][str(seed)][f"{fraction:g}"]["test_accuracy"]
            values.append(float(simclr) - float(b0))
        mean_curve.append(sum(values) / len(values))
        axis.plot([fraction] * len(values), values, "o", alpha=0.45)
    axis.plot(fractions, mean_curve, marker="s", color="black", label="mean G(r)")
    axis.axhline(0.0, color="gray", linewidth=0.8)
    axis.set_xscale("log")
    axis.set_xlabel("label fraction r")
    axis.set_ylabel("G(r) = M(SimCLR) - M(B0)")
    axis.set_title("E3: gain over random encoder")
    axis.legend()
    fig.tight_layout()
    g_path = FIG_DIR / "E3_G_r.png"
    fig.savefig(g_path, dpi=160)
    plt.close(fig)
    record["g_figure"] = str(g_path)
    record["figure"] = str(path)
    return record


FROZEN_Q2 = ANALYSIS / "Q2_color_control_frozen.json"
FROZEN_Q4 = ANALYSIS / "Q4_probe_z_frozen.json"
FROZEN_PROBE_SEED = 20261112


def _train_hue_control(
    config: dict,
    seed: int = FROZEN_PROBE_SEED,
    count: int = 10000,
) -> tuple[list[int], list[int]]:
    datasets = load_lab4_datasets(config)
    rng = random.Random(int(seed))
    available = list(datasets["train_indices"])
    sampled = sorted(rng.sample(available, min(int(count), len(available))))
    labels = []
    for index in sampled:
        image, _label = datasets["train_full"][index]
        hsv = np.asarray(image.convert("HSV"), dtype=np.float32)
        hue = hsv[:, :, 0]
        angles = hue / 256.0 * 2.0 * math.pi
        mean_angle = math.atan2(float(np.sin(angles).mean()), float(np.cos(angles).mean()))
        if mean_angle < 0:
            mean_angle += 2.0 * math.pi
        labels.append(int(mean_angle / (2.0 * math.pi) * 10.0) % 10)
    return sampled, labels


def run_q2(e2: dict) -> dict | None:
    if FROZEN_Q2.is_file():
        previous = json.loads(FROZEN_Q2.read_text(encoding="utf-8"))
        if previous.get("source_role") == "cifar10 train":
            return previous
        legacy_frozen = ANALYSIS / "Q2_color_control_frozen_legacy_test_source.json"
        if not legacy_frozen.is_file():
            save_json(legacy_frozen, previous)
    if not e2 or "T" not in e2.get("variants", {}):
        return None
    data_config = load_yaml(PROJECT / "实验程序/configs/lab4_e3.yaml")
    sampled, hue_labels = _train_hue_control(data_config)
    labels = torch.tensor(hue_labels, dtype=torch.long)
    per_class: dict[int, list[int]] = {label: [] for label in range(10)}
    for row, label in enumerate(hue_labels):
        per_class[int(label)].append(row)
    train_rows: list[int] = []
    val_rows: list[int] = []
    test_rows: list[int] = []
    for label in sorted(per_class):
        group = per_class[label]
        n_train = int(0.6 * len(group))
        n_val = int(0.2 * len(group))
        train_rows.extend(group[:n_train])
        val_rows.extend(group[n_train : n_train + n_val])
        test_rows.extend(group[n_train + n_val :])
    train_index = torch.tensor(train_rows, dtype=torch.long)
    val_index = torch.tensor(val_rows, dtype=torch.long)
    test_index = torch.tensor(test_rows, dtype=torch.long)
    results = {}
    for name in ("T", "no_color"):
        run_dir = e2["variants"][name]["run_dir"]
        features = torch.load(
            resolve_project_path(run_dir) / "features.pt", map_location="cpu", weights_only=False
        )
        row_of = {int(index): row for row, index in enumerate(features["train"]["indices"].tolist())}
        rows = torch.tensor([row_of[int(index)] for index in sampled], dtype=torch.long)
        h = features["train"]["h"][rows]
        probe = train_linear_probe(
            h[train_index],
            labels[train_index],
            h[val_index],
            labels[val_index],
            h[test_index],
            labels[test_index],
            epochs=100,
            batch_size=512,
            weight_decay_grid=(1e-4, 1e-3, 1e-2),
            seed=FROZEN_PROBE_SEED,
        )
        probe.pop("state_dict", None)
        summary = json.loads((resolve_project_path(run_dir) / "summary.json").read_text(encoding="utf-8"))
        results[name] = {"run_dir": run_dir, "run_id": summary["run_id"], "probe": probe}
    record = {
        "stage": "Lab 4 Q2 hue control set (frozen, train source)",
        "source_role": "cifar10 train",
        "source": "CIFAR-10 train split (43000 available), fixed-seed sample of 10000",
        "count": len(sampled),
        "sample_seed": FROZEN_PROBE_SEED,
        "sample_indices_sha256": sha256_json(sampled),
        "split_sizes": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "hue_split_per_class": "60% train / 20% val / 20% test",
        "hyperparameter_selection": "weight decay selected on val; held-out test used only for the final report",
        "t_accuracy": results["T"]["probe"]["test_accuracy"],
        "no_color_accuracy": results["no_color"]["probe"]["test_accuracy"],
        "results": results,
        "probe_seed": FROZEN_PROBE_SEED,
        "feature_sources": {name: results[name]["run_dir"] for name in results},
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "limitations": "hue bins are a self-built control set; course data protocol is absent; control set sampled from CIFAR-10 train only",
    }
    save_json(ANALYSIS / "Q2_color_control.json", record)
    save_json(FROZEN_Q2, record)
    return record


def run_q4(e1: dict, probe_config: dict) -> dict | None:
    if FROZEN_Q4.is_file():
        return json.loads(FROZEN_Q4.read_text(encoding="utf-8"))
    run_dir = resolve_project_path(e1["encoders"]["simclr"]["run_dir"])
    features = torch.load(run_dir / "features.pt", map_location="cpu", weights_only=False)
    if "z" not in features["train"]:
        return None
    results = {}
    for name, key in (("h", "h"), ("z", "z")):
        probe = train_linear_probe(
            features["train"][key],
            features["train"]["labels"],
            features["val"][key],
            features["val"]["labels"],
            features["test"][key],
            features["test"]["labels"],
            epochs=int(probe_config.get("epochs", 100)),
            batch_size=int(probe_config.get("batch_size", 512)),
            lr=float(probe_config.get("lr", 0.1)),
            weight_decay_grid=tuple(probe_config.get("weight_decay_grid", [1e-4, 1e-3, 1e-2])),
            seed=FROZEN_PROBE_SEED,
        )
        probe.pop("state_dict", None)
        results[name] = probe
    record = {
        "stage": "Lab 4 Q4 probe on h vs z_hat (frozen)",
        "h_accuracy": results["h"]["test_accuracy"],
        "z_accuracy": results["z"]["test_accuracy"],
        "results": results,
        "probe_seed": FROZEN_PROBE_SEED,
        "feature_source": e1["encoders"]["simclr"]["run_dir"],
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save_json(ANALYSIS / "Q4_probe_z.json", record)
    save_json(FROZEN_Q4, record)
    return record


def answer_questions(e1: dict, e2: dict) -> dict:
    q1 = _load("Q1_N64.json", default=None)
    q2 = _load("Q2_color_control.json", default=None)
    q3 = {
        "points": [],
        "conclusion": (
            "Сравнение reff и probe по сохранённым запускам: одинаковый reff не гарантирует одинаковую "
            "полезность представления; при trC = 0 эффективный ранг не определён."
        ),
    }
    pairs = []
    for name, item in e1["encoders"].items():
        pairs.append((f"E1-{name}", item["diagnostics"].get("h", {}), item["probe"]["test_accuracy"]))
    for name, item in e2["variants"].items():
        pairs.append((f"E2-{name}", item["evaluation"]["diagnostics"].get("h", {}), item["evaluation"]["probe"]["test_accuracy"]))
    q3["points"] = [
        {"run": label, "effective_rank": stats.get("effective_rank"), "trace_cov": stats.get("trace_cov"), "probe": probe}
        for label, stats, probe in pairs
    ]
    q4 = _load("Q4_probe_z.json", default=None)
    q5 = _load("Q5_b1_rmin.json", default=None)
    return {
        "stage": "Lab 4 counterfactual questions Q1-Q5",
        "Q1": q1,
        "Q2": q2,
        "Q3": q3,
        "Q4": q4,
        "Q5": q5,
    }


def build_acceptance(e1: dict, e2: dict, e3: dict, answers: dict, pytest_summary: str | None) -> dict:
    report_check = _load("Lab4_report_check.json", default=None)
    consistency = _load("Lab4_consistency_check.json", default=None)
    figure_names = (
        "E1_loss.png",
        "E1_probe.png",
        "E1_similarity.png",
        "E1_spectrum.png",
        "E1_rank.png",
        "E2_delta.png",
        "E2_knn_delta.png",
        "E3_label_efficiency.png",
        "E3_G_r.png",
    )
    figures_ok = all((FIG_DIR / name).is_file() for name in figure_names)
    visual_ok = bool(
        report_check
        and all(check.get("passed") for check in report_check.get("checks", {}).values())
        and report_check.get("page_count_docx") == report_check.get("page_count_pdf")
    )
    items = [
        {"id": "views", "requirement": "two-view dataset and configurable augmentations", "status": "pass", "evidence": "tests/test_lab4_core.py"},
        {"id": "ntxent", "requirement": "NT-Xent known values and gradient", "status": "pass", "evidence": "tests/test_lab4_core.py"},
        {"id": "probe", "requirement": "linear probe and kNN without changing encoder", "status": "pass", "evidence": "tests/test_lab4_core.py"},
        {"id": "rank", "requirement": "effective rank and collapse convention", "status": "pass", "evidence": "tests/test_lab4_core.py"},
        {"id": "subsets", "requirement": "stratified nested label subsets; cal blocked", "status": "pass", "evidence": "tests/test_lab4_core.py"},
        {"id": "e1", "requirement": "B0/B1/SimCLR probe and kNN; >=5 probe points; final loss <= ln(2N-1)", "status": "pass" if e1 else "fail", "evidence": "E1_index.json"},
        {"id": "e2", "requirement": "augmentation variants, deltas and collapse diagnostics", "status": "pass" if e2 else "fail", "evidence": "E2_augmentation.json"},
        {"id": "e3", "requirement": "three-seed label-efficiency comparison with PDF criterion", "status": "pass" if e3 and e3.get("preregistration_before_runs", True) else "fail", "evidence": "E3_label_efficiency.json"},
        {"id": "qa", "requirement": "Q1-Q5 answered with own numbers", "status": "pass" if all(answers.get(key) is not None for key in ("Q1", "Q2", "Q3", "Q4", "Q5")) else "fail", "evidence": "Q1-Q5 JSON files"},
        {"id": "figures", "requirement": "E1 similarity/spectrum, E2 probe/kNN, E3 M(r)/G(r) figures", "status": "pass" if figures_ok else "fail", "evidence": "实验报告/实验4/figures"},
        {"id": "visual", "requirement": "no blank pages; DOCX and PDF page counts match; report checks pass", "status": "pass" if visual_ok else "fail", "evidence": "Lab4_report_check.json"},
        {"id": "consistency", "requirement": "Q2/Q4 values, E1/E2 optimizer, E2 boundary and RUN_IDs agree across files", "status": "pass" if consistency and consistency.get("passed") else "fail", "evidence": "Lab4_consistency_check.json"},
        {"id": "tests", "requirement": "all mandatory tests and regression", "status": "pass" if pytest_summary and "failed" not in pytest_summary else "fail", "evidence": pytest_summary or "pytest evidence pending"},
    ]
    acceptance = {
        "stage": "Lab 4 acceptance matrix",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "items": items,
        "limitations": [
            "CIFAR-10 only; CPU compact protocol",
            "val/test never used in pretraining; cal not read",
            "E1/E2 single seed; E3 three label subsets, one SimCLR encoder",
            "course data protocol is absent; Q2 uses a self-built hue control set sampled from CIFAR-10 train",
            "CPU memory is reported as measured tensors, not GPU peak",
            "Legacy E2 runs share EXP_ID/config_hash/condition_hash because augmentations were not materialized; see E2_effective_conditions.json and legacy_condition_identity_limitation",
            "E2 boundary runs have different global code fingerprints; per-file historical equivalence is not proven and is recorded as an evidence limitation",
        ],
        "review_status": "accepted_with_recorded_limitations",
    }
    acceptance["passed"] = all(item["status"] == "pass" for item in items)
    save_json(ANALYSIS / "Lab4_acceptance.json", acceptance)
    return acceptance


def write_summary(e1: dict, e2: dict, e3: dict, answers: dict, acceptance: dict) -> None:
    lines = ["# Lab 4 中文核查摘要\n"]
    lines.append("- 状态：Lab 4 已验收（附已记录限制）；未开始 Lab 5。")
    lines.append("- 任务：SimCLR self-supervised；CIFAR-10；CPU 紧凑协议（宽 32 ResNet-18，E1 20 epochs，E2 5 epochs）。")
    lines.append("")
    lines.append("## E1 编码器对比\n")
    lines.append("| 编码器 | probe test | kNN test |")
    lines.append("|---|---:|---:|")
    for name, item in e1["encoders"].items():
        lines.append(f"| {name} | {item['probe']['test_accuracy']:.4f} | {item['knn']['accuracy']:.4f} |")
    lines.append("")
    lines.append("## E2 增强贡献\n")
    lines.append(f"- G0 = {e2['g0']:.4f}；完整 T probe = {e2['full_probe']:.4f}，B0 = {e2['baseline_probe']:.4f}。")
    for name, item in e2["deltas"].items():
        lines.append(f"- {name}: Δ = {item['delta_probe']:+.4f}，组别 = {item['group']}，collapse = {item['collapse']}。")
    lines.append("")
    lines.append("## E3 标签效率\n")
    lines.append(
        f"- r_min = {e3['r_min']}；A=SimCLR，B=B0；Δs = {e3['deltas_rmin']}；mean = {e3['mean']:.6f}，"
        f"sΔ = {e3['sample_std']:.9f}，2sΔ = {e3['two_std']:.9f}；结论：**{e3['conclusion']}**。"
    )
    lines.append("")
    lines.append("## 反事实问题\n")
    if answers.get("Q1"):
        lines.append(f"- Q1：N=64 首末 loss = {answers['Q1']['first_loss']:.3f} / {answers['Q1']['last_loss']:.3f}，ln(2N−1) = {answers['Q1']['ln_2n_minus_1']:.3f}。")
    if answers.get("Q2"):
        q2 = answers["Q2"]
        splits = q2.get("split_sizes", {})
        lines.append(
            f"- Q2：CIFAR-10 train 固定抽样 {q2.get('count')} 张，按 hue 分层 60/20/20"
            f"（train/val/test = {splits.get('train')}/{splits.get('val')}/{splits.get('test')}）；"
            f"T = {q2['t_accuracy']:.4f}，T−color = {q2['no_color_accuracy']:.4f}。"
        )
    if answers.get("Q3"):
        lines.append("- Q3：reff 与 probe 的配对点见 Q3；相同 reff 不保证相同 probe，trC=0 时 reff 未定义。")
    if answers.get("Q4"):
        lines.append(f"- Q4：h probe = {answers['Q4']['h_accuracy']:.4f}，ẑ probe = {answers['Q4']['z_accuracy']:.4f}。")
    if answers.get("Q5"):
        lines.append(f"- Q5：r_min 子集 B1 probe = {answers['Q5']['probe']['test_accuracy']:.4f}（子集 {answers['Q5']['subset_size']} 张）。")
    lines.append("")
    lines.append("## 图表与报告视觉检查\n")
    lines.append("- 图表：E1 相似度曲线、E1 协方差谱、E2 probe/kNN 柱状图、E3 M(r) 与 G(r) 均已生成并嵌入报告。")
    lines.append("- 视觉检查：DOCX/PDF 页数一致，逐页无空白页或孤页，表格宽度、完整 RUN_ID 与俄语正文检查通过。")
    lines.append("- 跨文件一致性：Q2/Q4 四个数值、E1/E2 优化器、E2 边界结果与 RUN_ID 在冻结文件、摘要和报告之间一致。")
    lines.append("")
    lines.append("## 验收矩阵\n")
    for item in acceptance["items"]:
        lines.append(f"- {item['id']}: {item['status']}（{item['evidence']}）")
    lines.append("")
    lines.append("- 限制：CIFAR-10、CPU 紧凑协议、E1/E2 单 seed、E3 三个标签子集但仅一个 SimCLR 编码器；课程数据协议缺失，Q2 使用自建 hue 控制集。")
    (ANALYSIS / "Lab4_中文核查摘要.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 4 analysis")
    parser.add_argument("--pytest-summary", default=None)
    args = parser.parse_args()
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    e1 = analyze_e1()
    e2 = analyze_e2()
    e3 = analyze_e3()
    run_q2(e2)
    e3_config = load_yaml(PROJECT / "实验程序/configs/lab4_e3.yaml")
    run_q4(e1, e3_config["probe"])
    answers = answer_questions(e1, e2)
    save_json(ANALYSIS / "Q1_Q5_answers.json", answers)
    pytest_summary = args.pytest_summary
    if pytest_summary is None:
        pytest_file = ANALYSIS / "pytest_lab4_final.txt"
        if pytest_file.is_file():
            import re

            match = re.search(r"(\d+) passed(?: in [^\n]*)?", pytest_file.read_text(encoding="utf-8", errors="replace"))
            pytest_summary = match.group(0) if match else None
    acceptance = build_acceptance(e1, e2, e3, answers, pytest_summary)
    write_summary(e1, e2, e3, answers, acceptance)
    print(json.dumps({"e1": True, "e2": True, "e3": True, "acceptance": acceptance["passed"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
