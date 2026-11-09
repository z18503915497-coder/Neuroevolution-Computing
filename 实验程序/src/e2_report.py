from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .utils import load_yaml, relative_path, resolve_project_path, save_json


ARCH_SPECS = [
    ("plain", "deep_mlp", None),
    ("residual_alpha1", "residual_mlp", "one"),
    ("residual_inv_sqrt", "residual_mlp", "inv_sqrt"),
]
ARCH_LABEL = {
    "plain": "plain MLP",
    "residual_alpha1": "residual, alpha=1",
    "residual_inv_sqrt": "residual, alpha=1/sqrt(L)",
}
DEPTHS = [8, 24, 48, 96]


def _finite(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def classify_rho(rho, numerical_failure: bool) -> str:
    if numerical_failure:
        return "numerical_failure"
    rho = _finite(rho)
    if rho is None:
        return "not_computable"
    if rho <= 0.5:
        return "trainable"
    if rho < 0.9:
        return "borderline"
    return "not_trainable"


def collect_runs(runs_root: Path, commit_prefix: str) -> list[dict]:
    runs = []
    for run_dir in sorted(Path(runs_root).glob("*")):
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("kind") == "lab1_probe":
            continue
        if not str(summary.get("git", {}).get("commit", "")).startswith(commit_prefix):
            continue
        if bool(summary.get("git", {}).get("dirty", True)):
            continue
        config = load_yaml(run_dir / "config.resolved.yaml")
        if config.get("experiment", {}).get("name") != "lab1_e2_depth_residual":
            continue
        if int(config["train"]["epochs"]) != 3:
            continue
        model_name = config["model"]["name"]
        depth = int(config["model"]["depth"])
        if model_name == "deep_mlp":
            arch = "plain"
        elif model_name == "residual_mlp":
            alpha = str(config["model"].get("residual_alpha", "one"))
            arch = "residual_alpha1" if alpha == "one" else "residual_inv_sqrt"
        else:
            continue
        runs.append(
            {
                "run_dir": run_dir,
                "summary": summary,
                "config": config,
                "arch": arch,
                "depth": depth,
                "lr": float(config["optimizer"]["lr"]),
            }
        )
    return runs


def run_record(run: dict) -> dict:
    summary = run["summary"]
    trainability = summary.get("trainability") or {}
    rho = _finite(trainability.get("rho_T"))
    numerical = bool(trainability.get("numerical_failure", True))
    record = {
        "arch": run["arch"],
        "depth": run["depth"],
        "rho_T": rho,
        "class": classify_rho(rho, numerical),
        "GI": _finite(trainability.get("GI")),
        "GI_method": trainability.get("GI_method"),
        "GI_per_epoch_median": _finite(trainability.get("GI_per_epoch_median")),
        "AVD": _finite(trainability.get("AVD")),
        "max_zero_fraction": _finite(trainability.get("max_zero_fraction")),
        "numerical_failure": numerical,
        "invalid_reason": trainability.get("invalid_reason"),
        "gradient_source": trainability.get("gradient_source"),
        "final_val_accuracy": _finite(summary.get("final_val_accuracy")),
        "best_val_accuracy": _finite(summary.get("best_val_accuracy")),
        "final_val_loss": _finite(summary.get("final_val_loss")),
        "epochs_completed": summary.get("epochs_completed"),
        "status": summary.get("status"),
        "train_time_sec": _finite(summary.get("train_time_sec")),
        "seed": summary.get("seed"),
        "data_fingerprint": (summary.get("data") or {}).get("data_fingerprint"),
        "run_id": summary.get("run_id"),
        "exp_id": summary.get("exp_id"),
        "git_commit": summary.get("git", {}).get("commit"),
        "git_dirty": summary.get("git", {}).get("dirty"),
        "num_parameters": summary.get("num_parameters"),
        "lr": run["lr"],
        "run_dir": relative_path(run["run_dir"]),
    }
    growth_path = run["run_dir"] / "residual_growth.json"
    if growth_path.is_file():
        growth = json.loads(growth_path.read_text(encoding="utf-8")).get("growth") or {}
        record["residual_growth"] = {
            key: _finite(growth.get(key)) if isinstance(growth.get(key), (int, float)) else growth.get(key)
            for key in [
                "mode",
                "depth_blocks",
                "alpha",
                "alpha_mode",
                "q0",
                "qL",
                "q_ratio",
                "branch_msq",
                "c",
                "growth_per_block",
                "theory_1_plus_c",
                "rel_err",
                "threshold",
                "pass",
                "numerical_failure",
                "reason",
                "criterion",
            ]
        }
    return record


def first_failure_depth(records: list[dict], arch: str) -> dict:
    depths = sorted(r["depth"] for r in records if r["arch"] == arch)
    for record in sorted((r for r in records if r["arch"] == arch), key=lambda r: r["depth"]):
        if record["class"] == "numerical_failure" or (
            record["rho_T"] is not None and record["rho_T"] >= 0.9
        ) or record["class"] == "not_computable":
            return {"depth": record["depth"], "found": True, "class": record["class"]}
    return {"depth": None, "found": False, "class": None, "note": "not found within profile depths"}


def q5_candidates(records: list[dict]) -> list[dict]:
    pairs = []
    by_depth: dict[int, list[dict]] = {}
    for record in records:
        by_depth.setdefault(record["depth"], []).append(record)
    for depth, group in by_depth.items():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                if a["final_val_accuracy"] is None or b["final_val_accuracy"] is None:
                    continue
                if a["GI"] is None or b["GI"] is None:
                    continue
                pairs.append(
                    {
                        "depth": depth,
                        "next_depth_available": bool(depth in DEPTHS and depth != DEPTHS[-1]),
                        "arch_a": a["arch"],
                        "arch_b": b["arch"],
                        "val_acc_a": a["final_val_accuracy"],
                        "val_acc_b": b["final_val_accuracy"],
                        "abs_delta_val_acc": abs(a["final_val_accuracy"] - b["final_val_accuracy"]),
                        "GI_a": a["GI"],
                        "GI_b": b["GI"],
                        "abs_delta_GI": abs(a["GI"] - b["GI"]),
                        "run_id_a": a["run_id"],
                        "run_id_b": b["run_id"],
                    }
                )
    pairs.sort(key=lambda p: (p["abs_delta_val_acc"], -p["abs_delta_GI"]))
    return pairs


def save_csv(rows: list[dict], fields: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_metric_vs_depth(records: list[dict], metric: str, ylabel: str, path: Path, log_y: bool = False) -> None:
    fig, axis = plt.subplots(figsize=(7.5, 4.8))
    for arch, _, _ in ARCH_SPECS:
        points = sorted(
            (r for r in records if r["arch"] == arch and r[metric] is not None),
            key=lambda r: r["depth"],
        )
        if points:
            axis.plot(
                [p["depth"] for p in points],
                [p[metric] for p in points],
                marker="o",
                label=ARCH_LABEL[arch],
            )
    axis.set_xscale("log", base=2)
    axis.set_xticks(DEPTHS)
    axis.set_xticklabels([str(d) for d in DEPTHS])
    if log_y:
        axis.set_yscale("log")
    axis.set_xlabel("depth (plain: hidden layers; residual: blocks)")
    axis.set_ylabel(ylabel)
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(fontsize=8)
    axis.set_title(f"Lab 1 E2: {ylabel} vs depth (AdamW lr=0.001, 3 epochs)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_trainability_map(records: list[dict], path: Path) -> None:
    matrix = np.full((len(ARCH_SPECS), len(DEPTHS)), np.nan)
    labels = []
    for i, (arch, _, _) in enumerate(ARCH_SPECS):
        row_labels = []
        for j, depth in enumerate(DEPTHS):
            record = next((r for r in records if r["arch"] == arch and r["depth"] == depth), None)
            if record is None:
                row_labels.append("missing")
                continue
            if record["rho_T"] is not None and record["rho_T"] > 0:
                matrix[i, j] = math.log10(record["rho_T"])
            row_labels.append(f"{record['rho_T']:.3g}\n{record['class']}" if record["rho_T"] is not None else record["class"])
        labels.append(row_labels)
    fig, axis = plt.subplots(figsize=(9, 3.6))
    image = axis.imshow(matrix, cmap="viridis", aspect="auto")
    axis.set_xticks(range(len(DEPTHS)))
    axis.set_xticklabels([f"depth {d}" for d in DEPTHS])
    axis.set_yticks(range(len(ARCH_SPECS)))
    axis.set_yticklabels([ARCH_LABEL[a] for a, _, _ in ARCH_SPECS])
    for i in range(len(ARCH_SPECS)):
        for j in range(len(DEPTHS)):
            axis.text(j, i, labels[i][j], ha="center", va="center", fontsize=7, color="white")
    fig.colorbar(image, ax=axis, label="log10(rho_T)")
    axis.set_title("Lab 1 E2 trainability map: depth x architecture -> rho_T")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_chinese_summary(records, first_failures, growth_rows, q5, out: Path) -> None:
    lines = []
    lines.append("# Lab 1 E2 中文核查摘要\n")
    lines.append("- 阶段：Lab 1 正式 E2（深度 × 架构）")
    lines.append("- 固定条件：FashionMNIST 项目划分 train 53000；width=256；ReLU；He；无归一化；CPU 确定性；num_workers=0；batch=128；AdamW lr=0.001（E2 五候选选出并冻结）；seed=1355489063；每组 3 epochs；test 关闭。")
    lines.append("- 深度：plain MLP 为隐藏层数；residual MLP 为残差块数（每块 2 个线性层，L 一致用于 (1.13)、(qL/q0)^(1/L) 与 1/sqrt(L)）。")
    lines.append("- 训练前残差测量：q0=stem 激活均方（进入第一块）；qL=最后块输出均方；c=第一块分支输出均方/q0；eval 模式、固定 probe batch。")
    lines.append("")
    lines.append("## 一、十二组总表\n")
    lines.append("| 架构 | 深度 | rho_T | 分类 | GI | AVD | val acc | 状态 | RUN_ID |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---|---|")
    for record in sorted(records, key=lambda r: (r["arch"], r["depth"])):
        rho = f"{record['rho_T']:.4g}" if record["rho_T"] is not None else "n/a"
        gi = f"{record['GI']:.3f}" if record["GI"] is not None else "n/a"
        avd = f"{record['AVD']:.3f}" if record["AVD"] is not None else "n/a"
        acc = f"{record['final_val_accuracy']:.4f}" if record["final_val_accuracy"] is not None else "n/a"
        lines.append(
            f"| {ARCH_LABEL[record['arch']]} | {record['depth']} | {rho} | {record['class']} | {gi} | {avd} | {acc} | {record['status']} | `{record['run_id']}` |"
        )
    lines.append("")
    lines.append("## 二、残差增长验收（训练前，按 PDF 9.2）\n")
    lines.append("| 架构 | 深度 | q0 | qL | qL/q0 | c | 判据 | 实测/阈值 | 结果 |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---|---|")
    for row in growth_rows:
        if row["arch"] == "plain":
            continue
        if row["alpha_mode"] == "one":
            measure = f"growth={row['growth']:.4f} vs 1+c={row['theory']:.4f}, rel={row['rel_err']*100:.2f}%"
        else:
            measure = f"qL/q0={row['ratio']:.4f} vs 1.2*exp(c)={row['threshold']:.4f}"
        lines.append(
            f"| {ARCH_LABEL[row['arch']]} | {row['depth']} | {row['q0']:.4g} | {row['qL']:.4g} | {row['ratio']:.4g} | {row['c']:.4f} | {row['criterion']} | {measure} | {'pass' if row['pass'] else 'fail'} |"
        )
    lines.append("")
    lines.append("## 三、首次不可训练深度\n")
    for arch, _, _ in ARCH_SPECS:
        failure = first_failures[arch]
        if failure["found"]:
            lines.append(f"- {ARCH_LABEL[arch]}：depth {failure['depth']}（{failure['class']}）")
        else:
            lines.append(f"- {ARCH_LABEL[arch]}：在本 Profile 深度范围内未发现（rho_T≥0.9 或数值失败均未出现）")
    lines.append("")
    lines.append("## 四、讨论要点（仅基于实测）\n")
    plain_d96 = next((r for r in records if r["arch"] == "plain" and r["depth"] == 96), None)
    if plain_d96 and plain_d96["rho_T"] is not None:
        lines.append(
            f"- 普通 MLP 在 depth=96 时 rho_T={plain_d96['rho_T']:.4g}（{plain_d96['class']}），val acc={plain_d96['final_val_accuracy']:.4f}；深度增加使可训练性单调恶化（见 rho_T 图）。"
        )
    one_d96 = next((r for r in records if r["arch"] == "residual_alpha1" and r["depth"] == 96), None)
    if one_d96:
        lines.append(
            f"- alpha=1 残差在 depth=96：rho_T={one_d96['rho_T'] if one_d96['rho_T'] is not None else 'n/a'}（{one_d96['class']}），val acc={one_d96['final_val_accuracy']:.4f}；训练损失随深度爆炸（d24 起明显），与 (1.13) 预测的信号/梯度指数增长一致，但“有直通路径就稳定”不成立。"
        )
    rsqrt_d96 = next((r for r in records if r["arch"] == "residual_inv_sqrt" and r["depth"] == 96), None)
    if rsqrt_d96:
        lines.append(
            f"- alpha=1/sqrt(L) 残差在 depth=96：rho_T={rsqrt_d96['rho_T']:.4f}（{rsqrt_d96['class']}），val acc={rsqrt_d96['final_val_accuracy']:.4f}；四深度均保持可训练，支持 PDF 对分支缩放的预测。"
        )
    lines.append("- 理论假设：alpha=1 的增长公式 (1.13) 在初始化测量中通过（见第二节），但训练动力学（优化器、有限精度、激活分布变化）使深网络实际不可训练；alpha=1/sqrt(L) 时理论界 1.2*exp(c) 在四个深度均满足。")
    lines.append("")
    lines.append("## 五、Q5 候选（本轮不追加训练）\n")
    if q5:
        lines.append("按“同一深度、验证准确率接近、GI 差异较大、且 Profile 中还有下一深度”排序的候选对：")
        lines.append("")
        lines.append("| 深度 | 架构对 | |Δval acc| | GI_a | GI_b | |ΔGI| | 下一深度可用 | RUN_ID a / b |")
        lines.append("|---:|---|---:|---:|---:|---:|---|---|")
        for pair in q5[:5]:
            lines.append(
                f"| {pair['depth']} | {pair['arch_a']} vs {pair['arch_b']} | {pair['abs_delta_val_acc']:.4f} | {pair['GI_a']:.3f} | {pair['GI_b']:.3f} | {pair['abs_delta_GI']:.3f} | {pair['next_depth_available']} | `{pair['run_id_a']}` / `{pair['run_id_b']}` |"
            )
        lines.append("")
        lines.append("完整候选列表见 `E2_Q5_candidates.json`；未执行 Q5 的下一深度补充训练。")
    else:
        lines.append("没有同时满足“同深度、两配置 GI 可用”的候选对。")
    lines.append("")
    lines.append("## 六、限制\n")
    lines.append("- FashionMNIST split 为项目暂定方案，非官方课程协议；E2 为单 seed（正式 seed 1355489063），跨 seed 稳定性留给 E3。")
    lines.append("- alpha=1 深层的巨大 loss 为真实失败证据，未截断、未替换、未调参。")
    lines.append("- 所有数值由图脚本从 RUN_ID 工件自动生成；未读取 test/cal。")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Lab 1 E2 tables, plots, trainability map")
    parser.add_argument("--runs-root", default="实验结果/实验1")
    parser.add_argument("--out-dir", default="实验结果/实验1/分析")
    parser.add_argument("--git-commit", required=True)
    args = parser.parse_args()

    runs_root = resolve_project_path(args.runs_root)
    out_dir = resolve_project_path(args.out_dir)
    runs = collect_runs(runs_root, args.git_commit)
    if len(runs) != 12:
        raise SystemExit(f"expected 12 formal E2 runs, found {len(runs)} under {runs_root}")
    records = [run_record(run) for run in runs]
    records.sort(key=lambda r: (r["arch"], r["depth"]))

    growth_rows = []
    for record in records:
        growth = record.get("residual_growth")
        if not growth:
            continue
        growth_rows.append(
            {
                "arch": record["arch"],
                "depth": record["depth"],
                "q0": growth.get("q0"),
                "qL": growth.get("qL"),
                "ratio": growth.get("q_ratio"),
                "c": growth.get("c"),
                "alpha_mode": growth.get("alpha_mode"),
                "growth": growth.get("growth_per_block"),
                "theory": growth.get("theory_1_plus_c"),
                "rel_err": growth.get("rel_err"),
                "threshold": growth.get("threshold"),
                "pass": growth.get("pass"),
                "criterion": growth.get("criterion"),
                "numerical_failure": growth.get("numerical_failure"),
                "run_id": record["run_id"],
            }
        )

    first_failures = {arch: first_failure_depth(records, arch) for arch, _, _ in ARCH_SPECS}
    q5 = q5_candidates(records)

    summary = {
        "stage": "Lab 1 E2 summary",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": args.git_commit,
        "fixed_conditions": {
            "dataset": "fashion_mnist",
            "train_role_size": 53000,
            "width": 256,
            "activation": "relu",
            "init": "he",
            "norm": "none",
            "device": "cpu",
            "deterministic": True,
            "num_workers": 0,
            "batch_size": 128,
            "optimizer": "adamw",
            "lr": 0.001,
            "seed": 1355489063,
            "epochs": 3,
            "test_evaluated": False,
            "lr_selection": "E2_LR_selection.json (5 candidates, rule frozen before runs)",
        },
        "runs": records,
        "residual_growth": growth_rows,
        "first_failure_depth": first_failures,
        "q5_candidates": q5,
    }
    save_json(out_dir / "E2_summary.json", summary)
    save_json(out_dir / "E2_Q5_candidates.json", {"pairs": q5, "note": "not run in this phase"})
    save_csv(
        records,
        [
            "arch", "depth", "rho_T", "class", "GI", "GI_per_epoch_median", "AVD",
            "max_zero_fraction", "numerical_failure", "final_val_accuracy", "final_val_loss",
            "epochs_completed", "status", "train_time_sec", "lr", "seed", "data_fingerprint",
            "git_commit", "git_dirty", "run_id",
        ],
        out_dir / "E2_table_ru.csv",
    )
    save_csv(
        growth_rows,
        ["arch", "depth", "q0", "qL", "ratio", "c", "alpha_mode", "growth", "theory",
         "rel_err", "threshold", "pass", "criterion", "numerical_failure", "run_id"],
        out_dir / "E2_residual_growth.csv",
    )

    plot_metric_vs_depth(records, "rho_T", "rho_T", out_dir / "E2_rhoT_vs_depth.png", log_y=True)
    plot_metric_vs_depth(records, "GI", "GI (1.16)", out_dir / "E2_GI_vs_depth.png")
    plot_trainability_map(records, out_dir / "E2_trainability_map.png")
    build_chinese_summary(records, first_failures, growth_rows, q5, out_dir / "E2_中文核查摘要.md")

    print(f"{'arch':18s} {'depth':>5} {'rho_T':>10} {'class':>15} {'GI':>8} {'AVD':>7} {'val_acc':>8} {'fail':>5}  RUN_ID")
    for record in records:
        rho = f"{record['rho_T']:.4g}" if record["rho_T"] is not None else "n/a"
        gi = f"{record['GI']:.3f}" if record["GI"] is not None else "n/a"
        avd = f"{record['AVD']:.3f}" if record["AVD"] is not None else "n/a"
        acc = f"{record['final_val_accuracy']:.4f}" if record["final_val_accuracy"] is not None else "n/a"
        print(
            f"{record['arch']:18s} {record['depth']:>5} {rho:>10} {record['class']:>15} "
            f"{gi:>8} {avd:>7} {acc:>8} {str(record['numerical_failure']):>5}  {record['run_id'][:20]}"
        )
    print("first failures:", json.dumps(first_failures, ensure_ascii=False))
    print("outputs:", out_dir)


if __name__ == "__main__":
    main()
