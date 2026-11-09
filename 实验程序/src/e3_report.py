from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .utils import load_yaml, relative_path, resolve_project_path, save_json


EXPECTED = {
    "profile_id": "P0de9b5",
    "optimizer": "adamw",
    "lr": 0.001,
    "width": 256,
    "depth": 24,
    "activation": "relu",
    "norm": "none",
    "init": "he",
    "batch_size": 128,
    "epochs": 3,
    "num_workers": 0,
    "deterministic": True,
    "evaluate_test": False,
    "dataset": "fashion_mnist",
    "data_fingerprint": "f9dbe33394abe5cf17a7c6f73e8c3e7c4ccf6283f83e237b223ab586ab26c980",
    "split_fingerprint": "ce744d8fb9da57a1390e31a0b6200facb221e3b49df95d339247eac4822d8273",
    "num_parameters": 3361546,
    "seeds": [1, 2, 3],
}
CONFIG_A = "inv_sqrt"
CONFIG_B = "one"


def _finite(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def e3_decision(diffs: list[float | None]) -> dict:
    usable = [d for d in diffs if d is not None]
    if len(usable) != len(diffs) or not usable:
        return {
            "mean": None,
            "sample_std": None,
            "two_std": None,
            "same_sign": None,
            "established": False,
            "conclusion": "无法判定（存在缺失值）",
        }
    mean = sum(usable) / len(usable)
    sample_std = statistics.stdev(usable) if len(usable) >= 2 else 0.0
    two_std = 2.0 * sample_std
    same_sign = all(d > 0 for d in usable) or all(d < 0 for d in usable)
    established = bool(same_sign and abs(mean) >= two_std)
    return {
        "mean": mean,
        "sample_std": sample_std,
        "two_std": two_std,
        "same_sign": same_sign,
        "established": established,
        "conclusion": "差异已确立" if established else "差异未确立",
    }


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
        if config.get("experiment", {}).get("name") != "lab1_e3_main_comparison":
            continue
        if int(config["train"]["epochs"]) != 3:
            continue
        if config["model"]["name"] != "residual_mlp" or int(config["model"]["depth"]) != 24:
            continue
        alpha = str(config["model"].get("residual_alpha"))
        if alpha not in {CONFIG_A, CONFIG_B}:
            continue
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        runs.append(
            {
                "run_dir": run_dir,
                "summary": summary,
                "config": config,
                "manifest": manifest,
                "alpha": alpha,
                "seed": int(summary["seed"]),
            }
        )
    return runs


def verify_runs(runs: list[dict], expected: dict) -> list[str]:
    problems: list[str] = []
    combos = {(r["alpha"], r["seed"]) for r in runs}
    wanted = {(alpha, seed) for alpha in {CONFIG_A, CONFIG_B} for seed in expected["seeds"]}
    if combos != wanted or len(runs) != 6:
        problems.append(f"expected 6 unique (alpha,seed) runs, got {len(runs)}: {sorted(combos)}")

    for run in runs:
        config = run["config"]
        summary = run["summary"]
        manifest = run["manifest"]
        tag = f"{run['alpha']}-s{run['seed']}"

        def check(actual, target, name):
            if actual != target:
                problems.append(f"{tag}: {name}={actual!r} != {target!r}")

        check(int(config["experiment"]["seed"]), run["seed"], "config.experiment.seed")
        check(int(summary["seed"]), run["seed"], "summary.seed")
        check(config["profile"]["id"], expected["profile_id"], "profile.id")
        check(manifest["profile"]["id"], expected["profile_id"], "manifest.profile.id")
        check(config["optimizer"]["name"], expected["optimizer"], "optimizer")
        check(float(config["optimizer"]["lr"]), expected["lr"], "lr")
        check(int(config["model"]["width"]), expected["width"], "width")
        check(int(config["model"]["depth"]), expected["depth"], "depth")
        check(str(config["model"]["activation"]), expected["activation"], "activation")
        check(str(config["model"]["norm"]), expected["norm"], "norm")
        check(str(config["model"]["init"]), expected["init"], "init")
        check(int(config["train"]["batch_size"]), expected["batch_size"], "batch_size")
        check(int(config["train"]["epochs"]), expected["epochs"], "epochs")
        check(int(config["data"]["num_workers"]), expected["num_workers"], "num_workers")
        check(bool(config["experiment"]["deterministic"]), expected["deterministic"], "deterministic")
        check(bool(config["train"]["evaluate_test"]), expected["evaluate_test"], "evaluate_test")
        check(str(config["data"]["name"]), expected["dataset"], "dataset")
        check(summary["data"]["data_fingerprint"], expected["data_fingerprint"], "data_fingerprint")
        check(summary["data"]["split_fingerprint"], expected["split_fingerprint"], "split_fingerprint")
        check(int(summary["num_parameters"]), expected["num_parameters"], "num_parameters")
        check(int(manifest["num_parameters"]), expected["num_parameters"], "manifest.num_parameters")
        check(bool(summary["git"]["dirty"]), False, "git.dirty")
        check(manifest["git"]["commit"], summary["git"]["commit"], "manifest/summary commit")
        check(int(summary["epochs_completed"]), 3, "epochs_completed")
        check(summary["status"], "completed", "status")

    for seed in expected["seeds"]:
        a = next(r for r in runs if r["seed"] == seed and r["alpha"] == CONFIG_A)
        b = next(r for r in runs if r["seed"] == seed and r["alpha"] == CONFIG_B)
        from .utils import flatten_dict

        fa = flatten_dict(a["config"])
        fb = flatten_dict(b["config"])
        diff_keys = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
        if diff_keys != ["model.residual_alpha"]:
            problems.append(f"seed {seed}: A/B diff keys {diff_keys} != ['model.residual_alpha']")
    return problems


def git_commit_time(commit: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "show", "-s", "--format=%cI", commit],
            cwd=resolve_project_path("."),
            capture_output=True,
            text=True,
            timeout=20,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def save_csv(rows: list[dict], fields: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_diffs(diffs: list[dict], decision: dict, path: Path) -> None:
    seeds = [d["seed"] for d in diffs]
    values = [d["delta"] for d in diffs]
    fig, axis = plt.subplots(figsize=(7, 4.5))
    axis.axhline(0.0, color="gray", linewidth=1)
    axis.plot(seeds, values, marker="o", linestyle="-", label="Delta_s = m(A,s) - m(B,s)")
    if decision["mean"] is not None:
        axis.axhline(decision["mean"], color="tab:blue", linestyle="--", label=f"mean = {decision['mean']:.4f}")
        axis.axhline(
            decision["mean"] + decision["two_std"], color="tab:orange", linestyle=":", label="mean +/- 2*s_delta"
        )
        axis.axhline(decision["mean"] - decision["two_std"], color="tab:orange", linestyle=":")
    axis.set_xticks(seeds)
    axis.set_xlabel("seed")
    axis.set_ylabel("paired difference of final val accuracy")
    axis.set_title("Lab 1 E3: paired differences (A: alpha=1/sqrt(24), B: alpha=1)")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 1 E3 paired comparison and formal decision")
    parser.add_argument("--runs-root", default="实验结果/实验1")
    parser.add_argument("--out-dir", default="实验结果/实验1/分析")
    parser.add_argument("--git-commit", required=True, help="pre-registration commit prefix")
    args = parser.parse_args()

    runs_root = resolve_project_path(args.runs_root)
    out_dir = resolve_project_path(args.out_dir)
    runs = collect_runs(runs_root, args.git_commit)
    if len(runs) != 6:
        raise SystemExit(f"expected 6 formal E3 runs, found {len(runs)}")
    problems = verify_runs(runs, EXPECTED)

    run_rows = []
    for run in sorted(runs, key=lambda r: (r["seed"], r["alpha"])):
        trainability = run["summary"].get("trainability") or {}
        run_rows.append(
            {
                "config": "A" if run["alpha"] == CONFIG_A else "B",
                "alpha_mode": run["alpha"],
                "seed": run["seed"],
                "val_accuracy": _finite(run["summary"].get("final_val_accuracy")),
                "val_loss": _finite(run["summary"].get("final_val_loss")),
                "rho_T": _finite(trainability.get("rho_T")),
                "GI": _finite(trainability.get("GI")),
                "AVD": _finite(trainability.get("AVD")),
                "numerical_failure": trainability.get("numerical_failure"),
                "epochs_completed": run["summary"].get("epochs_completed"),
                "status": run["summary"].get("status"),
                "run_id": run["summary"]["run_id"],
                "exp_id": run["summary"]["exp_id"],
                "git_commit": run["summary"]["git"]["commit"],
                "git_dirty": run["summary"]["git"]["dirty"],
                "data_fingerprint": run["summary"]["data"]["data_fingerprint"],
            }
        )

    diffs = []
    for seed in EXPECTED["seeds"]:
        a = next(row for row in run_rows if row["seed"] == seed and row["alpha_mode"] == CONFIG_A)
        b = next(row for row in run_rows if row["seed"] == seed and row["alpha_mode"] == CONFIG_B)
        delta = (
            a["val_accuracy"] - b["val_accuracy"]
            if a["val_accuracy"] is not None and b["val_accuracy"] is not None
            else None
        )
        diffs.append(
            {
                "seed": seed,
                "m_A": a["val_accuracy"],
                "m_B": b["val_accuracy"],
                "delta": delta,
                "run_id_A": a["run_id"],
                "run_id_B": b["run_id"],
            }
        )
    decision = e3_decision([d["delta"] for d in diffs])

    prereg_time = git_commit_time(args.git_commit)
    first_created = min(run["manifest"].get("created_at") or "" for run in runs)

    def _parse_time(value: str | None):
        if not value:
            return None
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None

    prereg_dt = _parse_time(prereg_time)
    first_dt = _parse_time(first_created)
    prereg_before_runs = (
        prereg_dt is not None and first_dt is not None and prereg_dt <= first_dt
    )
    record = {
        "stage": "Lab 1 E3 main comparison",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "preregistration_commit": args.git_commit,
        "preregistration_commit_time": prereg_time,
        "first_run_created_at": first_created,
        "preregistration_before_runs": prereg_before_runs,
        "hypothesis_path": "实验程序/hypothesis.md",
        "config_A": "ResidualMLP depth=24 residual_alpha=inv_sqrt (alpha=1/sqrt(24))",
        "config_B": "ResidualMLP depth=24 residual_alpha=one (alpha=1)",
        "single_factor": "model.residual_alpha",
        "main_metric": "final_val_accuracy",
        "seeds": EXPECTED["seeds"],
        "runs": run_rows,
        "paired_differences": diffs,
        "decision": decision,
        "verification": {"expected": EXPECTED, "problems": problems, "passed": not problems},
        "limitation": "3-seed conclusion on the current project-defined FashionMNIST split; not transferable to other datasets.",
    }
    save_json(out_dir / "E3_comparison.json", record)
    save_csv(
        run_rows,
        ["config", "alpha_mode", "seed", "val_accuracy", "val_loss", "rho_T", "GI", "AVD",
         "numerical_failure", "epochs_completed", "status", "run_id"],
        out_dir / "E3_table_ru.csv",
    )
    diff_rows = [
        {
            "seed": d["seed"],
            "m_A": d["m_A"],
            "m_B": d["m_B"],
            "Delta_s": d["delta"],
            "run_id_A": d["run_id_A"],
            "run_id_B": d["run_id_B"],
        }
        for d in diffs
    ]
    diff_rows.append(
        {
            "seed": "mean",
            "m_A": "",
            "m_B": "",
            "Delta_s": decision["mean"],
            "run_id_A": "",
            "run_id_B": "",
        }
    )
    diff_rows.append(
        {
            "seed": "sample_std(n-1=2)",
            "m_A": "",
            "m_B": "",
            "Delta_s": decision["sample_std"],
            "run_id_A": "",
            "run_id_B": "",
        }
    )
    diff_rows.append(
        {
            "seed": "2*std",
            "m_A": "",
            "m_B": "",
            "Delta_s": decision["two_std"],
            "run_id_A": "",
            "run_id_B": "",
        }
    )
    save_csv(diff_rows, ["seed", "m_A", "m_B", "Delta_s", "run_id_A", "run_id_B"], out_dir / "E3_diffs_ru.csv")
    plot_diffs(diffs, decision, out_dir / "E3_paired_differences.png")

    lines = []
    lines.append("# Lab 1 E3 中文核查摘要\n")
    lines.append("- 阶段：Lab 1 E3 正式主比较（A: α=1/√24 vs B: α=1，唯一因素 residual_alpha）")
    lines.append(f"- 预注册：`实验程序/hypothesis.md`，提交 `{args.git_commit}`，提交时间 {prereg_time}；首次 E3 运行创建时间 {first_created}；预注册先于训练：**{record['preregistration_before_runs']}**")
    lines.append("- 固定条件：FashionMNIST 项目划分（53000/5000/2000/10000）；width=256；He；ReLU；无归一化；AdamW lr=0.001；batch=128；3 epochs；CPU 确定性；num_workers=0；test 关闭；seeds 1,2,3；参数量 3,361,546。")
    lines.append("")
    lines.append("## 一、六次运行\n")
    lines.append("| 配置 | seed | final val acc | ρT | GI | AVD | 状态 | RUN_ID |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---|")
    for row in run_rows:
        acc = f"{row['val_accuracy']:.4f}" if row["val_accuracy"] is not None else "n/a"
        rho = f"{row['rho_T']:.4g}" if row["rho_T"] is not None else "n/a"
        gi = f"{row['GI']:.3f}" if row["GI"] is not None else "n/a"
        avd = f"{row['AVD']:.3f}" if row["AVD"] is not None else "n/a"
        lines.append(
            f"| {row['config']} | {row['seed']} | {acc} | {rho} | {gi} | {avd} | {row['status']} | `{row['run_id']}` |"
        )
    lines.append("")
    lines.append("## 二、配对差与正式判定\n")
    lines.append("| seed | m(A) | m(B) | Δ_s |")
    lines.append("|---:|---:|---:|---:|")
    for d in diffs:
        lines.append(f"| {d['seed']} | {d['m_A']:.4f} | {d['m_B']:.4f} | {d['delta']:+.4f} |")
    lines.append("")
    lines.append(f"- Δ̄ = {decision['mean'] if decision['mean'] is not None else 'n/a'}")
    lines.append(f"- sΔ (n−1=2) = {decision['sample_std'] if decision['sample_std'] is not None else 'n/a'}")
    lines.append(f"- 2 sΔ = {decision['two_std'] if decision['two_std'] is not None else 'n/a'}")
    lines.append(f"- 三个 Δ_s 严格同号：{decision['same_sign']}")
    lines.append(f"- 判定：**{decision['conclusion']}**（判据：三个 Δ_s 同号且 |Δ̄| ≥ 2 sΔ）")
    lines.append("- 主要指标为 final_val_accuracy；ρT/GI/AVD 仅为辅助解释指标。E2 的 +0.1630 只是探索性观察，不代替本判定。")
    lines.append("")
    lines.append("## 三、config 与工件核对\n")
    if record["verification"]["passed"]:
        lines.append("- 六组 config.resolved.yaml、manifest、summary 逐项核对通过：Profile、数据指纹、AdamW/lr、width、depth、batch、epochs、num_workers、deterministic、test 关闭、Git clean、参数量；每个 seed 的 A/B resolved config 仅 `model.residual_alpha` 不同。")
    else:
        lines.append("- **核对发现问题**：")
        for problem in record["verification"]["problems"]:
            lines.append(f"  - {problem}")
    lines.append("")
    lines.append("## 四、限制\n")
    lines.append("- 结论仅适用于当前项目定义的 FashionMNIST 固定划分，3 个 seeds；不能推广到其他数据集。")
    lines.append("- E2 的 7/8 残差增长验收状态（α=1/√L 在 depth=8 超阈值）已在 E2 摘要中如实保留，不影响 E3 的配对统计判定。")
    lines.append("- 未读取 test/cal；未修改主要指标、seeds 或判据。")
    (out_dir / "E3_中文核查摘要.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("preregistration commit:", args.git_commit, "time:", prereg_time)
    print("first run created:", first_created, "| prereg before runs:", record["preregistration_before_runs"])
    print(f"{'cfg':>3} {'seed':>4} {'val_acc':>8} {'rho_T':>10} {'GI':>7} {'status':>9}  RUN_ID")
    for row in run_rows:
        acc = f"{row['val_accuracy']:.4f}" if row["val_accuracy"] is not None else "n/a"
        rho = f"{row['rho_T']:.4g}" if row["rho_T"] is not None else "n/a"
        gi = f"{row['GI']:.3f}" if row["GI"] is not None else "n/a"
        print(f"{row['config']:>3} {row['seed']:>4} {acc:>8} {rho:>10} {gi:>7} {row['status']:>9}  {row['run_id'][:20]}")
    print("differences:", json.dumps(diffs, ensure_ascii=False))
    print("decision:", json.dumps(decision, ensure_ascii=False))
    print("verification passed:", record["verification"]["passed"])
    for problem in problems:
        print("VERIFICATION PROBLEM:", problem)
    print("outputs:", out_dir)
    if problems:
        raise SystemExit("E3 config verification failed; see E3_comparison.json")


if __name__ == "__main__":
    main()
