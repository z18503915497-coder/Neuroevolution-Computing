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

from .utils import load_yaml, relative_path, resolve_project_path, save_json


INIT_ORDER = ["he", "xavier", "gaussian"]
INIT_LABEL = {
    "he": "He (chi=1)",
    "xavier": "Xavier (chi=0.5)",
    "gaussian": "Gaussian (chi=n*sigma^2/2)",
}


def collect_probe_runs(
    runs_root: Path,
    *,
    require_clean: bool = True,
    git_commit: str | None = None,
) -> tuple[list[dict], int]:
    runs = []
    skipped_dirty = 0
    skipped_commit = 0
    for run_dir in sorted(Path(runs_root).glob("*")):
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("kind") != "lab1_probe":
            continue
        if require_clean and bool(summary.get("git", {}).get("dirty", True)):
            skipped_dirty += 1
            continue
        if git_commit and not str(summary.get("git", {}).get("commit", "")).startswith(git_commit):
            skipped_commit += 1
            continue
        config = load_yaml(run_dir / "config.resolved.yaml")
        probe = json.loads((run_dir / "probe.json").read_text(encoding="utf-8"))
        runs.append(
            {
                "run_dir": run_dir,
                "summary": summary,
                "config": config,
                "probe": probe,
                "depth": int(config["model"]["depth"]),
                "init": str(config["model"]["init"]).lower(),
                "sigma": config["model"].get("gaussian_sigma"),
            }
        )
    return runs, skipped_dirty + skipped_commit


def _init_sort_key(run: dict):
    try:
        return (INIT_ORDER.index(run["init"]), run["depth"])
    except ValueError:
        return (len(INIT_ORDER), run["depth"])


def _fmt(value, digits=4):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def build_chi_rows(runs: list[dict]) -> list[dict]:
    rows = []
    for run in sorted(runs, key=_init_sort_key):
        chi = run["summary"]["chi"]
        check = run["summary"]["chi_check"]
        rows.append(
            {
                "Глубина": run["depth"],
                "Инициализация": run["init"],
                "sigma": run["sigma"] if run["sigma"] is not None else "",
                "chi_теор": check["chi_theory"],
                "chi_fwd": chi["chi_fwd"],
                "chi_bwd": chi["chi_bwd"],
                "rel_err_fwd": check["rel_err_fwd"],
                "rel_err_bwd": check["rel_err_bwd"],
                "порог": check["threshold"],
                "статус": check["status"],
                "слоёв_всего": chi["layers_total"],
                "слоёв_использовано": chi["layers_used"],
                "слоёв_исключено": chi.get("layers_excluded"),
                "причина": chi.get("reason") or "",
                "RUN_ID": run["summary"]["run_id"],
            }
        )
    return rows


def save_chi_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _layer_series(run: dict):
    measurement = run["probe"]["measurement"]
    activation_names = list(measurement["activations"].keys())
    q_values = [float(measurement["activations"][name]["msq"]) for name in activation_names]
    delta_values = [
        float(measurement["delta"][name]["msq_delta"]) if name in measurement["delta"] else None
        for name in activation_names
    ]
    g_values = []
    for name in activation_names:
        stats = measurement["params"].get(name)
        g_values.append(float(stats["g_l"]) if stats and stats.get("g_l") is not None else None)
    return activation_names, q_values, delta_values, g_values


def plot_depth(runs_for_depth: list[dict], depth: int, path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 13,
            "axes.titlesize": 14,
            "axes.labelsize": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 10,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 4.4))
    for run in sorted(runs_for_depth, key=_init_sort_key):
        names, q_values, delta_values, g_values = _layer_series(run)
        layers = list(range(1, len(names) + 1))
        label = f"{run['init']}" + (
            f" (sigma={run['sigma']})" if run["sigma"] is not None else ""
        )
        axes[0].plot(layers, q_values, marker="o", markersize=2.5, label=label)
        axes[1].plot(
            layers,
            [v if v and v > 0 else math.nan for v in delta_values],
            marker="o",
            markersize=2.5,
            label=label,
        )
        axes[2].plot(
            layers,
            [v if v and v > 0 else math.nan for v in g_values],
            marker="o",
            markersize=2.5,
            label=label,
        )
    for axis, title in zip(
        axes, ["q(l): mean square of activations", "mean square of delta(l)", "g_l (1.15)"]
    ):
        axis.set_yscale("log")
        axis.set_xlabel("layer l")
        axis.set_title(title)
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(fontsize=8)
    fig.suptitle(f"Lab 1 E1: depth L = {depth}, width 256, ReLU, no normalization", fontsize=14)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def boundary_report(run_id: str, runs_root: Path, out_dir: Path) -> dict:
    run_dir = runs_root / run_id
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if bool(summary.get("git", {}).get("dirty", True)):
        raise SystemExit(f"boundary run is not from a clean git state: {run_id}")
    config = load_yaml(run_dir / "config.resolved.yaml")
    pre = json.loads((run_dir / "trainability_pre.json").read_text(encoding="utf-8"))
    post = json.loads((run_dir / "probe_post_training.json").read_text(encoding="utf-8"))
    pre_act = pre["measurement"]["activations"]
    post_act = post["measurement"]["activations"]
    layers = list(range(1, len(pre_act) + 1))
    pre_q = [float(stats["msq"]) for stats in pre_act.values()]
    post_q = [float(stats["msq"]) for stats in post_act.values()]

    fig, axis = plt.subplots(figsize=(7.5, 4.8))
    axis.plot(layers, pre_q, label="before training (initialization)", marker="o", markersize=2.5)
    axis.plot(layers, post_q, label="after 1 epoch (AdamW)", marker="s", markersize=2.5)
    axis.set_yscale("log")
    axis.set_xlabel("layer l")
    axis.set_ylabel("q(l) = mean square of activations")
    axis.set_title("Lab 1 E1 boundary: Gaussian init, depth 96, width 256, 1 epoch")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    fig.tight_layout()
    path = out_dir / "E1_boundary_gaussian_d96.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)

    record = {
        "run_id": run_id,
        "run_dir": relative_path(run_dir),
        "epochs": summary["epochs_completed"],
        "final_val_accuracy": summary["final_val_accuracy"],
        "final_val_loss": summary["final_val_loss"],
        "rho_T": summary["trainability"]["rho_T"],
        "rho_T_status": (
            "trainable" if summary["trainability"]["rho_T"] is not None and summary["trainability"]["rho_T"] <= 0.5
            else "borderline" if summary["trainability"]["rho_T"] is not None and summary["trainability"]["rho_T"] < 0.9
            else "not_trainable"
        ),
        "numerical_failure": summary["trainability"]["numerical_failure"],
        "pre_chi": summary["probe_pre_training"]["chi"],
        "post_chi": summary["probe_post_training"]["chi"],
        "chi_comparison": summary["chi_comparison"],
        "training": {
            "optimizer": config["optimizer"]["name"],
            "lr": float(config["optimizer"]["lr"]),
            "weight_decay": float(config["optimizer"].get("weight_decay", 0.0)),
            "momentum": config["optimizer"].get("momentum"),
            "batch_size": int(config["train"]["batch_size"]),
            "epochs": int(config["train"]["epochs"]),
            "seed": int(config["experiment"]["seed"]),
            "num_threads": config["experiment"].get("num_threads"),
            "num_workers": int(config["data"].get("num_workers", 0)),
            "source": "run config.resolved.yaml",
        },
        "plot": relative_path(path),
    }
    save_json(out_dir / "E1_boundary.json", record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Lab 1 E1 summary tables and layer plots")
    parser.add_argument("--runs-root", default="实验结果/实验1")
    parser.add_argument("--out-dir", default="实验结果/实验1/分析")
    parser.add_argument("--boundary-run", default=None)
    parser.add_argument("--git-commit", default=None, help="only use runs whose git commit starts with this prefix")
    parser.add_argument("--include-dirty", action="store_true")
    args = parser.parse_args()

    runs_root = resolve_project_path(args.runs_root)
    out_dir = resolve_project_path(args.out_dir)
    runs, skipped = collect_probe_runs(
        runs_root,
        require_clean=not args.include_dirty,
        git_commit=args.git_commit,
    )
    if skipped:
        print(f"skipped probe runs (dirty git or commit filter): {skipped}")
    if not runs:
        raise SystemExit(f"no lab1_probe runs found under {runs_root}")
    rows = build_chi_rows(runs)
    save_chi_csv(rows, out_dir / "E1_chi_table_ru.csv")

    summary = {
        "stage": "Lab 1 E1 summary",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runs_root": str(Path(args.runs_root).as_posix()),
        "runs": [
            {
                **row,
                "run_dir": relative_path(run["run_dir"]),
                "data_fingerprint": run["summary"]["data"]["data_fingerprint"],
                "seed": run["summary"]["seed"],
                "git_commit": run["summary"]["git"]["commit"],
            }
            for row, run in zip(rows, sorted(runs, key=_init_sort_key))
        ],
    }
    save_json(out_dir / "E1_summary.json", summary)

    depths = sorted({run["depth"] for run in runs})
    plots = []
    for depth in depths:
        depth_runs = [run for run in runs if run["depth"] == depth]
        path = out_dir / f"E1_layers_d{depth}.png"
        plot_depth(depth_runs, depth, path)
        plots.append(str(path.relative_to(resolve_project_path(".")).as_posix()))

    print(
        f"{'depth':>5} {'init':>8} {'chi_th':>8} {'chi_fwd':>9} {'chi_bwd':>9} "
        f"{'rel_f':>7} {'rel_b':>7} {'used':>4} {'excl':>4} {'status':>13}  RUN_ID"
    )
    for row, run in zip(rows, sorted(runs, key=_init_sort_key)):
        print(
            f"{row['Глубина']:>5} {row['Инициализация']:>8} {_fmt(row['chi_теор']):>8} "
            f"{_fmt(row['chi_fwd']):>9} {_fmt(row['chi_bwd']):>9} {_fmt(row['rel_err_fwd']):>7} "
            f"{_fmt(row['rel_err_bwd']):>7} {row['слоёв_использовано']:>4} "
            f"{str(row['слоёв_исключено']):>4} {row['статус']:>13}  {row['RUN_ID'][:20]}"
        )
    print("plots:", plots)
    print("csv:", out_dir / "E1_chi_table_ru.csv")
    if args.boundary_run:
        record = boundary_report(args.boundary_run, runs_root, out_dir)
        print(
            "boundary:",
            {
                key: record[key]
                for key in ["run_id", "rho_T", "rho_T_status", "numerical_failure"]
            },
        )
        print("boundary chi comparison:", record["chi_comparison"])


if __name__ == "__main__":
    main()
