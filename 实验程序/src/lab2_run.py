from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from .utils import load_json, resolve_project_path, save_json

PROGRAM_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PROGRAM_ROOT.parent
LOG_ROOT = PROJECT_ROOT / "实验数据/缓存/lab2_logs"
OUTPUT_ROOT = "实验结果/实验2"

MODEL_ARCH = {"cnn": "resnet8", "vit": "vit_tiny"}
LR_GRID = [0.0003, 0.001, 0.003]


def run_training(tag: str, overrides: list[str]) -> dict:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = LOG_ROOT / f"{tag}.log"
    command = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "src.train_lab2",
        "--config",
        "configs/lab2_e1.yaml",
    ]
    for item in overrides:
        command.extend(["--set", item])
    print(f"[lab2] start {tag}", flush=True)
    start = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=PROGRAM_ROOT, stdout=log, stderr=subprocess.STDOUT, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"training failed: {tag}, see {log_path}")
    print(f"[lab2] done {tag} in {time.time()-start:.0f}s", flush=True)
    lines = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip().startswith("{")]
    summary = json.loads(lines[-1])
    return summary["summary"]


def collect_runs(experiment_name: str) -> list[dict]:
    root = PROJECT_ROOT / OUTPUT_ROOT
    runs = []
    for run_dir in sorted(root.iterdir()):
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("kind") != "lab2_train":
            continue
        config = summary
        if config.get("model") is None:
            continue
        if summary.get("augmentation") is None:
            continue
        # experiment name is stored in config.resolved.yaml, not in summary
        import yaml

        cfg = yaml.safe_load((run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
        if cfg["experiment"]["name"] == experiment_name:
            summary["_config"] = cfg
            runs.append(summary)
    return runs


def phase_bench() -> None:
    from .models.vision import ResNet8, ViTTiny
    from .profiling.model_profiler import profile_model

    torch.set_num_threads(16)
    x = torch.randn(128, 3, 32, 32).to(memory_format=torch.channels_last)
    y = torch.randint(0, 10, (128,))
    criterion = torch.nn.CrossEntropyLoss()
    report = {"threads": 16, "batch_size": 128, "steps_measured": 5, "models": {}}
    for name, model in (("cnn_resnet8", ResNet8()), ("vit_tiny", ViTTiny())):
        model = model.to(memory_format=torch.channels_last)
        prof = profile_model(model, "cpu")
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
        for _ in range(2):
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
        times = []
        for _ in range(5):
            start = time.perf_counter()
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            times.append(time.perf_counter() - start)
        times.sort()
        median = times[len(times) // 2]
        report["models"][name] = {
            "median_step_sec": median,
            "estimated_3000_steps_min": median * 3000 / 60,
            "resources": prof,
        }
    save_json(PROJECT_ROOT / OUTPUT_ROOT / "分析/lab2_cpu_bench.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def phase_lr() -> None:
    summaries = []
    for role, arch in MODEL_ARCH.items():
        for lr in LR_GRID:
            tag = f"lr_{role}_{lr:g}"
            summary = run_training(
                tag,
                [
                    "experiment.name=lab2_lr_selection",
                    "experiment.seed=1",
                    "lab2.fraction=1",
                    f"model.name={arch}",
                    f"optimizer.lr={lr}",
                    "train.steps=3000",
                    f"experiment.output_root={OUTPUT_ROOT}",
                ],
            )
            summaries.append({"role": role, "arch": arch, "lr": lr, **summary})
    selected = {}
    for role in MODEL_ARCH:
        candidates = [s for s in summaries if s["role"] == role]
        eligible = [c for c in candidates if c["status"] == "completed"]
        best = sorted(eligible, key=lambda c: (-c["final_val_accuracy"], c["final_val_loss"], c["lr"]))[0]
        selected[role] = {
            "lr": best["lr"],
            "final_val_accuracy": best["final_val_accuracy"],
            "final_val_loss": best["final_val_loss"],
            "run_id": best["run_id"],
        }
    record = {
        "stage": "Lab 2 learning-rate selection (r=1, val accuracy)",
        "rule": "highest final val accuracy; ties -> lower val loss; then smaller LR",
        "grid": LR_GRID,
        "candidates": [
            {
                key: s[key]
                for key in [
                    "role",
                    "arch",
                    "lr",
                    "run_id",
                    "final_val_accuracy",
                    "final_val_loss",
                    "final_test_accuracy",
                    "steps",
                    "train_time_sec",
                    "git",
                ]
            }
            for s in summaries
        ],
        "selected": selected,
    }
    save_json(PROJECT_ROOT / OUTPUT_ROOT / "分析/LR_selection.json", record)
    print(json.dumps(record, ensure_ascii=False, indent=2))


def phase_e1() -> None:
    lrs = load_json(PROJECT_ROOT / OUTPUT_ROOT / "分析/LR_selection.json")["selected"]
    fractions = [0.05, 0.1, 0.25, 0.5, 1.0]
    failures = []
    for attempt in (1, 2):
        done = collect_runs("lab2_e1_data_efficiency")
        existing = {(r["model"], r["fraction"]) for r in done}
        pending = [
            (role, fraction)
            for role in MODEL_ARCH
            for fraction in fractions
            if (MODEL_ARCH[role], fraction) not in existing
        ]
        if not pending:
            break
        for role, fraction in pending:
            tag = f"e1_{role}_{fraction:g}_a{attempt}"
            try:
                run_training(
                    tag,
                    [
                        "experiment.name=lab2_e1_data_efficiency",
                        "experiment.seed=1",
                        f"lab2.fraction={fraction:g}",
                        f"model.name={MODEL_ARCH[role]}",
                        f"optimizer.lr={lrs[role]['lr']}",
                        "train.steps=3000",
                        f"experiment.output_root={OUTPUT_ROOT}",
                    ],
                )
            except Exception as error:  # noqa: BLE001
                failures.append({"role": role, "fraction": fraction, "attempt": attempt, "error": str(error)})
                print(f"[lab2] FAILED {tag}: {error}", flush=True)
    done = collect_runs("lab2_e1_data_efficiency")
    existing = {(r["model"], r["fraction"]) for r in done}
    missing = [
        (role, fraction)
        for role in MODEL_ARCH
        for fraction in fractions
        if (MODEL_ARCH[role], fraction) not in existing
    ]
    if missing:
        raise RuntimeError(f"E1 incomplete after retries: {missing}; failures={failures}")


def phase_e3_extra() -> None:
    import yaml

    cfg = yaml.safe_load((PROGRAM_ROOT / "configs/lab2_e3.yaml").read_text(encoding="utf-8"))
    fraction = float(cfg["lab2"]["fraction"])
    lrs = load_json(PROJECT_ROOT / OUTPUT_ROOT / "分析/LR_selection.json")["selected"]
    failures = []
    for attempt in (1, 2):
        done = collect_runs("lab2_e3_main_comparison")
        existing = {(r["model"], int(r["seed"])) for r in done}
        pending = [
            (role, seed)
            for seed in (2, 3)
            for role in MODEL_ARCH
            if (MODEL_ARCH[role], seed) not in existing
        ]
        if not pending:
            break
        for role, seed in pending:
            tag = f"e3_{role}_s{seed}_a{attempt}"
            try:
                run_training(
                    tag,
                    [
                        "experiment.name=lab2_e3_main_comparison",
                        "experiment.seed={}".format(seed),
                        f"lab2.fraction={fraction:g}",
                        f"model.name={MODEL_ARCH[role]}",
                        f"optimizer.lr={lrs[role]['lr']}",
                        "train.steps=3000",
                        f"experiment.output_root={OUTPUT_ROOT}",
                    ],
                )
            except Exception as error:  # noqa: BLE001
                failures.append({"role": role, "seed": seed, "attempt": attempt, "error": str(error)})
                print(f"[lab2] FAILED {tag}: {error}", flush=True)
    done = collect_runs("lab2_e3_main_comparison")
    existing = {(r["model"], int(r["seed"])) for r in done}
    missing = [
        (role, seed)
        for seed in (2, 3)
        for role in MODEL_ARCH
        if (MODEL_ARCH[role], seed) not in existing
    ]
    if missing:
        raise RuntimeError(f"E3 incomplete after retries: {missing}; failures={failures}")


def phase_q2() -> None:
    import yaml

    profile = yaml.safe_load((PROGRAM_ROOT / "configs/profiles/P0de9b5.yaml").read_text(encoding="utf-8"))["profile"]
    fraction = min(float(x) for x in profile["lab2_fractions"])
    lrs = load_json(PROJECT_ROOT / OUTPUT_ROOT / "分析/LR_selection.json")["selected"]
    steps_r1 = 3000
    batches_r1 = -(-43000 // 128)
    epochs_r1 = steps_r1 / batches_r1
    batches_min = -(-int(fraction * 4300) * 10 // 128)
    q2_steps = int(round(epochs_r1 * batches_min))
    summary = run_training(
        "q2_cnn_epoch_matched",
        [
            "experiment.name=lab2_q2_epoch_matched_cnn",
            "experiment.seed=1",
            f"lab2.fraction={fraction:g}",
            "model.name=resnet8",
            f"optimizer.lr={lrs['cnn']['lr']}",
            f"train.steps={q2_steps}",
            f"experiment.output_root={OUTPUT_ROOT}",
        ],
    )
    record = {
        "stage": "Lab 2 Q2 epoch-matched CNN run",
        "fraction": fraction,
        "epochs_at_r1": epochs_r1,
        "batches_per_epoch_r1": batches_r1,
        "batches_per_epoch_at_fraction": batches_min,
        "q2_steps": q2_steps,
        "summary": summary,
    }
    save_json(PROJECT_ROOT / OUTPUT_ROOT / "分析/Q2_epoch_matched.json", record)
    print(json.dumps(record, ensure_ascii=False, default=str, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 2 experiment driver")
    parser.add_argument("phase", choices=["bench", "lr", "e1", "e3-extra", "q2"])
    args = parser.parse_args()
    if args.phase == "bench":
        phase_bench()
    elif args.phase == "lr":
        phase_lr()
    elif args.phase == "e1":
        phase_e1()
    elif args.phase == "e3-extra":
        phase_e3_extra()
    elif args.phase == "q2":
        phase_q2()


if __name__ == "__main__":
    main()
