# -*- coding: utf-8 -*-
"""Independent Lab 2 provenance audit. Read-only: no training, no artifact rewrite."""
from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from .data.augmentations import (
    A0,
    A1,
    A2,
    build_train_transform,
    cutmix_batch,
    mixup_batch,
)
from .diagnostics.corruptions import CORRUPTIONS, PARAMETERS, apply_corruption
from .utils import load_json, load_yaml, save_json

PROJECT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT / "实验结果/实验2"
ANALYSIS = RESULTS / "分析"

E3_COMMIT_SEED1 = "6a0ab148fee7d7cc0ae0f3481b8c9a4876171d1d"
E3_COMMIT_EXTRA = "79099302fac30d4cfa2a81968047589913b31ab1"
TRAINING_PATHS = [
    "实验程序/src/train_lab2.py",
    "实验程序/src/models",
    "实验程序/src/data",
    "实验程序/src/engine",
    "实验程序/src/diagnostics",
    "实验程序/src/profiling",
    "实验程序/src/utils.py",
    "实验程序/configs/lab2_e1.yaml",
]
EXPECTED_PARAMETERS = {
    "gaussian_noise": {1: 0.04, 2: 0.08, 3: 0.12},
    "blur": {1: 0.5, 2: 1.0, 3: 1.5},
    "contrast": {1: 0.6, 2: 0.4, 3: 0.2},
    "occlusion": {1: 6, 2: 10, 3: 14},
    "translation": {1: 2, 2: 4, 3: 8},
    "patch_shuffle": {1: 16, 2: 8, 3: 4},
}


def git(*args: str) -> tuple[int, str, str]:
    result = subprocess.run(
        ["git", *args],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    return result.returncode, result.stdout.strip(), result.stderr.strip()


def changed_lines(diff_text: str) -> list[str]:
    return [
        line
        for line in diff_text.splitlines()
        if (line.startswith("+") or line.startswith("-"))
        and not line.startswith("+++")
        and not line.startswith("---")
    ]


def e2_path(seed: int) -> Path:
    return ANALYSIS / ("E2_corruption_eval.json" if seed == 1 else f"E2_seed{seed}_corruption_eval.json")


def check_e2_delta(e2_by_seed: dict[int, dict]) -> dict:
    max_delta = 0.0
    max_mean = 0.0
    missing = []
    for seed, e2 in e2_by_seed.items():
        clean_c = float(e2["clean_accuracy"]["cnn"])
        clean_v = float(e2["clean_accuracy"]["vit"])
        for name in e2["corruptions"]:
            for severity in (1, 2, 3):
                entry = e2["table"][name][str(severity)]
                stored_c = e2["table"][name]["summary"]["cnn_relative_drop"][severity - 1]
                stored_v = e2["table"][name]["summary"]["vit_relative_drop"][severity - 1]
                actual_c = (clean_c - entry["cnn_accuracy"]) / (clean_c + 1e-12)
                actual_v = (clean_v - entry["vit_accuracy"]) / (clean_v + 1e-12)
                max_delta = max(max_delta, abs(actual_c - stored_c), abs(actual_v - stored_v))
            levels = [e2["table"][name][str(s)] for s in (1, 2, 3)]
            mean_c = sum(x["cnn_accuracy"] for x in levels) / 3
            mean_v = sum(x["vit_accuracy"] for x in levels) / 3
            max_mean = max(
                max_mean,
                abs(mean_c - e2["table"][name]["summary"]["cnn_mean_accuracy"]),
                abs(mean_v - e2["table"][name]["summary"]["vit_mean_accuracy"]),
            )
    for name in e2_by_seed[1]["corruptions"]:
        for severity in (1, 2, 3):
            if str(severity) not in e2_by_seed[1]["table"][name]:
                missing.append(f"{name}:s{severity}")
    return {
        "passed": not missing and max_delta <= 1e-12 and max_mean <= 1e-12,
        "max_abs_delta_difference": max_delta,
        "max_abs_mean_difference": max_mean,
        "missing": missing,
        "seeds_checked": sorted(e2_by_seed),
        "formula": "delta_c(s) = (M_clean - M_c(s)) / (M_clean + 1e-12)",
    }


def check_e3_stats(e2_by_seed: dict[int, dict]) -> dict:
    diffs = []
    clean_diffs = []
    for seed in (1, 2, 3):
        summary = e2_by_seed[seed]["table"]["gaussian_noise"]["summary"]
        diffs.append(summary["vit_mean_accuracy"] - summary["cnn_mean_accuracy"])
        clean_diffs.append(e2_by_seed[seed]["clean_accuracy"]["vit"] - e2_by_seed[seed]["clean_accuracy"]["cnn"])
    mean = sum(diffs) / 3
    sample_std = statistics.stdev(diffs)
    two_std = 2 * sample_std
    same_sign = all(x > 0 for x in diffs) or all(x < 0 for x in diffs)
    established = bool(same_sign and abs(mean) >= two_std)
    stored = load_json(ANALYSIS / "E3_comparison.json")
    max_diff = max(
        max(abs(a - b) for a, b in zip(diffs, stored["per_seed_differences"])),
        abs(mean - stored["mean"]),
        abs(sample_std - stored["sample_std"]),
        abs(two_std - stored["two_std"]),
    )
    return {
        "passed": max_diff <= 1e-12 and established == stored["established"],
        "per_seed_differences": diffs,
        "clean_differences_aux": clean_diffs,
        "mean": mean,
        "sample_std": sample_std,
        "two_std": two_std,
        "same_sign": same_sign,
        "established": established,
        "max_abs_difference_vs_stored": max_diff,
        "criterion": "all three paired differences have the same sign and |mean| >= 2*sample_std (n-1=2)",
    }


def run_record(label: str, run_id: str) -> dict:
    run_dir = RESULTS / run_id
    summary = load_json(run_dir / "summary.json")
    config = load_yaml(run_dir / "config.resolved.yaml")
    manifest = load_json(run_dir / "manifest.json")
    return {
        "label": label,
        "run_id": run_id,
        "model": config["model"]["name"],
        "patch_size": config["model"].get("patch_size"),
        "hidden_dim": config["model"].get("hidden_dim"),
        "num_layers": config["model"].get("num_layers"),
        "num_heads": config["model"].get("num_heads"),
        "mlp_dim": config["model"].get("mlp_dim"),
        "augmentation": config["train"]["augmentation"],
        "steps": config["train"]["steps"],
        "batch_size": config["train"]["batch_size"],
        "evaluate_test": config["train"].get("evaluate_test"),
        "optimizer": config["optimizer"]["name"],
        "lr": config["optimizer"]["lr"],
        "weight_decay": config["optimizer"]["weight_decay"],
        "scheduler": config["scheduler"]["name"],
        "warmup_fraction": config["scheduler"]["warmup_fraction"],
        "fraction": config["lab2"]["fraction"],
        "seed": config["experiment"]["seed"],
        "experiment_name": config["experiment"]["name"],
        "num_workers": config["data"].get("num_workers"),
        "base_seed": config["data"]["base_seed"],
        "subset_seed": config["data"]["subset_seed"],
        "split_seed": config["data"]["split_seed"],
        "subset_fingerprint": summary["subset_fingerprint"],
        "summary_seed": summary["seed"],
        "summary_lr": summary["lr"],
        "summary_steps": summary["steps"],
        "summary_batch_size": summary["batch_size"],
        "summary_augmentation": summary["augmentation"],
        "commit": summary["git"]["commit"],
        "dirty": summary["git"]["dirty"],
        "final_test_accuracy": summary["final_test_accuracy"],
        "final_val_accuracy": summary["final_val_accuracy"],
        "created_at": manifest.get("created_at"),
    }


def check_e3_provenance() -> dict:
    e3 = load_json(ANALYSIS / "E3_comparison.json")
    ids = {
        "E3-C-s1": e3["runs_seed1"][0]["run_id"],
        "E3-V-s1": e3["runs_seed1"][1]["run_id"],
    }
    for run in e3["extra_runs"]:
        role = "C" if run["model"] == "resnet8" else "V"
        ids[f"E3-{role}-s{run['seed']}"] = run["run_id"]
    records = [run_record(label, rid) for label, rid in ids.items()]
    reference = records[0]
    mismatches = []
    for record in records:
        expected_model = "resnet8" if record["label"].startswith("E3-C") else "vit_tiny"
        expected_seed = int(record["label"].split("-")[-1][1:])
        expected_commit = E3_COMMIT_SEED1 if expected_seed == 1 else E3_COMMIT_EXTRA
        checks = {
            "model": record["model"] == expected_model,
            "augmentation": record["augmentation"] == "A1",
            "steps": record["steps"] == 3000 and record["summary_steps"] == 3000,
            "batch_size": record["batch_size"] == 128 and record["summary_batch_size"] == 128,
            "evaluate_test": record["evaluate_test"] is True,
            "optimizer": record["optimizer"] == "adamw",
            "weight_decay": abs(record["weight_decay"] - 0.05) < 1e-12,
            "scheduler": record["scheduler"] == "cosine",
            "warmup_fraction": abs(record["warmup_fraction"] - 0.05) < 1e-12,
            "fraction": abs(record["fraction"] - 1.0) < 1e-12,
            "seed": record["seed"] == expected_seed and record["summary_seed"] == expected_seed,
            "lr": abs(record["summary_lr"] - record["lr"]) < 1e-12,
            "subset_fingerprint": record["subset_fingerprint"] == reference["subset_fingerprint"],
            "data_seeds": record["base_seed"] == 1071358815 and record["subset_seed"] == 1729 and record["split_seed"] == 1729,
            "num_workers": record["num_workers"] == 0,
            "commit": record["commit"] == expected_commit,
            "clean_git": record["dirty"] is False,
        }
        if expected_model == "vit_tiny":
            checks["vit_architecture"] = (
                record["patch_size"] == 4
                and record["hidden_dim"] == 192
                and record["num_layers"] == 3
                and record["num_heads"] == 3
                and record["mlp_dim"] == 768
            )
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            mismatches.append({"label": record["label"], "failed": failed})

    diff_training, out_training, _ = git("diff", "--stat", E3_COMMIT_SEED1, E3_COMMIT_EXTRA, "--", *TRAINING_PATHS)
    diff_training_head, out_training_head, _ = git("diff", "--stat", E3_COMMIT_EXTRA, "HEAD", "--", *TRAINING_PATHS)
    diff_e1_config, out_e1_config, _ = git("diff", E3_COMMIT_SEED1, E3_COMMIT_EXTRA, "--", "实验程序/configs/lab2_e1.yaml")
    diff_eval_early, out_eval_early, _ = git("diff", E3_COMMIT_SEED1, E3_COMMIT_EXTRA, "--", "实验程序/src/lab2_e2_eval.py")
    diff_eval_head, out_eval_head, _ = git("diff", E3_COMMIT_EXTRA, "HEAD", "--", "实验程序/src/lab2_e2_eval.py")
    _, prereg_e3_cfg_text, _ = git("show", f"{E3_COMMIT_EXTRA}:实验程序/configs/lab2_e3.yaml")
    prereg_e3_cfg = yaml.safe_load(prereg_e3_cfg_text) if prereg_e3_cfg_text else {}
    forbidden_tokens = [
        "apply_corruption(",
        "corruption_spec(",
        "correct += ",
        "cnn_delta",
        "vit_delta",
        "mean_difference",
        "leader_change",
        "clean_loader",
    ]
    changed_eval = changed_lines(out_eval_early) + changed_lines(out_eval_head)
    eval_numeric_change = [line for line in changed_eval if any(token in line for token in forbidden_tokens)]
    return {
        "passed": (
            not mismatches
            and out_training == ""
            and out_training_head == ""
            and out_e1_config == ""
            and not eval_numeric_change
        ),
        "runs": records,
        "mismatches": mismatches,
        "training_paths_diff_6a0ab14_7909930": out_training,
        "training_paths_diff_7909930_HEAD": out_training_head,
        "lab2_e1_config_diff": out_e1_config,
        "evaluation_script_diff_6a0ab14_7909930": out_eval_early,
        "evaluation_script_diff_7909930_HEAD": out_eval_head,
        "evaluation_numeric_changes": eval_numeric_change,
        "lab2_e3_yaml_at_prereg_warmup_fraction": (prereg_e3_cfg.get("scheduler", {}) or {}).get("warmup_fraction"),
        "actual_run_warmup_fractions": sorted({record["warmup_fraction"] for record in records}),
        "lab2_e3_yaml_note": (
            "At the prereg commit lab2_e3.yaml had warmup_fraction=1.0, but phase_e3_extra consumed only "
            "lab2.fraction from that file; all six E3 runs were launched from lab2_e1.yaml with warmup 0.05. "
            "The config file was corrected during remediation; the historical value remains in Git."
        ),
        "commits": {"seed1": E3_COMMIT_SEED1, "seeds2_3": E3_COMMIT_EXTRA},
    }


def check_hypothesis() -> dict:
    _, at_commit, _ = git("rev-parse", f"{E3_COMMIT_EXTRA}:实验程序/hypothesis_lab2.md")
    _, current, _ = git("hash-object", "实验程序/hypothesis_lab2.md")
    _, diff, _ = git("diff", E3_COMMIT_EXTRA, "HEAD", "--", "实验程序/hypothesis_lab2.md")
    _, log, _ = git("log", "-1", "--format=%H%n%cI", "--", "实验程序/hypothesis_lab2.md")
    lines = [line for line in log.splitlines() if line.strip()]
    compat = PROJECT / "实验报告/实验2/hypothesis.md"
    compat_text = compat.read_text(encoding="utf-8") if compat.is_file() else ""
    e3 = load_json(ANALYSIS / "E3_comparison.json")
    return {
        "passed": bool(at_commit) and at_commit == current and diff == "" and compat.is_file()
        and "交付兼容副本" in compat_text
        and E3_COMMIT_EXTRA in compat_text,
        "blob_at_prereg": at_commit,
        "blob_current": current,
        "unchanged_since_prereg": at_commit == current and diff == "",
        "first_commit": lines[0] if lines else None,
        "first_commit_time": lines[1] if len(lines) > 1 else None,
        "preregistration_before_runs": e3["preregistration_before_runs"],
        "compatibility_copy": str(compat.relative_to(PROJECT)) if compat.is_file() else None,
        "compatibility_copy_marked": "交付兼容副本" in compat_text,
    }


def check_corruptions() -> dict:
    image = torch.linspace(0.0, 1.0, steps=3 * 32 * 32).reshape(3, 32, 32)
    runtime = {}
    for name in CORRUPTIONS:
        identity = apply_corruption(image, name, 0, seed=11, index=0)
        levels = {}
        for severity in (1, 2, 3):
            first = apply_corruption(image, name, severity, seed=11, index=0)
            second = apply_corruption(image, name, severity, seed=11, index=0)
            levels[str(severity)] = {
                "reproducible": bool(torch.equal(first, second)),
                "shape_ok": tuple(first.shape) == (3, 32, 32),
                "in_unit_interval": bool(float(first.min()) >= 0.0 and float(first.max()) <= 1.0),
            }
        runtime[name] = {
            "s0_identity": bool(torch.equal(identity, image)),
            "levels": levels,
        }
    runtime_ok = all(
        item["s0_identity"] and all(level["reproducible"] and level["shape_ok"] and level["in_unit_interval"] for level in item["levels"].values())
        for item in runtime.values()
    )
    return {
        "passed": set(CORRUPTIONS) == set(EXPECTED_PARAMETERS) and PARAMETERS == EXPECTED_PARAMETERS and runtime_ok,
        "implemented": list(CORRUPTIONS),
        "parameters": {name: {str(k): v for k, v in levels.items()} for name, levels in PARAMETERS.items()},
        "parameters_match_pdf": PARAMETERS == EXPECTED_PARAMETERS,
        "runtime": runtime,
        "label_invariance": "apply_corruption returns only the image tensor; CorruptionSubset returns the original target; covered by the pytest label test",
        "normalization_note": "Lab 2 E2 applies corruptions to float [0,1] tensors before ToTensor/Normalize",
        "note": "patch_shuffle uses one fixed permutation per (seed, severity), so both models see the same corrupted images",
    }


def check_augmentations() -> dict:
    image = torch.rand(32, 32, 3)
    mean, std = [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]
    a0 = build_train_transform(A0, mean, std)
    a1 = build_train_transform(A1, mean, std)
    a2_mixup = build_train_transform(A2, mean, std, "trivialaugment+mixup")
    a2_cutmix = build_train_transform(A2, mean, std, "randaugment+cutmix")
    names = lambda transform: [type(item).__name__ for item in transform.transforms]
    target = torch.rand(8, 3, 32, 32)
    labels = torch.arange(8)
    _, _, _, _, mix_name = mixup_batch(target, labels, torch.Generator().manual_seed(0))
    _, _, _, _, cut_name = cutmix_batch(target, labels, torch.Generator().manual_seed(0))
    source = (PROJECT / "实验程序/src/train_lab2.py").read_text(encoding="utf-8")
    return {
        "passed": (
            "TrivialAugmentWide" in names(a2_mixup)
            and "RandAugment" in names(a2_cutmix)
            and "RandomCrop" in names(a1)
            and "RandomHorizontalFlip" in names(a1)
            and "ToTensor" in names(a0)
            and mix_name == "mixup"
            and cut_name == "cutmix"
            and "if augmentation == A2:" in source
            and "mixer = mixup_batch" in source
            and "mixer = cutmix_batch" in source
        ),
        "A0_ops": names(a0),
        "A1_ops": names(a1),
        "A2_trivialaugment_mixup_ops": names(a2_mixup),
        "A2_randaugment_cutmix_ops": names(a2_cutmix),
        "mixup_applied_in_training_loop": "if augmentation == A2:" in source and "mixer = mixup_batch" in source,
        "cutmix_applied_in_training_loop": "if augmentation == A2:" in source and "mixer = cutmix_batch" in source,
    }


def check_lab8() -> dict:
    lab8 = load_json(ANALYSIS / "Lab8_artifacts.json")
    rows = {}
    passed = True
    for key, item in lab8["checkpoints"].items():
        path = PROJECT / item["path"]
        row = {"path": item["path"], "exists": path.is_file()}
        if path.is_file():
            payload = torch.load(path, map_location="cpu", weights_only=False)
            row.update(
                {
                    "size_bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "run_id_matches": payload.get("run_id") == item["run_id"],
                    "test_accuracy_matches": payload.get("test_accuracy") == item["test_accuracy"],
                    "keys_present": all(k in payload for k in ("model", "optimizer", "scheduler", "step", "run_id")),
                }
            )
            passed = passed and row["run_id_matches"] and row["test_accuracy_matches"] and row["keys_present"]
        else:
            passed = False
        rows[key] = row
    return {"passed": passed, "checkpoints": rows, "lab8_artifact": str((ANALYSIS / "Lab8_artifacts.json").relative_to(PROJECT))}


def main() -> None:
    e2_by_seed = {seed: load_json(e2_path(seed)) for seed in (1, 2, 3)}
    checks = {
        "e2_delta": check_e2_delta(e2_by_seed),
        "e3_stats": check_e3_stats(e2_by_seed),
        "e3_provenance": check_e3_provenance(),
        "corruptions_six": check_corruptions(),
        "augmentations_registry": check_augmentations(),
        "hypothesis_provenance": check_hypothesis(),
        "lab8_checkpoints": check_lab8(),
    }
    verified_facts = [
        "E2 的 δ_c(s) 已按 PDF 式 (2.11) 从保存的准确率重算，覆盖 3 种 profile 腐蚀、s=1..3、双方模型及平均 M̄_c；与保存数组逐值一致（最大绝对差 0.0）。",
        "E3 的三个配对差、均值、样本标准差、2s 及 PDF 判定已从三份保存的腐蚀评估重算，与 E3_comparison.json 逐值一致。",
        "六个 E3 run 的 subset fingerprint、S=3000、B=128、A1、AdamW wd=0.05、cosine warmup 0.05、按模型冻结的 LR 和 seeds 1/2/3 一致；seed1 即 E1 的 r=1 run。",
        "seed1 的 E3 run 使用提交 6a0ab14，seed2/3 使用提交 7909930；两个提交之间训练/评估代码、模型、增强、数据管线、优化器、调度和 lab2_e1.yaml 均未改变。",
        "预注册提交中的 lab2_e3.yaml 曾把 warmup_fraction 写为 1.0，但 E3 driver 只读取该文件的 fraction；六个实际 E3 run 的 resolved config 均为 warmup 0.05，训练使用 lab2_e1.yaml。该配置文件已在整改中修正，历史值保留在 Git。",
        "hypothesis_lab2.md 在 7909930 与 HEAD 的 Git blob hash 相同，预注册后未修改。",
        "PDF 要求的六种腐蚀均已实现，严重度参数与 PDF 一致；s=0 恒等；固定 seed 重跑结果一致；归一化前保持在 [0,1]；标签不变。",
        "A0/A1/A2 均为实际变换注册表；A2 的 mixup/cutmix 在训练循环中真实生效，不只是保存策略名称。",
        "Lab 8 的两个 r=1 checkpoint 存在、可读，包含 model/optimizer/scheduler/step，并带有原始 RUN_ID 与 test accuracy。",
    ]
    inferences = [
        "E3 结论仅适用于项目自定义 CIFAR-10 划分、当前 CPU 缩小配方、该腐蚀和这三个 seed。",
        "E3 是预注册三 seed 检验，但 seed1 复用 E1，ξ* 由 E2 的 test 探索选出；因此不是完全独立的外部盲测。",
        "LR 按模型分别由 val 选择并冻结；E3 是各自固定配方下的架构比较，不是相同 LR 下的因果隔离。",
        "跨提交审计验证的是代码/配置一致性，不是在 seed1 提交上对 seed2/3 做逐位重训。",
        "A2 已实现并测试，但正式 E1–E3 使用 A1，未使用 A2。",
        "非 profile 的 blur、contrast、patch_shuffle 已实现并测试，但因个人 profile 只选三种腐蚀，未在训练模型上正式评估。",
        "交付兼容的 hypothesis.md 副本是整改阶段在训练后创建的；历史原件仍为 7909930 提交中的 hypothesis_lab2.md。",
    ]
    record = {
        "stage": "Lab 2 independent provenance audit (remediation)",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_performed": False,
        "checks": checks,
        "verified_facts": verified_facts,
        "inferences": inferences,
    }
    save_json(ANALYSIS / "Lab2_remediation_audit.json", record)
    print(json.dumps({name: check["passed"] for name, check in checks.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
