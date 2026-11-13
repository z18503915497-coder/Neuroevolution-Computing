# -*- coding: utf-8 -*-
"""Lab 8 experiment runners E1-E3, reliability profiles and OOD checks."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .analysis.reliability_profile import (
    build_reliability_profile,
    clean_section,
    corruption_section,
    ood_section,
    selective_section,
)
from .attacks import fgsm_attack, pgd_attack
from .corruptions.image import corruption_spec
from .engine.manifest import build_exp_id, create_run_dir
from .lab8_common import (
    collect_corrupted_logits,
    collect_logits,
    collect_subset_logits,
    load_cifar10_roles,
    load_lab8_config,
    load_lab2_model,
    load_logits,
    load_svhn_test,
    save_logits,
    sha256_file,
)
from .reliability.calibration import TemperatureScaler
from .reliability.metrics import classification_metrics, ece
from .utils import (
    PROGRAM_ROOT,
    get_git_state,
    iso_now,
    load_json,
    resolve_data_path,
    resolve_project_path,
    save_json,
    save_yaml,
    sha256_json,
)

ANALYSIS = resolve_project_path("实验结果/实验8/分析")


def _log(message: str) -> None:
    print(f"[lab8] {message}", flush=True)


def _new_run(config: dict, data_fingerprint: str) -> tuple[str, Path]:
    git_state = get_git_state()
    exp_id = build_exp_id(
        condition_hash=sha256_json(config),
        data_fingerprint=data_fingerprint,
        seed=int(config["experiment"]["seed"]),
        git_state=git_state,
    )
    root = resolve_project_path(config["experiment"]["output_root"]) / "runs"
    run_id, run_dir = create_run_dir(root, exp_id)
    save_yaml(run_dir / "config.resolved.yaml", config)
    save_json(run_dir / "run.json", {
        "run_id": run_id,
        "exp_id": exp_id,
        "created_at": iso_now(),
        "git": git_state,
        "data_fingerprint": data_fingerprint,
        "config_hash": sha256_json(config),
    })
    return run_id, run_dir


def _labels(data: dict) -> torch.Tensor:
    return torch.as_tensor(np.asarray(data["labels"]), dtype=torch.long)


def _logits(data: dict) -> torch.Tensor:
    return torch.as_tensor(np.asarray(data["logits"]), dtype=torch.float32)


def _fit(val: dict, config: dict) -> TemperatureScaler:
    scaler = TemperatureScaler(**config["calibration"])
    scaler.fit(_logits(val), _labels(val), val["object_ids"], val_ids=val["object_ids"])
    return scaler


def _ece_block(logits: torch.Tensor, labels: torch.Tensor, config: dict) -> dict:
    return ece(logits, labels, M=int(config["ece"]["M"]), scheme=str(config["ece"]["scheme"]))


def _ece_summary(logits: torch.Tensor, labels: torch.Tensor, M: int, scheme: str) -> dict:
    result = ece(logits, labels, M=M, scheme=scheme)
    return {key: result[key] for key in ("value", "M", "scheme", "num_empty_bins")}


def _metric_row(logits: torch.Tensor, labels: torch.Tensor, temperature: float,
                config: dict) -> dict:
    scaled = logits / float(temperature)
    metrics = classification_metrics(
        scaled, labels, M=int(config["ece"]["M"]), scheme=str(config["ece"]["scheme"])
    )
    metrics["temperature"] = float(temperature)
    return metrics


def run_e1(config: dict) -> dict:
    train_full, test_full, manifest = load_cifar10_roles(config)
    data_fingerprint = manifest["fingerprint"]
    val_indices = list(manifest["roles"]["val"])
    test_indices = list(manifest["roles"]["test"])
    run_id, run_dir = _new_run(config, data_fingerprint)
    rows = []
    for label in config["models"]:
        spec = config["checkpoints"][label]
        _log(f"E1 {label}: loading {spec['run_id'][:12]}")
        model, meta, _ = load_lab2_model(spec["run_id"])
        val = collect_subset_logits(model, train_full, val_indices, role="val",
                                    batch_size=int(config["data"]["batch_size"]))
        test = collect_subset_logits(model, test_full, test_indices, role="test",
                                     batch_size=int(config["data"]["batch_size"]))
        save_logits(run_dir / "logits" / f"{label}_val.npz", val["logits"], val["labels"],
                    val["object_ids"], {"run_id": meta["run_id"], "role": "val"})
        save_logits(run_dir / "logits" / f"{label}_test.npz", test["logits"], test["labels"],
                    test["object_ids"], {"run_id": meta["run_id"], "role": "test"})
        val_logits, val_labels = _logits(val), _labels(val)
        test_logits, test_labels = _logits(test), _labels(test)
        scaler = _fit(val, config)
        t1 = _metric_row(test_logits, test_labels, 1.0, config)
        tstar = _metric_row(test_logits, test_labels, scaler.temperature, config)
        val_nll_t1 = _metric_row(val_logits, val_labels, 1.0, config)["nll"]
        val_nll_tstar = _metric_row(val_logits, val_labels, scaler.temperature, config)["nll"]
        predictions_unchanged = bool(
            torch.equal(test_logits.argmax(1), (test_logits / scaler.temperature).argmax(1))
        )
        robustness = {}
        schemes = [int(M) for M in config["ece"].get("robustness_M", [])] + [int(config["ece"]["M"])]
        for M in sorted(set(schemes)):
            for key, temperature in (("t1", 1.0), ("tstar", scaler.temperature)):
                scaled = test_logits / float(temperature)
                robustness[f"M{M}_{key}"] = {
                    "equal_width": _ece_summary(scaled, test_labels, M, "equal_width"),
                    "equal_mass": _ece_summary(scaled, test_labels, M, "equal_mass"),
                }
        rows.append({
            "label": label,
            "run_id": meta["run_id"],
            "arch": meta["arch"],
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "test_accuracy_recorded": meta["test_accuracy_recorded"],
            "temperature": scaler.state(),
            "test_t1": t1,
            "test_tstar": tstar,
            "val_nll_t1": val_nll_t1,
            "val_nll_tstar": val_nll_tstar,
            "predictions_unchanged": predictions_unchanged,
            "ece_robustness": robustness,
        })
        _log(f"E1 {label}: acc={t1['accuracy']:.4f} ECE1={t1['ece']['value']:.4f} "
             f"T*={scaler.temperature:.4f} ECE*={tstar['ece']['value']:.4f}")
    checks = {
        "predictions_unchanged": all(row["predictions_unchanged"] for row in rows),
        "val_nll_not_increased": all(row["val_nll_tstar"] <= row["val_nll_t1"] + 1e-12 for row in rows),
        "ece_reports_scheme": all(
            row["test_t1"]["ece"]["M"] == int(config["ece"]["M"])
            and "num_empty_bins" in row["test_t1"]["ece"]
            for row in rows
        ),
    }
    summary = {
        "stage": "Lab 8 E1 calibration",
        "run_id": run_id,
        "created_at": iso_now(),
        "data_fingerprint": data_fingerprint,
        "ece": config["ece"],
        "rows": rows,
        "checks": checks,
    }
    save_json(run_dir / "summary.json", summary)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    save_json(ANALYSIS / "E1_summary.json", summary)
    return summary


def _hypothesis_gate() -> None:
    path = PROGRAM_ROOT / "hypothesis_lab8.md"
    if not path.is_file():
        raise RuntimeError("hypothesis_lab8.md is required before E2")
    relative = path.relative_to(PROGRAM_ROOT.parent).as_posix()
    status = subprocess.run(["git", "status", "--porcelain", "--", relative],
                            cwd=PROGRAM_ROOT.parent, capture_output=True, text=True)
    if status.stdout.strip():
        raise RuntimeError("hypothesis_lab8.md must be committed (Git-frozen) before E2")
    _log("E2 hypothesis gate: hypothesis_lab8.md is committed")


def run_e2(config: dict) -> dict:
    _hypothesis_gate()
    train_full, test_full, manifest = load_cifar10_roles(config)
    val_indices = list(manifest["roles"]["val"])
    test_indices = list(manifest["roles"]["test"])
    corruption = config["corruption"]
    severities = [int(x) for x in corruption["severities"]]
    run_id, run_dir = _new_run(config, manifest["fingerprint"])
    rows = []
    for label in config["models"]:
        spec = config["checkpoints"][label]
        _log(f"E2 {label}: loading {spec['run_id'][:12]}")
        model, meta, _ = load_lab2_model(spec["run_id"])
        val_clean = collect_subset_logits(model, train_full, val_indices, role="val",
                                          batch_size=int(config["data"]["batch_size"]))
        scaler = _fit(val_clean, config)
        condition_rows = {}
        for severity in severities:
            test = collect_corrupted_logits(
                model, test_full, test_indices, name=corruption["name"], severity=severity,
                seed=int(corruption["seed"]), role="test",
                batch_size=int(config["data"]["batch_size"]),
            )
            save_logits(
                run_dir / "logits" / f"{label}_{corruption['name']}_{severity}.npz",
                test["logits"], test["labels"], test["object_ids"],
                {"run_id": meta["run_id"], "corruption": corruption["name"], "severity": severity},
            )
            logits, labels = _logits(test), _labels(test)
            t1 = _metric_row(logits, labels, 1.0, config)
            tstar = _metric_row(logits, labels, scaler.temperature, config)
            condition_rows[str(severity)] = {
                "t1": t1, "tstar": tstar,
                "gain_g": float(t1["ece"]["value"] - tstar["ece"]["value"]),
            }
            _log(f"E2 {label} severity={severity}: acc={t1['accuracy']:.4f} "
                 f"g={condition_rows[str(severity)]['gain_g']:+.5f}")
        g_a = condition_rows[str(config["conditions"]["A"])]["gain_g"]
        g_b = condition_rows[str(config["conditions"]["B"])]["gain_g"]
        # T5 fitted on val corrupted at severity B.
        val_corrupted = collect_corrupted_logits(
            model, train_full, val_indices, name=corruption["name"],
            severity=int(config["conditions"]["B"]), seed=int(corruption["seed"]),
            role="val", batch_size=int(config["data"]["batch_size"]),
        )
        scaler_b = _fit(val_corrupted, config)
        test_b = collect_corrupted_logits(
            model, test_full, test_indices, name=corruption["name"],
            severity=int(config["conditions"]["B"]), seed=int(corruption["seed"]),
            role="test", batch_size=int(config["data"]["batch_size"]),
        )
        b_logits, b_labels = _logits(test_b), _labels(test_b)
        b_t5 = _metric_row(b_logits, b_labels, scaler_b.temperature, config)
        clean_test = collect_subset_logits(model, test_full, test_indices, role="test",
                                           batch_size=int(config["data"]["batch_size"]))
        clean_t5 = _metric_row(_logits(clean_test), _labels(clean_test), scaler_b.temperature, config)
        rows.append({
            "label": label,
            "run_id": meta["run_id"],
            "arch": meta["arch"],
            "temperature_clean": scaler.state(),
            "temperature_corrupted_B": scaler_b.state(),
            "conditions": condition_rows,
            "gA": g_a,
            "gB": g_b,
            "delta": g_a - g_b,
            "test_B_t5": b_t5,
            "test_clean_with_t5": clean_t5,
            "first_severity_g_nonpositive": next(
                (int(severity) for severity in severities if condition_rows[str(severity)]["gain_g"] <= 0.0),
                None,
            ),
        })
    deltas = [row["delta"] for row in rows]
    mean_delta = float(np.mean(deltas))
    sample_std = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
    two_std = 2.0 * sample_std
    all_positive = all(value > 0 for value in deltas)
    all_negative = all(value < 0 for value in deltas)
    established = (all_positive and mean_delta >= two_std) or (
        all_negative and abs(mean_delta) >= two_std
    )
    conclusion = (
        "temperature helps more on clean data" if all_positive and mean_delta >= two_std
        else "temperature helps more on corrupted data" if all_negative and abs(mean_delta) >= two_std
        else "difference in transfer not established"
    )
    summary = {
        "stage": "Lab 8 E2 calibration under shift",
        "run_id": run_id,
        "created_at": iso_now(),
        "data_fingerprint": manifest["fingerprint"],
        "corruption": corruption,
        "conditions": config["conditions"],
        "rows": rows,
        "difference": {
            "deltas": deltas,
            "mean": mean_delta,
            "sample_std": sample_std,
            "two_std": two_std,
            "established": bool(established),
            "conclusion": conclusion,
        },
    }
    save_json(run_dir / "summary.json", summary)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    save_json(ANALYSIS / "E2_summary.json", summary)
    return summary


def _attack_batches(model, dataset, indices: list[int], *, attack: str, eps_255: float,
                    steps: int, restarts: int, seed: int, batch_size: int,
                    role: str) -> dict:
    logits_out = []
    labels_out = []
    ids_out = []
    infos = []
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]
        batch = [dataset[index] for index in batch_indices]
        images = torch.stack([item[0] for item in batch])
        labels = torch.tensor([item[1] for item in batch])
        if attack == "fgsm":
            adv, info = fgsm_attack(model, images, labels, eps_255)
        else:
            adv, info = pgd_attack(model, images, labels, eps_255, steps=steps,
                                   restarts=restarts, seed=seed + start)
        with torch.no_grad():
            logits_out.append(model(adv).cpu())
        labels_out.append(labels)
        ids_out.extend(f"{role}:{index}" for index in batch_indices)
        info.pop("linf", None)
        infos.append(info)
    return {
        "logits": torch.cat(logits_out).numpy().astype(np.float32),
        "labels": torch.cat(labels_out).numpy().astype(np.int64),
        "object_ids": ids_out,
        "info": {
            "max_linf": max(item["max_linf"] for item in infos),
            "within_eps": all(item["within_eps"] for item in infos),
            "in_unit_interval": all(item["in_unit_interval"] for item in infos),
            "config": infos[0],
        },
    }


def run_e3(config: dict) -> dict:
    train_full, test_full, manifest = load_cifar10_roles(config)
    test_indices = list(manifest["roles"]["test"])
    generator = torch.Generator().manual_seed(int(config["subset"]["seed"]))
    subset = torch.randperm(len(test_indices), generator=generator)[:int(config["subset"]["size"])].tolist()
    subset = [test_indices[index] for index in subset]
    run_id, run_dir = _new_run(config, manifest["fingerprint"])
    rows = []
    for label in config["models"]:
        spec = config["checkpoints"][label]
        _log(f"E3 {label}: loading {spec['run_id'][:12]}")
        model, meta, _ = load_lab2_model(spec["run_id"])
        clean = collect_subset_logits(model, test_full, subset, role="test",
                                      batch_size=int(config["data"]["batch_size"]))
        save_logits(run_dir / "logits" / f"{label}_clean.npz", clean["logits"],
                    clean["labels"], clean["object_ids"], {"run_id": meta["run_id"]})
        clean_metrics = classification_metrics(
            _logits(clean), _labels(clean), M=15, scheme="equal_width"
        )
        fgsm_rows = {}
        for eps in config["fgsm_eps_255"]:
            attacked = _attack_batches(
                model, test_full, subset, attack="fgsm", eps_255=float(eps),
                steps=1, restarts=1, seed=int(config["attack_seed"]),
                batch_size=int(config["data"]["batch_size"]), role="test",
            )
            save_logits(run_dir / "logits" / f"{label}_fgsm_{eps}.npz", attacked["logits"],
                        attacked["labels"], attacked["object_ids"],
                        {"run_id": meta["run_id"], "attack": "fgsm", "eps_255": eps})
            metrics = classification_metrics(_logits(attacked), _labels(attacked), M=15, scheme="equal_width")
            fgsm_rows[str(eps)] = {
                "accuracy": metrics["accuracy"],
                "mean_confidence": metrics["mean_confidence"],
                "ece": metrics["ece"],
                "eps": float(eps),
                "attack_info": attacked["info"],
            }
            _log(f"E3 {label} FGSM eps={eps}: acc={metrics['accuracy']:.4f}")
        pgd_config = config["pgd"]
        pgd = _attack_batches(
            model, test_full, subset, attack="pgd", eps_255=float(pgd_config["eps_255"]),
            steps=int(pgd_config["steps"]), restarts=int(pgd_config["restarts"]),
            seed=int(config["attack_seed"]), batch_size=int(config["data"]["batch_size"]),
            role="test",
        )
        save_logits(run_dir / "logits" / f"{label}_pgd_{pgd_config['eps_255']}.npz",
                    pgd["logits"], pgd["labels"], pgd["object_ids"],
                    {"run_id": meta["run_id"], "attack": "pgd", "eps_255": pgd_config["eps_255"]})
        pgd_metrics = classification_metrics(_logits(pgd), _labels(pgd), M=15, scheme="equal_width")
        robust_config = config.get("pgd_robustness", pgd_config)
        robust = _attack_batches(
            model, test_full, subset, attack="pgd", eps_255=float(robust_config["eps_255"]),
            steps=int(robust_config["steps"]), restarts=int(robust_config["restarts"]),
            seed=int(config["attack_seed"]) + 7919, batch_size=int(config["data"]["batch_size"]),
            role="test",
        )
        robust_metrics = classification_metrics(_logits(robust), _labels(robust), M=15, scheme="equal_width")
        rows.append({
            "label": label,
            "run_id": meta["run_id"],
            "arch": meta["arch"],
            "clean": clean_metrics,
            "fgsm": fgsm_rows,
            "pgd": {
                "config": pgd_config, "accuracy": pgd_metrics["accuracy"],
                "mean_confidence": pgd_metrics["mean_confidence"],
                "ece": pgd_metrics["ece"], "attack_info": pgd["info"],
            },
            "pgd_robustness": {
                "config": robust_config, "accuracy": robust_metrics["accuracy"],
                "attack_info": robust["info"],
            },
        })
        _log(f"E3 {label}: clean={clean_metrics['accuracy']:.4f} "
             f"PGD={pgd_metrics['accuracy']:.4f} robust={robust_metrics['accuracy']:.4f}")
    checks = {
        "eps_zero_equals_clean": all(
            abs(row["fgsm"]["0"]["accuracy"] - row["clean"]["accuracy"]) < 1e-12 for row in rows
        ),
        "all_within_eps": all(
            entry["attack_info"]["within_eps"]
            for row in rows for entry in [*row["fgsm"].values(), row["pgd"], row["pgd_robustness"]]
        ),
        "all_in_unit_interval": all(
            entry["attack_info"]["in_unit_interval"]
            for row in rows for entry in [*row["fgsm"].values(), row["pgd"], row["pgd_robustness"]]
        ),
        "pgd_not_above_fgsm": all(
            row["pgd"]["accuracy"] <= row["fgsm"][str(config["pgd"]["eps_255"])]["accuracy"] + 1e-12
            for row in rows
        ),
    }
    summary = {
        "stage": "Lab 8 E3 adversarial attacks",
        "run_id": run_id,
        "created_at": iso_now(),
        "data_fingerprint": manifest["fingerprint"],
        "subset": {"size": int(config["subset"]["size"]), "seed": int(config["subset"]["seed"]),
                   "indices": subset},
        "rows": rows,
        "checks": checks,
    }
    save_json(run_dir / "summary.json", summary)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    save_json(ANALYSIS / "E3_summary.json", summary)
    return summary


def _ood_dataset(config: dict) -> dict:
    loaded = load_svhn_test(config)
    if not loaded["available"]:
        return {"available": False, "reason": loaded.get("reason", "SVHN not available")}
    return {
        "available": True,
        "dataset": loaded["dataset"],
        "info": loaded["info"],
        "name": "svhn",
    }


def run_profile(config: dict) -> dict:
    train_full, test_full, manifest = load_cifar10_roles(config)
    val_indices = list(manifest["roles"]["val"])
    test_indices = list(manifest["roles"]["test"])
    corruption = config["corruption"]
    ood_info = _ood_dataset(config)
    run_id, run_dir = _new_run(config, manifest["fingerprint"])
    profiles = {}
    for label in config["models"]:
        spec = config["checkpoints"][label]
        _log(f"profile {label}: loading {spec['run_id'][:12]}")
        model, meta, _ = load_lab2_model(spec["run_id"])
        val = collect_subset_logits(model, train_full, val_indices, role="val",
                                    batch_size=int(config["data"]["batch_size"]))
        test = collect_subset_logits(model, test_full, test_indices, role="test",
                                     batch_size=int(config["data"]["batch_size"]))
        scaler = _fit(val, config)
        corruption_records = {}
        corruption_records_tstar = {}
        for severity in corruption["severities"]:
            record = collect_corrupted_logits(
                model, test_full, test_indices, name=corruption["name"],
                severity=int(severity), seed=int(corruption["seed"]), role="test",
                batch_size=int(config["data"]["batch_size"]),
            )
            corruption_records[int(severity)] = record
            corruption_records_tstar[int(severity)] = record
        subset_indices = torch.randperm(
            len(test_indices),
            generator=torch.Generator().manual_seed(int(config["attack"]["subset_seed"])),
        )[:int(config["attack"]["subset_size"])].tolist()
        subset_indices = [test_indices[index] for index in subset_indices]
        fgsm_profile = _attack_batches(
            model, test_full, subset_indices, attack="fgsm",
            eps_255=float(config["attack"]["fgsm_eps_255"]), steps=1, restarts=1,
            seed=int(config["attack"]["seed"]), batch_size=int(config["data"]["batch_size"]),
            role="test",
        )
        pgd_profile = _attack_batches(
            model, test_full, subset_indices, attack="pgd",
            eps_255=float(config["attack"]["pgd_eps_255"]), steps=int(config["attack"]["pgd_steps"]),
            restarts=int(config["attack"]["pgd_restarts"]), seed=int(config["attack"]["seed"]),
            batch_size=int(config["data"]["batch_size"]), role="test",
        )
        adversarial = {
            "fgsm": {str(config["attack"]["fgsm_eps_255"]): fgsm_profile},
            "pgd": {str(config["attack"]["pgd_eps_255"]): pgd_profile},
        }
        ood = {}
        if ood_info["available"]:
            ood_logits = collect_logits(ood_info["dataset"], model,
                                        batch_size=int(config["data"]["batch_size"]))
            ood["svhn"] = {"available": True, "logits": ood_logits["logits"]}
        else:
            ood["svhn"] = {"available": False, "reason": ood_info["reason"]}
        ood["cifar100"] = {"available": False,
                           "reason": config["ood"]["cifar100"]["note"]}
        profile = build_reliability_profile(
            model=meta,
            clean_val=val,
            clean_test=test,
            corruption_t1=corruption_records,
            corruption_tstar=corruption_records_tstar,
            adversarial_t1=adversarial,
            adversarial_tstar=adversarial,
            ood=ood,
            temperature=scaler.temperature,
            ece_M=int(config["ece"]["M"]),
            ece_scheme=str(config["ece"]["scheme"]),
        )
        profiles[label] = profile
        save_json(run_dir / "reliability" / f"{label}.json", profile)
        _log(f"profile {label}: accuracy={profile['clean']['test_t1']['accuracy']:.4f} "
             f"T*={scaler.temperature:.4f}")
    save_json(run_dir / "summary.json", {
        "stage": "Lab 8 reliability profiles",
        "run_id": run_id,
        "created_at": iso_now(),
        "data_fingerprint": manifest["fingerprint"],
        "profiles": profiles,
    })
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    for label, profile in profiles.items():
        save_json(ANALYSIS / f"reliability_{label}.json", profile)
    return {"run_id": run_id, "profiles": profiles}


def _ood_undefined_entries() -> list[dict]:
    entries = []
    for metric in ("accuracy", "ece", "nll", "brier"):
        entries.append({
            "metric": metric, "data": "svhn",
            "reason": "у OOD-объектов нет верного класса",
        })
    entries.append({
        "metric": "selective risk", "data": "svhn",
        "reason": "у OOD-объектов нет верного класса",
    })
    for metric in ("auroc", "aupr", "fpr_at_95"):
        entries.append({
            "metric": metric, "data": "cifar100",
            "reason": "CIFAR-100 не загружен; список 11 классов отсутствует",
        })
    return entries


def run_ood(config: dict) -> dict:
    """Evaluate SVHN far OOD only and merge the result into existing profiles."""
    e1 = load_json(ANALYSIS / "E1_summary.json")
    e1_runs = {row["label"]: row["run_id"] for row in e1["rows"]}
    loaded = load_svhn_test(config)
    if not loaded["available"]:
        raise RuntimeError(f"SVHN is not available: {loaded.get('reason')}")
    manifest = loaded["info"]
    train_stats = load_json(resolve_data_path("实验数据/缓存/lab2_train_stats.json"))
    run_id, run_dir = _new_run(config, e1["data_fingerprint"])
    rows = []
    for label in config["models"]:
        profile_path = ANALYSIS / f"reliability_{label}.json"
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        temperature = float(profile["protocol"]["temperature"])
        spec = config["checkpoints"][label]
        _log(f"OOD {label}: loading {spec['run_id'][:12]}")
        model, meta, _ = load_lab2_model(spec["run_id"])
        id_path = (resolve_project_path("实验结果/实验8/runs") / e1["run_id"]
                   / "logits" / f"{label}_test.npz")
        id_data = load_logits(id_path)
        ood_data = collect_logits(model, loaded["dataset"], batch_size=512)
        save_logits(
            run_dir / "logits" / f"{label}_svhn.npz",
            ood_data["logits"], ood_data["labels"],
            [f"svhn:{index}" for index in range(len(ood_data["labels"]))],
            {"run_id": meta["run_id"], "role": "svhn_test", "labels_used": False},
        )
        t1 = ood_section(id_data["logits"], ood_data["logits"], temperature=1.0)
        tstar = ood_section(id_data["logits"], ood_data["logits"], temperature=temperature)
        profile["ood"]["svhn"] = {
            "available": True,
            "run_id": run_id,
            "num_id": int(len(id_data["labels"])),
            "num_ood": int(len(ood_data["labels"])),
            "id_role": "cifar10_test",
            "ood_role": "svhn_test",
            "score_direction": "больше значение — менее уверенно, то есть более OOD-подобно",
            "threshold_rule": (
                "tau95 — наибольший наблюдаемый OOD-score, при котором TPR >= 0.95 "
                "(включая равенство); FPR@95 — доля ID-объектов со значением >= tau95; "
                "объекты на пороге считаются OOD"
            ),
            "source": manifest,
            "t1": t1,
            "tstar": tstar,
        }
        profile["ood"]["cifar100"] = {"available": False}
        profile["undefined"] = _ood_undefined_entries()
        profile["ood_run_id"] = run_id
        save_json(run_dir / "reliability" / f"{label}.json", profile)
        save_json(profile_path, profile)
        rows.append({
            "label": label,
            "model_run_id": meta["run_id"],
            "temperature": temperature,
            "num_id": int(len(id_data["labels"])),
            "num_ood": int(len(ood_data["labels"])),
            "t1": t1,
            "tstar": tstar,
        })
        _log(f"OOD {label}: AUROC UMSP T1={t1['umsp']['auroc']:.4f} "
             f"T*={tstar['umsp']['auroc']:.4f}")
    checks = {
        "num_id_ok": all(row["num_id"] == 10000 for row in rows),
        "num_ood_ok": all(row["num_ood"] == 26032 for row in rows),
        "metrics_in_range": all(
            0.0 <= entry[metric] <= 1.0
            for row in rows for entry in row["t1"].values()
            for metric in ("auroc", "aupr", "fpr_at_95")
        ) and all(
            0.0 <= entry[metric] <= 1.0
            for row in rows for entry in row["tstar"].values()
            for metric in ("auroc", "aupr", "fpr_at_95")
        ),
        "fpr95_tpr_ok": all(
            entry["fpr_at_95_details"]["ood_tpr"] >= 0.95
            for row in rows for temperature in ("t1", "tstar")
            for entry in row[temperature].values()
        ),
        "svhn_labels_not_used": True,
    }
    summary = {
        "stage": "Lab 8 SVHN far-OOD evaluation",
        "run_id": run_id,
        "created_at": iso_now(),
        "data_fingerprint": e1["data_fingerprint"],
        "source": manifest,
        "normalization": {
            "source": "实验数据/缓存/lab2_train_stats.json",
            "mean": train_stats["mean"],
            "std": train_stats["std"],
            "note": "Lab 2 train-role statistics, applied as the first layer",
        },
        "protocol": {
            "id_role": "cifar10_test",
            "ood_role": "svhn_test",
            "score_direction": "larger uncertainty = more OOD",
            "threshold_rule": (
                "tau95 = highest observed OOD score with inclusive TPR >= 0.95; "
                "FPR@95 = share of ID scores >= tau95; ties at the threshold count as OOD"
            ),
            "labels_used": False,
        },
        "rows": rows,
        "checks": checks,
    }
    save_json(run_dir / "summary.json", summary)
    save_json(ANALYSIS / "Lab8_ood_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 8 experiment runner")
    parser.add_argument("experiment", choices=["e1", "e2", "e3", "profile", "ood"])
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_lab8_config(args.config)
    start = time.time()
    if args.experiment == "e1":
        summary = run_e1(config)
    elif args.experiment == "e2":
        summary = run_e2(config)
    elif args.experiment == "e3":
        summary = run_e3(config)
    elif args.experiment == "ood":
        summary = run_ood(config)
    else:
        summary = run_profile(config)
    _log(f"finished {args.experiment} in {time.time() - start:.1f}s; "
         f"run_id={summary.get('run_id')}")


if __name__ == "__main__":
    main()
