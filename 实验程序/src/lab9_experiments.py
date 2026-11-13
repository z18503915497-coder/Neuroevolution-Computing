# -*- coding: utf-8 -*-
"""Lab 9 experiment driver: E1 search/main, E2, E3 and counterfactuals."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.functional as TF

from .data.ravdess import load_frames_npz, load_waveform_16k
from .diagnostics.contribution import class_change_fraction, contribution_summary
from .diagnostics.gate_stats import summarize_gate
from .diagnostics.metrics import accuracy, confusion_matrix, macro_f1, per_class_f1
from .lab9_features import clip_feature, select_5fps_indices
from .models.audio_cnn import AudioCNN
from .multimodal.corruptions import add_audio_noise, blur_video_frames
from .multimodal.pairs import (
    build_pairs,
    derangement,
    evaluate_protocol_a,
    evaluate_protocol_b,
    evaluate_protocol_c,
)
from .lab9_common import (
    INDEX_PATH,
    PROJECT_ROOT,
    build_model_from_config,
    collate_feature_batch,
    create_lab9_run,
    data_fingerprint,
    evaluate_model,
    load_clips,
    load_feature_bundle,
    load_lab9_config,
    make_feature_loader,
    metrics_only,
    model_forward,
    run_feature_model,
    split_fingerprint,
    write_summary,
)
from .lab9_features import FEATURE_ROOT, load_visual_encoder, extract_visual_clip
from .lab9_progress import OUTPUT_ROOT, complete, tracker
from .multimodal.fusion import nearest_head_width, select_late_lambda
from .utils import resolve_project_path, save_json, seed_everything, sha256_file

ANALYSIS = OUTPUT_ROOT / "分析"
HYPOTHESIS_PATH = PROJECT_ROOT / "实验程序/hypothesis_lab9.md"


def _variant(config: dict, name: str, **model_updates) -> dict:
    variant = copy.deepcopy(config)
    variant["experiment"]["name"] = name
    variant["model"].update(model_updates)
    return variant


def _load_bundles(config: dict) -> tuple[dict, dict]:
    encoder_name = str(config["profile"]["lab9_visual_encoder"])
    visual_path = FEATURE_ROOT / f"visual_{encoder_name}.npz"
    audio_path = FEATURE_ROOT / "audio_cnn.npz"
    if not visual_path.is_file() or not audio_path.is_file():
        raise FileNotFoundError(
            f"feature bundles missing: {visual_path} / {audio_path}; run feature extraction first"
        )
    visual = load_feature_bundle(visual_path)
    audio = load_feature_bundle(audio_path)
    if visual["clip_ids"] != audio["clip_ids"]:
        raise ValueError("visual and audio feature bundles have different clip order")
    return visual, audio


def _records() -> tuple[list[dict], list[dict], list[dict]]:
    train = load_clips(roles=("train",), require_complete=True)
    val = load_clips(roles=("val",), require_complete=True)
    test = load_clips(roles=("test",), require_complete=True)
    if not train or not val or not test:
        raise RuntimeError("train/val/test records are empty; finish preprocessing and feature extraction")
    return train, val, test


def _metrics_from_probs(probs: torch.Tensor, labels: torch.Tensor, num_classes: int = 8) -> dict:
    prediction = probs.argmax(dim=-1).numpy()
    labels_np = labels.numpy()
    return {
        "macro_f1": macro_f1(prediction, labels_np, num_classes=num_classes),
        "accuracy": accuracy(prediction, labels_np),
        "confusion_matrix": confusion_matrix(prediction, labels_np, num_classes=num_classes).tolist(),
        "per_class_f1": per_class_f1(prediction, labels_np, num_classes=num_classes).tolist(),
        "mean_confidence": float(probs.max(dim=-1).values.mean()),
    }


def _late_run(
    config: dict,
    visual_bundle: dict,
    audio_bundle: dict,
    train_records: list[dict],
    val_records: list[dict],
    test_records: list[dict],
    model_results: dict,
    *,
    name: str,
) -> dict:
    video = model_results["video"]
    audio = model_results["audio"]
    val_selection = select_late_lambda(
        video["val_result"]["probs"], audio["val_result"]["probs"], video["val_result"]["labels"]
    )
    best_lambda = float(val_selection["best"]["lambda"])
    records = {
        "lambda_half": 0.5,
        "lambda_val": best_lambda,
    }
    data_info = {
        "dataset": "RAVDESS",
        "subset": "Audio-Video speech; frozen feature bundles",
        "split_fingerprint": split_fingerprint(),
        "visual_features": visual_bundle["meta"],
        "audio_features": audio_bundle["meta"],
        "train_clips": len(train_records),
        "val_clips": len(val_records),
        "test_clips": len(test_records),
        "cal_read": False,
        "data_fingerprint": data_fingerprint(visual_bundle["meta"], audio_bundle["meta"]),
    }
    run_config = _variant(
        config,
        name,
        fusion="late",
        hidden_dim=int(config["model"]["hidden_dim"]),
        fusion_dim=int(config["model"].get("fusion_dim", 64)),
    )
    run_config["model"]["late_lambda_val"] = best_lambda
    run_config["model"]["late_lambda_source"] = "val grid 0..1 step 0.1"
    run_id, run_dir, manifest = create_lab9_run(run_config, data_info=data_info, num_parameters=0)
    summary_records = {}
    test_probs_by_lambda = {}
    for key, lam in records.items():
        val_probs = lam * video["val_result"]["probs"] + (1.0 - lam) * audio["val_result"]["probs"]
        test_probs = lam * video["test_result"]["probs"] + (1.0 - lam) * audio["test_result"]["probs"]
        test_probs_by_lambda[key] = test_probs
        summary_records[key] = {
            "lambda": float(lam),
            "val": _metrics_from_probs(val_probs, video["val_result"]["labels"]),
            "test": _metrics_from_probs(test_probs, video["test_result"]["labels"]),
        }
    np.savez(
        Path(run_dir) / "predictions_test.npz",
        lambda_half=test_probs_by_lambda["lambda_half"].numpy().astype(np.float32),
        lambda_val=test_probs_by_lambda["lambda_val"].numpy().astype(np.float32),
        labels=video["test_result"]["labels"].numpy().astype(np.int64),
        clip_ids=np.asarray(video["test_result"]["clip_ids"], dtype=str),
    )
    summary = {
        "run_id": run_id,
        "exp_id": manifest["exp_id"],
        "stage": "Lab 9 late fusion",
        "run_name": name,
        "model": run_config["model"],
        "profile": run_config["profile"],
        "num_parameters": 0,
        "seed": int(run_config["experiment"]["seed"]),
        "lambda_selection": val_selection,
        "records": summary_records,
        "val": summary_records["lambda_val"]["val"],
        "test": summary_records["lambda_val"]["test"],
        "component_runs": {
            "video": video["run_id"],
            "audio": audio["run_id"],
        },
        "data": data_info,
        "git": manifest["git"],
        "cal_read": False,
    }
    write_summary(Path(run_dir), summary)
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "summary": summary,
        "val_result": {
            "probs": records["lambda_val"] * video["val_result"]["probs"]
            + (1.0 - records["lambda_val"]) * audio["val_result"]["probs"],
            "labels": video["val_result"]["labels"],
            "clip_ids": video["val_result"]["clip_ids"],
            "gate": None,
        },
        "test_result": {
            "probs": test_probs_by_lambda["lambda_val"],
            "labels": video["test_result"]["labels"],
            "clip_ids": video["test_result"]["clip_ids"],
            "gate": None,
        },
    }


def _summary_entry(result: dict) -> dict:
    summary = result["summary"]
    if "records" in summary:
        val = summary["records"]["lambda_val"]["val"]
        test = summary["records"]["lambda_val"]["test"]
    else:
        val = summary["val"]
        test = summary["test"]
    return {
        "run_id": result["run_id"],
        "run_dir": result["run_dir"],
        "num_parameters": int(summary["num_parameters"]),
        "model": summary["model"],
        "seed": int(summary["seed"]),
        "val": val,
        "test": test,
    }


def phase_e1_search() -> dict:
    config = load_lab9_config("configs/lab9_e1.yaml")
    visual_bundle, audio_bundle = _load_bundles(config)
    train_records, val_records, test_records = _records()
    print(f"[e1] train={len(train_records)} val={len(val_records)} test={len(test_records)}", flush=True)
    results = {}
    for name in ("video", "audio", "early", "gated"):
        variant = _variant(config, f"lab9_e1_search_{name}", fusion=name)
        result = run_feature_model(
            variant,
            visual_bundle=visual_bundle,
            audio_bundle=audio_bundle,
            train_records=train_records,
            val_records=val_records,
            test_records=test_records,
            run_name=name,
            progress_name=f"e1_search_{name}",
            seed=1,
        )
        results[name] = result
        print(f"[e1] {name}: val={result['summary']['val']['macro_f1']:.4f} "
              f"test={result['summary']['test']['macro_f1']:.4f} params={result['summary']['num_parameters']}", flush=True)
    results["late"] = _late_run(
        config, visual_bundle, audio_bundle, train_records, val_records, test_records, results,
        name="lab9_e1_search_late",
    )
    print(f"[e1] late: val={results['late']['summary']['records']['lambda_val']['val']['macro_f1']:.4f} "
          f"test={results['late']['summary']['records']['lambda_val']['test']['macro_f1']:.4f}", flush=True)

    best_fusion = max(
        ("early", "gated", "late"),
        key=lambda name: results[name]["summary"]["records"]["lambda_val"]["val"]["macro_f1"]
        if name == "late" else results[name]["summary"]["val"]["macro_f1"],
    )
    m_av = (
        results[best_fusion]["summary"]["records"]["lambda_val"]["test"]["macro_f1"]
        if best_fusion == "late" else results[best_fusion]["summary"]["test"]["macro_f1"]
    )
    m_late = results["late"]["summary"]["records"]["lambda_val"]["test"]["macro_f1"]
    m_a = results["audio"]["summary"]["test"]["macro_f1"]
    m_v = results["video"]["summary"]["test"]["macro_f1"]
    g = m_av - max(m_a, m_v)
    g_int = m_av - m_late
    trainable_best = max(
        ("early", "gated"),
        key=lambda name: results[name]["summary"]["val"]["macro_f1"],
    )
    target_parameters = int(results[trainable_best]["summary"]["num_parameters"])
    visual_dim = int(visual_bundle["meta"]["feature_dim"])
    audio_dim = int(audio_bundle["meta"]["feature_dim"])
    control_records = {}
    if target_parameters > 0:
        for kind, input_dim in (("ctrl_video", visual_dim), ("ctrl_audio", audio_dim)):
            match = nearest_head_width(target_parameters, input_dim, 8)
            variant = _variant(config, f"lab9_e1_search_{kind}", fusion=kind, hidden_dim=match["width"])
            control = run_feature_model(
                variant,
                visual_bundle=visual_bundle,
                audio_bundle=audio_bundle,
                train_records=train_records,
                val_records=val_records,
                test_records=test_records,
                run_name=kind,
                progress_name=f"e1_search_{kind}",
                seed=1,
            )
            control["parameter_match"] = match
            control_records[kind] = control
            print(f"[e1] {kind}: width={match['width']} params={match['parameters']} "
                  f"gap={match['relative_gap']:.4%} val={control['summary']['val']['macro_f1']:.4f}", flush=True)
    if control_records:
        strongest_control = max(
            control_records, key=lambda name: control_records[name]["summary"]["val"]["macro_f1"]
        )
        m_plus_a = control_records["ctrl_audio"]["summary"]["test"]["macro_f1"]
        m_plus_v = control_records["ctrl_video"]["summary"]["test"]["macro_f1"]
        m_av_trainable = results[trainable_best]["summary"]["test"]["macro_f1"]
        g_ctrl = m_av_trainable - max(m_plus_a, m_plus_v)
        g_ctrl_f = m_av - max(m_plus_a, m_plus_v)
    else:
        strongest_control = None
        g_ctrl = None
        g_ctrl_f = None
    search = {
        "stage": "Lab 9 E1 search",
        "seed": 1,
        "models": {name: _summary_entry(result) for name, result in results.items()},
        "late_records": results["late"]["summary"]["records"],
        "best_fusion_by_val": best_fusion,
        "M_AV": m_av,
        "M_A": m_a,
        "M_V": m_v,
        "M_late": m_late,
        "G": g,
        "G_int": g_int,
        "G_ctrl": g_ctrl,
        "G_ctrl_F": g_ctrl_f,
        "G_ctrl_note": (
            "G_ctrl is measured for the best trainable fusion; if F is late, "
            "G_ctrl_F compares late fusion (zero fusion parameters) with the same controls "
            "and is not a parameter-matched quantity"
        ) if best_fusion == "late" else "G_ctrl is measured for the best fusion strategy",
        "trainable_best_by_val": trainable_best,
        "strongest_control_by_val": strongest_control,
        "controls": {
            name: {
                **_summary_entry(result),
                "parameter_match": result["parameter_match"],
            }
            for name, result in control_records.items()
        },
        "F": {
            "name": best_fusion,
            "kind": best_fusion,
            "hidden_dim": int(config["model"]["hidden_dim"]),
            "fusion_dim": int(config["model"].get("fusion_dim", 64)),
            "late_lambda_val": results["late"]["summary"]["lambda_selection"]["best"]["lambda"]
            if best_fusion == "late" else None,
        },
        "U": {
            "name": strongest_control,
            "kind": strongest_control,
            "hidden_dim": control_records[strongest_control]["parameter_match"]["width"]
            if strongest_control else None,
        }
        if strongest_control else None,
        "cal_read": False,
        "criteria": {
            "G": "M_AV - max(M_A, M_V) on test",
            "G_int": "M_AV - M_late on test",
            "G_ctrl": "M_AV - max(M+_A, M+_V) on test",
        },
    }
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    save_json(ANALYSIS / "E1_search.json", search)
    print(json.dumps({k: search[k] for k in ("best_fusion_by_val", "G", "G_int", "G_ctrl", "U")}, ensure_ascii=False), flush=True)
    return search


def _pre_registered() -> bool:
    if not HYPOTHESIS_PATH.is_file():
        return False
    return "E1_MAIN_FROZEN" in HYPOTHESIS_PATH.read_text(encoding="utf-8")


def phase_e1_main() -> dict:
    if not _pre_registered():
        raise SystemExit(
            "hypothesis_lab9.md does not contain the E1_MAIN_FROZEN section; "
            "write and commit the F/U hypothesis before the three-seed main comparison"
        )
    search = json.loads((ANALYSIS / "E1_search.json").read_text(encoding="utf-8"))
    config = load_lab9_config("configs/lab9_e1.yaml")
    visual_bundle, audio_bundle = _load_bundles(config)
    train_records, val_records, test_records = _records()
    f_info = search["F"]
    u_info = search["U"]
    if not u_info or not u_info.get("kind"):
        raise SystemExit("E1 search did not produce a parameter-matched control U")
    runs = {}
    for seed in (1, 2, 3):
        if f_info["kind"] != "late":
            f_config = _variant(
                config,
                f"lab9_e1_main_F_seed{seed}",
                fusion=f_info["kind"],
                hidden_dim=int(f_info["hidden_dim"]),
                fusion_dim=int(f_info.get("fusion_dim", 64)),
            )
            f_result = run_feature_model(
                f_config,
                visual_bundle=visual_bundle,
                audio_bundle=audio_bundle,
                train_records=train_records,
                val_records=val_records,
                test_records=test_records,
                run_name=f"F_seed{seed}",
                progress_name=f"e1_main_F_seed{seed}",
                seed=seed,
            )
        else:
            component = {}
            for name in ("video", "audio"):
                component_config = _variant(
                    config,
                    f"lab9_e1_main_F_{name}_seed{seed}",
                    fusion=name,
                )
                component[name] = run_feature_model(
                    component_config,
                    visual_bundle=visual_bundle,
                    audio_bundle=audio_bundle,
                    train_records=train_records,
                    val_records=val_records,
                    test_records=test_records,
                    run_name=f"F_{name}_seed{seed}",
                    progress_name=None,
                    seed=seed,
                )
            lam = float(f_info["late_lambda_val"])
            f_result = _late_run_from_components(
                config, visual_bundle, audio_bundle, train_records, val_records, test_records,
                component, lam, name=f"lab9_e1_main_F_seed{seed}",
            )
            progress = tracker(f"e1_main_F_seed{seed}")
            progress.update(progress.current_steps)
            progress.finish()
            complete(f"e1_main_F_seed{seed}")
        u_config = _variant(
            config,
            f"lab9_e1_main_U_seed{seed}",
            fusion=u_info["kind"],
            hidden_dim=int(u_info["hidden_dim"]),
        )
        u_result = run_feature_model(
            u_config,
            visual_bundle=visual_bundle,
            audio_bundle=audio_bundle,
            train_records=train_records,
            val_records=val_records,
            test_records=test_records,
            run_name=f"U_seed{seed}",
            progress_name=f"e1_main_U_seed{seed}",
            seed=seed,
        )
        runs[seed] = {"F": _summary_entry(f_result), "U": _summary_entry(u_result)}
    deltas = [
        runs[seed]["F"]["test"]["macro_f1"] - runs[seed]["U"]["test"]["macro_f1"]
        for seed in (1, 2, 3)
    ]
    mean = float(np.mean(deltas))
    sample_std = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
    same_sign = all(value > 0 for value in deltas) or all(value < 0 for value in deltas)
    established = bool(same_sign and abs(mean) >= 2.0 * sample_std)
    conclusion = (
        "различие установлено: F лучше U сверх контроля"
        if established and mean > 0
        else ("различие установлено: U лучше F" if established else "различие не установлено")
    )
    main = {
        "stage": "Lab 9 E1 main comparison",
        "F": f_info,
        "U": u_info,
        "runs": runs,
        "deltas": deltas,
        "mean": mean,
        "sample_std": sample_std,
        "two_std": 2.0 * sample_std,
        "same_sign": same_sign,
        "established": established,
        "conclusion": conclusion,
        "criterion": "all three deltas same sign and |mean| >= 2*sample_std",
        "cal_read": False,
    }
    save_json(ANALYSIS / "E1_main.json", main)
    print(json.dumps({k: main[k] for k in ("deltas", "mean", "sample_std", "conclusion")}, ensure_ascii=False), flush=True)
    return main


def _late_run_from_components(config, visual_bundle, audio_bundle, train_records, val_records,
                              test_records, components, lam, *, name):
    video, audio = components["video"], components["audio"]
    return _late_with_fixed_lambda(
        config, visual_bundle, audio_bundle, train_records, val_records, test_records,
        video, audio, float(lam), name=name,
    )


def _late_with_fixed_lambda(config, visual_bundle, audio_bundle, train_records, val_records,
                            test_records, video, audio, lam, *, name):
    data_info = {
        "dataset": "RAVDESS",
        "subset": "Audio-Video speech; frozen feature bundles",
        "split_fingerprint": split_fingerprint(),
        "visual_features": visual_bundle["meta"],
        "audio_features": audio_bundle["meta"],
        "train_clips": len(train_records),
        "val_clips": len(val_records),
        "test_clips": len(test_records),
        "cal_read": False,
        "data_fingerprint": data_fingerprint(visual_bundle["meta"], audio_bundle["meta"]),
    }
    run_config = _variant(config, name, fusion="late", hidden_dim=int(config["model"]["hidden_dim"]))
    run_config["model"]["late_lambda_val"] = float(lam)
    run_config["model"]["late_lambda_source"] = "frozen from E1 search"
    run_id, run_dir, manifest = create_lab9_run(run_config, data_info=data_info, num_parameters=0)
    val_probs = float(lam) * video["val_result"]["probs"] + (1.0 - float(lam)) * audio["val_result"]["probs"]
    test_probs = float(lam) * video["test_result"]["probs"] + (1.0 - float(lam)) * audio["test_result"]["probs"]
    val_metrics = _metrics_from_probs(val_probs, video["val_result"]["labels"])
    test_metrics = _metrics_from_probs(test_probs, video["test_result"]["labels"])
    summary = {
        "run_id": run_id,
        "exp_id": manifest["exp_id"],
        "stage": "Lab 9 late fusion",
        "run_name": name,
        "model": run_config["model"],
        "profile": run_config["profile"],
        "num_parameters": 0,
        "seed": int(run_config["experiment"]["seed"]),
        "lambda": float(lam),
        "val": val_metrics,
        "test": test_metrics,
        "component_runs": {"video": video["run_id"], "audio": audio["run_id"]},
        "data": data_info,
        "git": manifest["git"],
        "cal_read": False,
    }
    write_summary(Path(run_dir), summary)
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "summary": summary,
        "val_result": {"probs": val_probs, "labels": video["val_result"]["labels"],
                       "clip_ids": video["val_result"]["clip_ids"], "gate": None},
        "test_result": {"probs": test_probs, "labels": video["test_result"]["labels"],
                        "clip_ids": video["test_result"]["clip_ids"], "gate": None},
    }


from .lab9_e2e3 import phase_e2, phase_e3, phase_q


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 9 experiment driver")
    parser.add_argument(
        "--phase",
        choices=["e1_search", "e1_main", "e2", "e3", "q", "all"],
        required=True,
    )
    args = parser.parse_args()
    phases = ["e1_search", "e1_main", "e2", "e3", "q"] if args.phase == "all" else [args.phase]
    for phase in phases:
        if phase == "e1_search":
            phase_e1_search()
        elif phase == "e1_main":
            phase_e1_main()
        elif phase == "e2":
            phase_e2()
        elif phase == "e3":
            phase_e3()
        elif phase == "q":
            phase_q()


if __name__ == "__main__":
    main()
