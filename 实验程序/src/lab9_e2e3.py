# -*- coding: utf-8 -*-
"""Lab 9 E2, E3 and counterfactual analyses."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .diagnostics.contribution import class_change_fraction, contribution_summary
from .diagnostics.metrics import macro_f1, majority_class_macro_f1
from .lab9_common import (
    blurred_visual_bundle,
    collect_mixed_probs,
    collect_probs,
    late_probs,
    load_audio_model,
    load_bundles,
    load_experiment_records,
    load_run_model,
    metrics_from_collected,
    noisy_audio_bundle,
    run_feature_model,
    variant_config,
)
from .lab9_progress import OUTPUT_ROOT, complete, tracker
from .multimodal.pairs import (
    build_pairs,
    derangement,
    evaluate_protocol_a,
    evaluate_protocol_b,
    evaluate_protocol_c,
)
from .utils import save_json, sha256_file

ANALYSIS = OUTPUT_ROOT / "分析"


def _search_models(config, visual_bundle, audio_bundle):
    search = json.loads((ANALYSIS / "E1_search.json").read_text(encoding="utf-8"))
    visual_dim = int(visual_bundle["meta"]["feature_dim"])
    audio_dim = int(audio_bundle["meta"]["feature_dim"])
    models = {}
    for name in ("video", "audio", "early", "gated"):
        models[name], models[f"{name}_summary"], models[f"{name}_dir"] = load_run_model(
            search["models"][name]["run_id"], config, visual_dim, audio_dim
        )
    models["search"] = search
    return models


def _evaluate_all(model, records, visual_bundle, audio_bundle, *, shuffled_probs):
    full = collect_probs(model, records, visual_bundle, audio_bundle)
    no_audio = collect_probs(model, records, visual_bundle, audio_bundle, force_mask_a=False)
    no_video = collect_probs(model, records, visual_bundle, audio_bundle, force_mask_v=False)
    summary = contribution_summary(
        full["probs"], no_audio["probs"], no_video["probs"],
        shuffled_probs, full["labels"], num_classes=8,
    )
    summary["M_AV"] = metrics_from_collected(full)["macro_f1"]
    summary["M_no_audio"] = metrics_from_collected(no_audio)["macro_f1"]
    summary["M_no_video"] = metrics_from_collected(no_video)["macro_f1"]
    summary["Ra"] = summary["M_AV"] - summary["M_no_audio"]
    summary["Rv"] = summary["M_AV"] - summary["M_no_video"]
    return summary, full


def _late_summary(video_probs, audio_probs, labels, lam):
    probs = late_probs(video_probs, audio_probs, lam)
    m_av = macro_f1(probs.argmax(-1).numpy(), labels.numpy(), num_classes=8)
    m_video = macro_f1(video_probs.argmax(-1).numpy(), labels.numpy(), num_classes=8)
    m_audio = macro_f1(audio_probs.argmax(-1).numpy(), labels.numpy(), num_classes=8)
    m0 = majority_class_macro_f1(labels.numpy(), num_classes=8)["macro_f1"]
    # Removing audio leaves the video-only branch; removing video leaves audio.
    ra = m_av - m_video
    rv = m_av - m_audio
    denominator = m_av - m0
    return {
        "M_AV": m_av,
        "M_no_audio": m_video,
        "M_no_video": m_audio,
        "M0": float(m0),
        "Ra": ra,
        "Rv": rv,
        "Rtilde_a": None if abs(denominator) < 1e-12 else ra / denominator,
        "Rtilde_v": None if abs(denominator) < 1e-12 else rv / denominator,
        "delta_a_mean": None,
        "delta_v_mean": None,
    }


def phase_e2() -> dict:
    from .lab9_common import load_lab9_config

    config = load_lab9_config("configs/lab9_e2.yaml")
    visual_bundle, audio_bundle = load_bundles(config)
    train_records, val_records, test_records = load_experiment_records()
    models = _search_models(config, visual_bundle, audio_bundle)
    search = models["search"]
    dropout_config = variant_config(config, "lab9_e2_gated_dropout", fusion="gated")
    dropout_config["train"]["modality_dropout"] = 0.5
    dropout_result = run_feature_model(
        dropout_config,
        visual_bundle=visual_bundle,
        audio_bundle=audio_bundle,
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        run_name="gated_dropout",
        progress_name="e2_gated_dropout",
        seed=1,
    )
    gated_dropout = dropout_result["model"]
    lam = float(search["late_records"]["lambda_val"]["lambda"])
    video_full = collect_probs(models["video"], test_records, visual_bundle, audio_bundle)
    audio_full = collect_probs(models["audio"], test_records, visual_bundle, audio_bundle)
    late_summary = _late_summary(video_full["probs"], audio_full["probs"], video_full["labels"], lam)

    permutation = derangement(len(test_records), seed=1)
    shuffled_records = [test_records[int(index)] for index in permutation]
    shuffled = {
        "early": collect_mixed_probs(models["early"], test_records, shuffled_records,
                                     visual_bundle, audio_bundle),
        "gated": collect_mixed_probs(models["gated"], test_records, shuffled_records,
                                     visual_bundle, audio_bundle),
        "gated_dropout": collect_mixed_probs(gated_dropout, test_records, shuffled_records,
                                             visual_bundle, audio_bundle),
    }
    audio_shuffled = collect_probs(models["audio"], shuffled_records, visual_bundle, audio_bundle)
    late_shuffled_probs = late_probs(video_full["probs"], audio_shuffled["probs"], lam)
    early_summary, early_full = _evaluate_all(
        models["early"], test_records, visual_bundle, audio_bundle,
        shuffled_probs=shuffled["early"]["probs"],
    )
    gated_summary, gated_full = _evaluate_all(
        models["gated"], test_records, visual_bundle, audio_bundle,
        shuffled_probs=shuffled["gated"]["probs"],
    )
    dropout_summary, dropout_full = _evaluate_all(
        gated_dropout, test_records, visual_bundle, audio_bundle,
        shuffled_probs=shuffled["gated_dropout"]["probs"],
    )
    for name, summary, full in (
        ("early", early_summary, early_full),
        ("gated", gated_summary, gated_full),
        ("gated_dropout", dropout_summary, dropout_full),
    ):
        summary["shuffle_class_change_fraction"] = class_change_fraction(
            full["probs"], shuffled[name]["probs"]
        )
        summary["shuffle_seed"] = 1
        summary["shuffle_run_id"] = {
            "early": search["models"]["early"]["run_id"],
            "gated": search["models"]["gated"]["run_id"],
            "gated_dropout": dropout_result["run_id"],
        }[name]
    late_summary["M_shuffled_audio"] = macro_f1(
        late_shuffled_probs.argmax(-1).numpy(), video_full["labels"].numpy(), num_classes=8
    )
    late_summary["delta_shuffle_mean"] = float(
        (late_probs(video_full["probs"], audio_full["probs"], lam) - late_shuffled_probs)
        .abs().sum(-1).mean()
    )
    late_summary["shuffle_class_change_fraction"] = class_change_fraction(
        late_probs(video_full["probs"], audio_full["probs"], lam), late_shuffled_probs
    )
    late_summary["shuffle_seed"] = 1
    late_summary["shuffle_run_id"] = search["models"]["late"]["run_id"]
    shuffle_result = {
        "delta_a_mean": gated_summary["delta_shuffle_mean"],
        "class_change_fraction": gated_summary["shuffle_class_change_fraction"],
        "seed": 1,
        "fixed_points": 0,
        "permutation": permutation.astype(int).tolist(),
        "clip_ids": [record["clip_id"] for record in test_records],
        "by_model": {
            "early": {key: early_summary[key] for key in ("M_shuffled_audio", "delta_shuffle_mean",
                                                         "shuffle_class_change_fraction")},
            "gated": {key: gated_summary[key] for key in ("M_shuffled_audio", "delta_shuffle_mean",
                                                         "shuffle_class_change_fraction")},
            "gated_dropout": {key: dropout_summary[key] for key in ("M_shuffled_audio", "delta_shuffle_mean",
                                                                  "shuffle_class_change_fraction")},
            "late": {key: late_summary[key] for key in ("M_shuffled_audio", "delta_shuffle_mean",
                                                       "shuffle_class_change_fraction")},
        },
    }

    audio_model, audio_summary = load_audio_model()
    snr_grid = [30, 20, 10, 0, -5]
    snr_records = {}
    for snr in snr_grid:
        noisy_bundle = noisy_audio_bundle(test_records, audio_model, snr, seed=1)
        gated_noisy = collect_probs(models["gated"], test_records, visual_bundle, noisy_bundle)
        dropout_noisy = collect_probs(gated_dropout, test_records, visual_bundle, noisy_bundle)
        snr_records[str(snr)] = {
            "measured_snr_db": noisy_bundle["measured_snr_db_mean"],
            "gated_macro_f1": metrics_from_collected(gated_noisy)["macro_f1"],
            "gated_gate_mean": float(gated_noisy["gate"].mean()) if gated_noisy["gate"] is not None else None,
            "dropout_macro_f1": metrics_from_collected(dropout_noisy)["macro_f1"],
            "dropout_gate_mean": float(dropout_noisy["gate"].mean()) if dropout_noisy["gate"] is not None else None,
        }

    def largest_worse_than_missing(key, reference):
        values = [
            (float(snr), snr_records[str(snr)][key])
            for snr in snr_grid
            if snr_records[str(snr)][key] < reference
        ]
        return max(values)[0] if values else None

    result = {
        "stage": "Lab 9 E2 missing modality and noise",
        "late_lambda": lam,
        "models": {
            "early": {**early_summary, "run_id": search["models"]["early"]["run_id"]},
            "gated": {**gated_summary, "run_id": search["models"]["gated"]["run_id"]},
            "gated_dropout": {**dropout_summary, "run_id": dropout_result["run_id"]},
            "late": {**late_summary, "run_id": search["models"]["late"]["run_id"]},
        },
        "shuffle": shuffle_result,
        "snr": snr_records,
        "snr_source_models": {
            "gated": search["models"]["gated"]["run_id"],
            "gated_dropout": dropout_result["run_id"],
        },
        "largest_snr_worse_than_missing": {
            "gated": largest_worse_than_missing("gated_macro_f1", gated_summary["M_no_audio"]),
            "dropout": largest_worse_than_missing("dropout_macro_f1", dropout_summary["M_no_audio"]),
        },
        "audio_cnn_run": audio_summary["run_id"],
        "cal_read": False,
    }
    save_json(ANALYSIS / "E2.json", result)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    snrs = [float(value) for value in snr_grid]
    axes[0].plot(snrs, [snr_records[str(value)]["gated_macro_f1"] for value in snr_grid], marker="o", label="gated")
    axes[0].plot(snrs, [snr_records[str(value)]["dropout_macro_f1"] for value in snr_grid], marker="s", label="gated + dropout")
    axes[0].axhline(gated_summary["M_no_audio"], linestyle="--", label="no audio")
    axes[0].set_xlabel("SNR, dB")
    axes[0].set_ylabel("macro-F1")
    axes[0].legend()
    axes[1].plot(snrs, [snr_records[str(value)]["gated_gate_mean"] for value in snr_grid], marker="o", label="gated")
    axes[1].plot(snrs, [snr_records[str(value)]["dropout_gate_mean"] for value in snr_grid], marker="s", label="gated + dropout")
    axes[1].set_xlabel("SNR, dB")
    axes[1].set_ylabel("mean gate")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(ANALYSIS / "E2_snr.png", dpi=160)
    plt.close(figure)
    progress = tracker("e2_eval")
    progress.update(1)
    progress.finish()
    complete("e2_eval")
    return result


def _pair_outputs(model, pairs, records, visual_bundle, audio_bundle):
    visual_records = [records[int(pair["i"])] for pair in pairs]
    audio_records = [records[int(pair["j"])] for pair in pairs]
    output = collect_mixed_probs(model, visual_records, audio_records, visual_bundle, audio_bundle)
    output["label_i"] = torch.tensor([int(pair["label_i"]) for pair in pairs], dtype=torch.long)
    output["label_j"] = torch.tensor([int(pair["label_j"]) for pair in pairs], dtype=torch.long)
    return output


def _pair_late_outputs(video_model, audio_model, pairs, records, visual_bundle, audio_bundle, lam):
    visual_records = [records[int(pair["i"])] for pair in pairs]
    audio_records = [records[int(pair["j"])] for pair in pairs]
    video = collect_probs(video_model, visual_records, visual_bundle, audio_bundle)
    audio = collect_probs(audio_model, audio_records, visual_bundle, audio_bundle)
    probs = late_probs(video["probs"], audio["probs"], lam)
    return {
        "probs": probs,
        "label_i": torch.tensor([int(pair["label_i"]) for pair in pairs], dtype=torch.long),
        "label_j": torch.tensor([int(pair["label_j"]) for pair in pairs], dtype=torch.long),
        "gate": None,
    }


def _analyse_pairs(output_a, output_b, original_output, pairs):
    p_own = original_output["probs"].cpu()
    index_a = torch.tensor([int(pair["i"]) for pair in pairs["protocol_a"]], dtype=torch.long)
    index_b = torch.tensor([int(pair["i"]) for pair in pairs["protocol_b"]], dtype=torch.long)
    pred_a = output_a["probs"].argmax(-1).numpy()
    protocol_a = evaluate_protocol_a(pred_a, output_a["label_i"].numpy())
    pred_b = output_b["probs"].argmax(-1).numpy()
    conf_b = output_b["probs"].max(-1).values.numpy()
    delta_b = (output_b["probs"] - p_own[index_b]).abs().sum(-1).numpy()
    gate_b = None if output_b["gate"] is None else output_b["gate"].numpy()
    protocol_b = evaluate_protocol_b(
        pred_b, output_b["label_i"].numpy(), output_b["label_j"].numpy(),
        confidence=conf_b, delta=delta_b, gate=gate_b,
    )
    conf_a = output_a["probs"].max(-1).values.numpy()
    delta_a = (output_a["probs"] - p_own[index_a]).abs().sum(-1).numpy()
    return {
        "protocol_a": protocol_a,
        "protocol_b": protocol_b,
        "protocol_c": {
            "confidence": evaluate_protocol_c(1.0 - conf_a, 1.0 - conf_b),
            "delta_a": evaluate_protocol_c(delta_a, delta_b),
        },
        "original": {
            "conf": float(original_output["probs"].max(-1).values.mean()),
            "gate_mean": None if original_output["gate"] is None else float(original_output["gate"].mean()),
            "conf_values": original_output["probs"].max(-1).values.tolist(),
        },
        "conf_a_values": conf_a.tolist(),
        "conf_b_values": conf_b.tolist(),
    }


def phase_e3() -> dict:
    from .lab9_common import load_lab9_config

    config = load_lab9_config("configs/lab9_e3.yaml")
    visual_bundle, audio_bundle = load_bundles(config)
    _, _, test_records = load_experiment_records()
    models = _search_models(config, visual_bundle, audio_bundle)
    search = models["search"]
    lam = 0.5  # Lab 9 PDF section 9.3 requires lambda=1/2 for E3
    pairs_path = ANALYSIS / "E3_pairs.json"
    if pairs_path.is_file():
        pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
    else:
        pairs = build_pairs(test_records, seed=1, min_pairs=200)
        save_json(pairs_path, pairs)
    original = {
        "early": collect_probs(models["early"], test_records, visual_bundle, audio_bundle),
        "gated": collect_probs(models["gated"], test_records, visual_bundle, audio_bundle),
    }
    video_full = collect_probs(models["video"], test_records, visual_bundle, audio_bundle)
    audio_full = collect_probs(models["audio"], test_records, visual_bundle, audio_bundle)
    original["late"] = {
        "probs": late_probs(video_full["probs"], audio_full["probs"], lam),
        "labels": video_full["labels"],
        "gate": None,
    }
    results = {
        "early": _analyse_pairs(
            _pair_outputs(models["early"], pairs["protocol_a"], test_records, visual_bundle, audio_bundle),
            _pair_outputs(models["early"], pairs["protocol_b"], test_records, visual_bundle, audio_bundle),
            original["early"], pairs,
        ),
        "gated": _analyse_pairs(
            _pair_outputs(models["gated"], pairs["protocol_a"], test_records, visual_bundle, audio_bundle),
            _pair_outputs(models["gated"], pairs["protocol_b"], test_records, visual_bundle, audio_bundle),
            original["gated"], pairs,
        ),
        "late": _analyse_pairs(
            _pair_late_outputs(models["video"], models["audio"], pairs["protocol_a"], test_records, visual_bundle, audio_bundle, lam),
            _pair_late_outputs(models["video"], models["audio"], pairs["protocol_b"], test_records, visual_bundle, audio_bundle, lam),
            original["late"], pairs,
        ),
    }
    result = {
        "stage": "Lab 9 E3 conflicting pairs",
        "seed": 1,
        "pairs": {
            "count_a": pairs["count_a"],
            "count_b": pairs["count_b"],
            "available_a": pairs["available_a"],
            "available_b": pairs["available_b"],
        },
        "late_lambda": lam,
        "late_lambda_source": "Lab 9 PDF section 9.3 requires lambda=1/2",
        "pair_manifest": str(pairs_path.relative_to(OUTPUT_ROOT.parent.parent)),
        "pair_manifest_sha256": sha256_file(pairs_path),
        "models": {
            "early": {**results["early"], "run_id": search["models"]["early"]["run_id"]},
            "gated": {**results["gated"], "run_id": search["models"]["gated"]["run_id"]},
            "late": {
                **results["late"],
                "run_id": search["models"]["late"]["run_id"],
                "component_runs": {
                    "video": search["models"]["video"]["run_id"],
                    "audio": search["models"]["audio"]["run_id"],
                },
                "run_id_note": (
                    "late fusion has no trainable fusion parameters; the formal late RUN "
                    "stores the component probabilities, and this E3 evaluation is derived "
                    "from the frozen video/audio component RUNs"
                ),
            },
        },
        "undefined_on_protocol_b": ["accuracy", "macro-F1", "ECE", "risk"],
        "cal_read": False,
    }
    save_json(ANALYSIS / "E3.json", result)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(
        ["rv", "ra", "r0"],
        [results["gated"]["protocol_b"]["rv"], results["gated"]["protocol_b"]["ra"],
         results["gated"]["protocol_b"]["r0"]],
        color=["#4c72b0", "#dd8452", "#55a868"],
    )
    axes[0].set_title("gated: protocol (b)")
    axes[1].bar(
        ["1-conf", "delta_a"],
        [results["gated"]["protocol_c"]["confidence"]["auroc"],
         results["gated"]["protocol_c"]["delta_a"]["auroc"]],
    )
    axes[1].axhline(0.5, linestyle="--", color="black")
    axes[1].set_title("gated: AUROC (chance=0.5)")
    figure.tight_layout()
    figure.savefig(ANALYSIS / "E3_summary.png", dpi=160)
    plt.close(figure)
    progress = tracker("e3_eval")
    progress.update(1)
    progress.finish()
    complete("e3_eval")
    return result


def phase_q() -> dict:
    from .lab9_common import load_lab9_config

    search = json.loads((ANALYSIS / "E1_search.json").read_text(encoding="utf-8"))
    e2 = json.loads((ANALYSIS / "E2.json").read_text(encoding="utf-8"))
    config = load_lab9_config("configs/lab9_e1.yaml")
    visual_bundle, audio_bundle = load_bundles(config)
    train_records, val_records, test_records = load_experiment_records()
    u_info = search["U"]
    if not u_info:
        raise RuntimeError("Q2 needs a parameter-matched control from E1")
    double_width = max(1, int(u_info["hidden_dim"]) * 2)
    double_config = variant_config(config, "lab9_q2_double_control", fusion=u_info["kind"], hidden_dim=double_width)
    double_result = run_feature_model(
        double_config,
        visual_bundle=visual_bundle,
        audio_bundle=audio_bundle,
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        run_name="q2_double_control",
        progress_name=None,
        seed=1,
    )
    controls = search["controls"]
    m_av = float(search["M_AV"])
    other_name = "ctrl_audio" if u_info["kind"] == "ctrl_video" else "ctrl_video"
    other_test = float(controls[other_name]["test"]["macro_f1"])
    new_gctrl = m_av - max(float(double_result["summary"]["test"]["macro_f1"]), other_test)

    models = _search_models(config, visual_bundle, audio_bundle)
    blurred = blurred_visual_bundle(test_records, config, severity=3, seed=1)
    blurred_output = collect_probs(models["gated"], test_records, blurred, audio_bundle)
    clean_output = collect_probs(models["gated"], test_records, visual_bundle, audio_bundle)
    video_clean = collect_probs(models["video"], test_records, visual_bundle, audio_bundle)
    video_blurred = collect_probs(models["video"], test_records, blurred, audio_bundle)
    q4 = {
        "severity": 3,
        "M_clean": metrics_from_collected(clean_output)["macro_f1"],
        "M_blurred": metrics_from_collected(blurred_output)["macro_f1"],
        "M_video_only_clean": metrics_from_collected(video_clean)["macro_f1"],
        "M_video_only_blurred": metrics_from_collected(video_blurred)["macro_f1"],
        "gate_clean": float(clean_output["gate"].mean()) if clean_output["gate"] is not None else None,
        "gate_blurred": float(blurred_output["gate"].mean()) if blurred_output["gate"] is not None else None,
        "M_no_video": e2["models"]["gated"]["M_no_video"],
    }
    answers = {
        "Q1": {
            "Rtilde_a": e2["models"]["gated"].get("Rtilde_a"),
            "Rtilde_v": e2["models"]["gated"].get("Rtilde_v"),
            "delta_a_mean": e2["models"]["gated"].get("delta_a_mean"),
            "delta_v_mean": e2["models"]["gated"].get("delta_v_mean"),
        },
        "Q2": {
            "original_control": u_info,
            "double_width": double_width,
            "original_G_ctrl": search["G_ctrl"],
            "new_G_ctrl": new_gctrl,
            "double_control_run": double_result["run_id"],
            "double_control_parameters": int(double_result["summary"]["num_parameters"]),
            "double_control_val_macro_f1": float(double_result["summary"]["val"]["macro_f1"]),
            "double_control_test_macro_f1": float(double_result["summary"]["test"]["macro_f1"]),
        },
        "Q3": {
            "Ra": e2["models"]["gated"].get("Ra"),
            "shuffle_delta_a_mean": e2["shuffle"]["delta_a_mean"],
            "class_change_fraction": e2["shuffle"]["class_change_fraction"],
        },
        "Q4": {
            **q4,
            "run_id": search["models"]["gated"]["run_id"],
            "blur_features": "derived from the gated run with Lab 8 blur severity 3; not a new model",
        },
        "Q5": {
            "snr": e2["snr"],
            "largest_snr_worse_than_missing": e2["largest_snr_worse_than_missing"],
            "run_id_gated": search["models"]["gated"]["run_id"],
            "run_id_gated_dropout": e2["models"]["gated_dropout"].get("run_id"),
        },
        "cal_read": False,
    }
    save_json(ANALYSIS / "Q1_Q5.json", answers)
    return answers
