# -*- coding: utf-8 -*-
"""Correct the Lab 9 E2 per-model shuffle summaries without retraining.

Root cause: ``_evaluate_all`` passed the full-data probabilities as the
``probs_shuffled_audio`` argument, so every model reported
``M_shuffled_audio = M_AV`` and ``delta_shuffle_mean = 0``.  The global shuffle
was computed separately for the gated model.  This script recomputes the
shuffle branch for every saved model with one fixed derangement (seed 1) and
the same test clips, then writes the corrected E2.json and a before/after
correction record.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .diagnostics.contribution import class_change_fraction, contribution_summary
from .diagnostics.metrics import macro_f1
from .lab9_common import (
    collect_mixed_probs,
    collect_probs,
    late_probs,
    load_bundles,
    load_clips,
    load_lab9_config,
    load_run_model,
    metrics_from_collected,
)
from .lab9_progress import OUTPUT_ROOT
from .multimodal.pairs import derangement, verify_derangement
from .utils import load_json, save_json, sha256_file

ANALYSIS = OUTPUT_ROOT / "分析"
E2_PATH = ANALYSIS / "E2.json"
DETAILS_PATH = ANALYSIS / "E2_shuffle_details.json"
CORRECTION_PATH = ANALYSIS / "E2_correction.json"


def _shuffle_metrics(full_probs, shuffled_probs, labels):
    return {
        "M_shuffled_audio": macro_f1(
            shuffled_probs.argmax(-1).numpy(), labels.numpy(), num_classes=8
        ),
        "delta_shuffle_mean": float((full_probs - shuffled_probs).abs().sum(-1).mean()),
        "shuffle_class_change_fraction": class_change_fraction(full_probs, shuffled_probs),
    }


def main() -> dict:
    e2 = load_json(E2_PATH)
    old_models = {
        name: {
            "M_AV": e2["models"][name].get("M_AV"),
            "M_shuffled_audio": e2["models"][name].get("M_shuffled_audio"),
            "delta_shuffle_mean": e2["models"][name].get("delta_shuffle_mean"),
            "class_change_fraction": e2["models"][name].get("shuffle_class_change_fraction"),
        }
        for name in ("early", "gated", "gated_dropout", "late")
    }
    old_global = dict(e2.get("shuffle", {}))
    search = load_json(ANALYSIS / "E1_search.json")
    config = load_lab9_config("configs/lab9_e2.yaml")
    visual_bundle, audio_bundle = load_bundles(config)
    test_records = load_clips(roles=("test",), require_complete=True)
    labels = torch.tensor([int(record["label"]) for record in test_records], dtype=torch.long)
    permutation = derangement(len(test_records), seed=1)
    verify_derangement(permutation)
    shuffled_records = [test_records[int(index)] for index in permutation]

    visual_dim = int(visual_bundle["meta"]["feature_dim"])
    audio_dim = int(audio_bundle["meta"]["feature_dim"])
    models = {}
    for name in ("early", "gated"):
        models[name], _, _ = load_run_model(
            search["models"][name]["run_id"], config, visual_dim, audio_dim
        )
    models["gated_dropout"], _, _ = load_run_model(
        e2["models"]["gated_dropout"]["run_id"], config, visual_dim, audio_dim
    )
    video_model, _, _ = load_run_model(
        search["models"]["video"]["run_id"], config, visual_dim, audio_dim
    )
    audio_model, _, _ = load_run_model(
        search["models"]["audio"]["run_id"], config, visual_dim, audio_dim
    )

    run_ids = {
        "early": search["models"]["early"]["run_id"],
        "gated": search["models"]["gated"]["run_id"],
        "gated_dropout": e2["models"]["gated_dropout"]["run_id"],
        "late": search["models"]["late"]["run_id"],
    }
    full_by_model = {}
    shuffled_by_model = {}
    details = {
        "stage": "Lab 9 E2 shuffle details",
        "seed": 1,
        "permutation": permutation.astype(int).tolist(),
        "clip_ids": [record["clip_id"] for record in test_records],
        "models": {},
        "cal_read": False,
    }
    for name in ("early", "gated", "gated_dropout"):
        model = models[name]
        full = collect_probs(model, test_records, visual_bundle, audio_bundle)
        shuffled = collect_mixed_probs(
            model, test_records, shuffled_records, visual_bundle, audio_bundle
        )
        full_by_model[name] = full
        shuffled_by_model[name] = shuffled
        metrics = _shuffle_metrics(full["probs"], shuffled["probs"], full["labels"])
        e2["models"][name].update(metrics)
        e2["models"][name]["shuffle_seed"] = 1
        e2["models"][name]["shuffle_run_id"] = run_ids[name]
        details["models"][name] = {
            "run_id": run_ids[name],
            "full_probs": full["probs"].numpy().astype(float).tolist(),
            "shuffled_probs": shuffled["probs"].numpy().astype(float).tolist(),
            "labels": full["labels"].numpy().astype(int).tolist(),
            **metrics,
        }
        print(name, metrics, flush=True)

    # Late fusion: same λ as E2 (0.1 from the search), video of i + audio of π(i).
    lam = float(e2["late_lambda"])
    video_full = collect_probs(video_model, test_records, visual_bundle, audio_bundle)
    audio_shuffled = collect_probs(audio_model, shuffled_records, visual_bundle, audio_bundle)
    audio_full = collect_probs(audio_model, test_records, visual_bundle, audio_bundle)
    late_full_probs = late_probs(video_full["probs"], audio_full["probs"], lam)
    late_shuffled_probs = late_probs(video_full["probs"], audio_shuffled["probs"], lam)
    late_metrics = _shuffle_metrics(late_full_probs, late_shuffled_probs, labels)
    e2["models"]["late"].update(late_metrics)
    e2["models"]["late"]["shuffle_seed"] = 1
    e2["models"]["late"]["shuffle_run_id"] = run_ids["late"]
    details["models"]["late"] = {
        "run_id": run_ids["late"],
        "component_runs": {
            "video": search["models"]["video"]["run_id"],
            "audio": search["models"]["audio"]["run_id"],
        },
        "full_probs": late_full_probs.numpy().astype(float).tolist(),
        "shuffled_probs": late_shuffled_probs.numpy().astype(float).tolist(),
        "labels": labels.numpy().astype(int).tolist(),
        **late_metrics,
    }
    print("late", late_metrics, flush=True)

    gated = e2["models"]["gated"]
    e2["shuffle"] = {
        "seed": 1,
        "fixed_points": 0,
        "permutation": permutation.astype(int).tolist(),
        "clip_ids": [record["clip_id"] for record in test_records],
        "delta_a_mean": gated["delta_shuffle_mean"],
        "class_change_fraction": gated["shuffle_class_change_fraction"],
        "by_model": {
            name: {
                "M_shuffled_audio": e2["models"][name]["M_shuffled_audio"],
                "delta_shuffle_mean": e2["models"][name]["delta_shuffle_mean"],
                "class_change_fraction": e2["models"][name]["shuffle_class_change_fraction"],
                "run_id": run_ids[name],
            }
            for name in ("early", "gated", "gated_dropout", "late")
        },
        "details_file": str(DETAILS_PATH.relative_to(OUTPUT_ROOT.parent.parent)),
        "details_sha256": None,
        "note": (
            "one derangement (seed 1) applied to the audio features of the same "
            "test clips for every model; global fields are the gated model"
        ),
    }
    save_json(DETAILS_PATH, details)
    e2["shuffle"]["details_sha256"] = sha256_file(DETAILS_PATH)
    e2["shuffle_correction"] = {
        "root_cause": (
            "_evaluate_all passed full-data probabilities as the shuffled-audio "
            "argument; the global shuffle was computed separately for gated only"
        ),
        "corrected_by": "src/lab9_e2_shuffle_fix.py",
        "no_retraining": True,
        "runs_preserved": run_ids,
    }
    save_json(E2_PATH, e2)

    correction = {
        "stage": "Lab 9 E2 shuffle correction",
        "root_cause": (
            "model-level _evaluate_all received full['probs'] as a placeholder "
            "for probs_shuffled_audio; only the gated global shuffle was real"
        ),
        "before": {
            "models": old_models,
            "global_delta_a_mean": old_global.get("delta_a_mean"),
            "global_class_change_fraction": old_global.get("class_change_fraction"),
        },
        "after": {
            name: {
                "M_shuffled_audio": e2["models"][name]["M_shuffled_audio"],
                "delta_shuffle_mean": e2["models"][name]["delta_shuffle_mean"],
                "class_change_fraction": e2["models"][name]["shuffle_class_change_fraction"],
                "run_id": run_ids[name],
            }
            for name in ("early", "gated", "gated_dropout", "late")
        },
        "permutation_seed": 1,
        "permutation_fixed_points": 0,
        "permutation_sha256": sha256_file(DETAILS_PATH),
        "no_retraining": True,
        "cal_read": False,
    }
    save_json(CORRECTION_PATH, correction)
    print(json.dumps(correction, ensure_ascii=False, indent=1)[:3000], flush=True)
    return correction


if __name__ == "__main__":
    main()
