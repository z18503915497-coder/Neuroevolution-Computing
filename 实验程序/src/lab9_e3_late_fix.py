# -*- coding: utf-8 -*-
"""Re-evaluate Lab 9 E3 late fusion with the PDF-required λ=1/2.

The original E3 driver used the search-selected late λ (0.1) for the late
branch, although the Lab 9 PDF section 9.3 requires λ=1/2 for E3.  This script
reuses the saved 400-pair manifest and the frozen video/audio models; it does
not resample pairs or retrain anything.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .lab9_common import (
    collect_probs,
    late_probs,
    load_bundles,
    load_experiment_records,
    load_lab9_config,
    load_run_model,
)
from .lab9_e2e3 import _analyse_pairs, _pair_late_outputs
from .lab9_progress import OUTPUT_ROOT
from .utils import load_json, save_json, sha256_file

ANALYSIS = OUTPUT_ROOT / "分析"
E3_PATH = ANALYSIS / "E3.json"
PAIRS_PATH = ANALYSIS / "E3_pairs.json"
DETAILS_PATH = ANALYSIS / "E3_late_lambda05.json"
CORRECTION_PATH = ANALYSIS / "E3_correction.json"


def main() -> dict:
    e3 = load_json(E3_PATH)
    pairs = load_json(PAIRS_PATH)
    search = load_json(ANALYSIS / "E1_search.json")
    config = load_lab9_config("configs/lab9_e3.yaml")
    visual_bundle, audio_bundle = load_bundles(config)
    _, _, test_records = load_experiment_records()
    visual_dim = int(visual_bundle["meta"]["feature_dim"])
    audio_dim = int(audio_bundle["meta"]["feature_dim"])
    video_model, _, _ = load_run_model(
        search["models"]["video"]["run_id"], config, visual_dim, audio_dim
    )
    audio_model, _, _ = load_run_model(
        search["models"]["audio"]["run_id"], config, visual_dim, audio_dim
    )
    lambda_value = 0.5
    video_full = collect_probs(video_model, test_records, visual_bundle, audio_bundle)
    audio_full = collect_probs(audio_model, test_records, visual_bundle, audio_bundle)
    original_late = {
        "probs": late_probs(video_full["probs"], audio_full["probs"], lambda_value),
        "labels": video_full["labels"],
        "gate": None,
    }
    output_a = _pair_late_outputs(
        video_model, audio_model, pairs["protocol_a"], test_records,
        visual_bundle, audio_bundle, lambda_value,
    )
    output_b = _pair_late_outputs(
        video_model, audio_model, pairs["protocol_b"], test_records,
        visual_bundle, audio_bundle, lambda_value,
    )
    new_late = _analyse_pairs(output_a, output_b, original_late, pairs)
    new_late["component_runs"] = {
        "video": search["models"]["video"]["run_id"],
        "audio": search["models"]["audio"]["run_id"],
    }
    new_late["run_id"] = search["models"]["late"]["run_id"]
    new_late["run_id_note"] = (
        "late fusion has no trainable fusion parameters; the formal late RUN "
        "stores the component probabilities, and the pair evaluation is derived "
        "from the frozen video/audio component RUNs"
    )
    old_late = e3["models"]["late"]
    old_lambda = e3.get("late_lambda")
    pair_sha = sha256_file(PAIRS_PATH)

    details = {
        "stage": "Lab 9 E3 late fusion at lambda=1/2",
        "lambda": lambda_value,
        "pair_manifest": str(PAIRS_PATH.relative_to(OUTPUT_ROOT.parent.parent)),
        "pair_manifest_sha256": pair_sha,
        "pair_counts": {"a": len(pairs["protocol_a"]), "b": len(pairs["protocol_b"])},
        "component_runs": new_late["component_runs"],
        "result": new_late,
        "protocol_a": {
            "probs": output_a["probs"].numpy().astype(float).tolist(),
            "label_i": output_a["label_i"].numpy().astype(int).tolist(),
            "label_j": output_a["label_j"].numpy().astype(int).tolist(),
        },
        "protocol_b": {
            "probs": output_b["probs"].numpy().astype(float).tolist(),
            "label_i": output_b["label_i"].numpy().astype(int).tolist(),
            "label_j": output_b["label_j"].numpy().astype(int).tolist(),
        },
        "original": {
            "probs": original_late["probs"].numpy().astype(float).tolist(),
            "labels": original_late["labels"].numpy().astype(int).tolist(),
            "clip_ids": video_full["clip_ids"],
        },
        "no_retraining": True,
        "cal_read": False,
    }
    save_json(DETAILS_PATH, details)

    e3["late_lambda"] = lambda_value
    e3["late_lambda_previous"] = old_lambda
    e3["late_lambda_source"] = (
        "Lab 9 PDF section 9.3 requires lambda=1/2 for the late-fusion E3 branch; "
        "the previous 0.1 was the search-selected lambda and was an E3 error"
    )
    e3["models"]["late"] = new_late
    e3["pair_manifest_sha256"] = pair_sha
    e3["late_correction"] = {
        "root_cause": (
            "phase_e3 passed search['late_records']['lambda_val']['lambda'] "
            "(0.1) into the late E3 branch instead of the PDF-required 0.5"
        ),
        "corrected_by": "src/lab9_e3_late_fix.py",
        "no_retraining": True,
        "no_pair_resampling": True,
        "details_file": str(DETAILS_PATH.relative_to(OUTPUT_ROOT.parent.parent)),
        "details_sha256": sha256_file(DETAILS_PATH),
    }
    save_json(E3_PATH, e3)

    correction = {
        "stage": "Lab 9 E3 late lambda correction",
        "root_cause": "E3 late used the search-selected lambda=0.1 instead of PDF 9.3 lambda=1/2",
        "before": {
            "late_lambda": old_lambda,
            "protocol_a": old_late["protocol_a"],
            "protocol_b": old_late["protocol_b"],
            "protocol_c": old_late["protocol_c"],
            "original": old_late["original"],
        },
        "after": {
            "late_lambda": lambda_value,
            "protocol_a": new_late["protocol_a"],
            "protocol_b": new_late["protocol_b"],
            "protocol_c": new_late["protocol_c"],
            "original": new_late["original"],
        },
        "pair_manifest_sha256": pair_sha,
        "pair_counts": details["pair_counts"],
        "component_runs": new_late["component_runs"],
        "no_retraining": True,
        "no_pair_resampling": True,
        "early_gated_unchanged": True,
        "cal_read": False,
    }
    save_json(CORRECTION_PATH, correction)
    print(json.dumps({"late_lambda": lambda_value,
                      "protocol_a": new_late["protocol_a"],
                      "protocol_b": new_late["protocol_b"],
                      "protocol_c": new_late["protocol_c"]},
                     ensure_ascii=False, indent=1), flush=True)
    return correction


if __name__ == "__main__":
    main()
