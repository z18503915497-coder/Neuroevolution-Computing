# -*- coding: utf-8 -*-
"""Fix the per-sample delta_shuffle arrays left stale by the first correction.

The first E2 correction updated the model-level M_shuffled/delta means but the
old delta_shuffle arrays (all zeros, and missing for late) remained in E2.json.
This script recomputes the arrays from the saved full/shuffled probabilities in
E2_shuffle_details.json, in the same 300-clip order.  It does not train or run
any model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .lab9_progress import OUTPUT_ROOT
from .utils import load_json, save_json, sha256_file

ANALYSIS = OUTPUT_ROOT / "分析"
E2_PATH = ANALYSIS / "E2.json"
DETAILS_PATH = ANALYSIS / "E2_shuffle_details.json"
CORRECTION_PATH = ANALYSIS / "E2_correction.json"


def main() -> dict:
    e2 = load_json(E2_PATH)
    details = load_json(DETAILS_PATH)
    before = {}
    after = {}
    for name in ("early", "gated", "gated_dropout", "late"):
        model = e2["models"][name]
        old = model.get("delta_shuffle")
        before[name] = {
            "present": old is not None,
            "length": None if old is None else len(old),
            "all_zero": None if old is None else all(abs(float(value)) < 1e-15 for value in old),
            "mean": None if old is None else (float(np.mean(old)) if old else None),
        }
        payload = details["models"][name]
        full = np.asarray(payload["full_probs"], dtype=np.float64)
        shuffled = np.asarray(payload["shuffled_probs"], dtype=np.float64)
        if full.shape != (300, 8) or shuffled.shape != (300, 8):
            raise ValueError(f"{name}: unexpected probability shape {full.shape}/{shuffled.shape}")
        values = np.abs(full - shuffled).sum(axis=1)
        if values.shape != (300,):
            raise ValueError(f"{name}: unexpected delta shape {values.shape}")
        mean = float(values.mean())
        delta_mean = float(model["delta_shuffle_mean"])
        if abs(mean - delta_mean) > 1e-6:
            raise ValueError(
                f"{name}: array mean {mean} differs from delta_shuffle_mean {delta_mean}"
            )
        model["delta_shuffle"] = values.astype(float).tolist()
        model["delta_shuffle_array_mean"] = mean
        model["delta_shuffle_array_source"] = (
            "E2_shuffle_details.json: sum over 8 classes of |p_full - p_shuffled|, "
            "same 300-clip order; no retraining"
        )
        after[name] = {
            "length": int(values.size),
            "mean": mean,
            "min": float(values.min()),
            "max": float(values.max()),
            "non_zero": int((values > 1e-15).sum()),
        }
        print(name, before[name], "->", after[name], flush=True)
    save_json(E2_PATH, e2)

    correction = load_json(CORRECTION_PATH)
    correction["array_correction"] = {
        "root_cause": (
            "the first E2 correction updated model-level means but left the old "
            "delta_shuffle arrays (all zeros for early/gated/gated_dropout, absent "
            "for late) from the placeholder path"
        ),
        "corrected_by": "src/lab9_e2_shuffle_array_fix.py",
        "before": before,
        "after": after,
        "details_file": str(DETAILS_PATH.relative_to(OUTPUT_ROOT.parent.parent)),
        "details_sha256": sha256_file(DETAILS_PATH),
        "no_retraining": True,
        "cal_read": False,
    }
    save_json(CORRECTION_PATH, correction)
    print(json.dumps(correction["array_correction"], ensure_ascii=False, indent=1), flush=True)
    return correction["array_correction"]


if __name__ == "__main__":
    main()
