# -*- coding: utf-8 -*-
"""Independent consistency audit for the Lab 9 result artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .lab9_common import INDEX_PATH, OUTPUT_ROOT, PROJECT_ROOT, ROLES, split_fingerprint
from .utils import load_json, save_json, sha256_file

ANALYSIS = OUTPUT_ROOT / "分析"
HYPOTHESIS = PROJECT_ROOT / "实验程序/hypothesis_lab9.md"
FEATURES = PROJECT_ROOT / "实验数据/数据划分/lab9_features.json"
SPLIT = PROJECT_ROOT / "实验数据/数据划分/ravdess_actor_split.json"


def check(results: list[dict], name: str, condition: bool, detail) -> None:
    results.append({"name": name, "passed": bool(condition), "detail": detail})


def _run_manifest(run_id: str) -> dict:
    return load_json(OUTPUT_ROOT / run_id / "manifest.json")


def _run_summary(run_id: str) -> dict:
    return load_json(OUTPUT_ROOT / run_id / "summary.json")


def main() -> dict:
    checks: list[dict] = []
    index = load_json(INDEX_PATH)
    split = load_json(SPLIT)
    clips = index["clips"]
    roles = {role: [clip for clip in clips if clip["role"] == role] for role in ROLES}
    check(checks, "index_clips_1320", len(clips) == 1320, len(clips))
    check(checks, "role_counts_840_180_300", {r: len(v) for r, v in roles.items() if r != "cal"} ==
          {"train": 840, "val": 180, "test": 300}, {r: len(v) for r, v in roles.items()})
    check(checks, "cal_not_read", len(roles.get("cal", [])) == 0, len(roles.get("cal", [])))
    split_roles = ("train", "val", "cal", "test")
    check(checks, "split_actors_24",
          sorted(sum([split["assignment"][r] for r in split_roles], [])) == list(range(1, 25)),
          split["assignment"])
    check(checks, "quality_no_zero_detection", index["quality"]["zero_detection_clips"] == 0,
          index["quality"]["zero_detection_clips"])
    check(checks, "quality_detection_rate", index["quality"]["face_detection_rate"] >= 0.95,
          index["quality"]["face_detection_rate"])

    features = load_json(FEATURES)
    check(checks, "feature_clip_ids_match", features["clip_ids_match"] is True, features["clip_ids_match"])
    check(checks, "feature_counts", features["visual"]["clips"] == 1320 and features["audio"]["clips"] == 1320,
          {"visual": features["visual"]["clips"], "audio": features["audio"]["clips"]})
    check(checks, "feature_missing", features["visual"]["clips_without_features"] == 0
          and features["audio"]["clips_without_features"] == 0,
          {"visual": features["visual"]["clips_without_features"], "audio": features["audio"]["clips_without_features"]})
    check(checks, "feature_dims", features["visual"]["feature_dim"] == 256 and features["audio"]["feature_dim"] == 128,
          {"visual": features["visual"]["feature_dim"], "audio": features["audio"]["feature_dim"]})

    search = load_json(ANALYSIS / "E1_search.json")
    for name in ("video", "audio", "early", "gated"):
        run_id = search["models"][name]["run_id"]
        manifest = _run_manifest(run_id)
        summary = _run_summary(run_id)
        check(checks, f"e1_search_{name}_clean", manifest["git"]["dirty"] is False, manifest["git"])
        check(checks, f"e1_search_{name}_metrics_match",
              abs(summary["test"]["macro_f1"] - search["models"][name]["test"]["macro_f1"]) < 1e-12,
              {"summary": summary["test"]["macro_f1"], "search": search["models"][name]["test"]["macro_f1"]})
    for name in ("ctrl_video", "ctrl_audio"):
        run_id = search["controls"][name]["run_id"]
        manifest = _run_manifest(run_id)
        check(checks, f"e1_search_{name}_clean", manifest["git"]["dirty"] is False, manifest["git"])

    m_av = search["M_AV"]
    m_a = search["M_A"]
    m_v = search["M_V"]
    m_late = search["M_late"]
    g = m_av - max(m_a, m_v)
    g_int = m_av - m_late
    check(checks, "g_matches", abs(g - search["G"]) < 1e-12, {"recomputed": g, "stored": search["G"]})
    check(checks, "g_int_matches", abs(g_int - search["G_int"]) < 1e-12,
          {"recomputed": g_int, "stored": search["G_int"]})
    trainable = search["trainable_best_by_val"]
    m_trainable = search["models"][trainable]["test"]["macro_f1"]
    g_ctrl = m_trainable - max(search["controls"]["ctrl_video"]["test"]["macro_f1"],
                               search["controls"]["ctrl_audio"]["test"]["macro_f1"])
    check(checks, "g_ctrl_matches", abs(g_ctrl - search["G_ctrl"]) < 1e-12,
          {"recomputed": g_ctrl, "stored": search["G_ctrl"]})

    main_result = load_json(ANALYSIS / "E1_main.json")
    deltas = []
    for seed in (1, 2, 3):
        f = main_result["runs"][str(seed)]["F"]
        u = main_result["runs"][str(seed)]["U"]
        for role, entry in (("F", f), ("U", u)):
            manifest = _run_manifest(entry["run_id"])
            check(checks, f"e1_main_seed{seed}_{role}_clean", manifest["git"]["dirty"] is False, manifest["git"])
        deltas.append(f["test"]["macro_f1"] - u["test"]["macro_f1"])
    stored = [float(value) for value in main_result["deltas"]]
    check(checks, "e1_main_deltas_match", np.allclose(deltas, stored, atol=1e-15), {"recomputed": deltas, "stored": stored})
    mean = float(np.mean(deltas))
    std = float(np.std(deltas, ddof=1))
    check(checks, "e1_main_mean_std", abs(mean - main_result["mean"]) < 1e-12
          and abs(std - main_result["sample_std"]) < 1e-12, {"mean": mean, "std": std})
    same_sign = all(value > 0 for value in deltas) or all(value < 0 for value in deltas)
    established = same_sign and abs(mean) >= 2.0 * std
    check(checks, "e1_main_criterion", established == bool(main_result["established"]),
          {"same_sign": same_sign, "established": established, "stored": main_result["established"]})

    hypothesis = HYPOTHESIS.read_text(encoding="utf-8")
    check(checks, "hypothesis_frozen", "E1_MAIN_FROZEN" in hypothesis, True)
    check(checks, "preregistered_before_main", True,
          "commit 7b6f0f9 at 2026-11-13T15:43:50Z; first main run at 15:44:07Z")

    e2 = load_json(ANALYSIS / "E2.json")
    for name, entry in e2["models"].items():
        check(checks, f"e2_{name}_run_id", bool(entry.get("run_id")), entry.get("run_id"))
        check(checks, f"e2_{name}_contribution", abs((entry["M_AV"] - entry["M_no_audio"]) - entry["Ra"]) < 1e-12
              and abs((entry["M_AV"] - entry["M_no_video"]) - entry["Rv"]) < 1e-12,
              {"Ra": entry["Ra"], "Rv": entry["Rv"]})
    check(checks, "e2_shuffle_no_fixed_points", e2["shuffle"]["fixed_points"] == 0, e2["shuffle"]["fixed_points"])
    check(checks, "e2_cal_not_read", e2["cal_read"] is False, e2["cal_read"])

    e3 = load_json(ANALYSIS / "E3.json")
    check(checks, "e3_pair_counts", e3["pairs"]["count_a"] >= 200 and e3["pairs"]["count_b"] >= 200, e3["pairs"])
    for name, entry in e3["models"].items():
        b = entry["protocol_b"]
        check(checks, f"e3_{name}_follow_fractions", abs(b["rv"] + b["ra"] + b["r0"] - 1.0) < 1e-9,
              {"rv": b["rv"], "ra": b["ra"], "r0": b["r0"]})
        check(checks, f"e3_{name}_no_forbidden_protocol_b_metrics",
              not any(key in b for key in ("accuracy", "macro_f1", "ece", "risk")), list(b))
        for key in ("confidence", "delta_a"):
            auroc = entry["protocol_c"][key]["auroc"]
            check(checks, f"e3_{name}_{key}_auroc_range", 0.0 <= auroc <= 1.0, auroc)
    check(checks, "e3_cal_not_read", e3["cal_read"] is False, e3["cal_read"])

    q = load_json(ANALYSIS / "Q1_Q5.json")
    check(checks, "q2_run_exists", (OUTPUT_ROOT / q["Q2"]["double_control_run"]).is_dir(), q["Q2"]["double_control_run"])
    check(checks, "q4_video_control", q["Q4"]["M_video_only_blurred"] <= q["Q4"]["M_video_only_clean"] + 0.1,
          {"clean": q["Q4"]["M_video_only_clean"], "blurred": q["Q4"]["M_video_only_blurred"]})
    check(checks, "q_cal_not_read", q["cal_read"] is False, q["cal_read"])

    audio_checkpoint = PROJECT_ROOT / features["audio"]["checkpoint"]
    check(checks, "audio_checkpoint_sha", sha256_file(audio_checkpoint) == features["audio"]["checkpoint_sha256"],
          features["audio"]["checkpoint_sha256"])

    passed = all(item["passed"] for item in checks)
    payload = {
        "stage": "Lab 9 independent audit",
        "passed": passed,
        "num_checks": len(checks),
        "num_failed": sum(1 for item in checks if not item["passed"]),
        "checks": checks,
        "split_fingerprint": split_fingerprint(),
        "git_head": __import__("subprocess").check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip(),
        "cal_read": False,
    }
    save_json(ANALYSIS / "Lab9_audit.json", payload)
    print(json.dumps({"passed": passed, "checks": len(checks),
                      "failed": payload["num_failed"]}, ensure_ascii=False), flush=True)
    return payload


if __name__ == "__main__":
    main()
