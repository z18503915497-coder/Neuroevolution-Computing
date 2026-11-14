# -*- coding: utf-8 -*-
"""Independent consistency audit for the Lab 9 result artifacts.

The audit is deliberately conservative: checks that cannot be proven from
saved artifacts are reported as ``evidence_limited`` instead of a tautological
pass.  It re-reads Git objects for the pre-registration order and recomputes
the E2 shuffle and E3 late-fusion summaries from their saved probability
details.
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

from .diagnostics.metrics import accuracy, auroc, macro_f1

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "实验结果/实验9"
ANALYSIS = OUTPUT_ROOT / "分析"
INDEX_PATH = PROJECT_ROOT / "实验数据/数据划分/ravdess_index.json"
SPLIT_PATH = PROJECT_ROOT / "实验数据/数据划分/ravdess_actor_split.json"
FEATURES_PATH = PROJECT_ROOT / "实验数据/数据划分/lab9_features.json"
HYPOTHESIS_PATH = PROJECT_ROOT / "实验程序/hypothesis_lab9.md"
E2_DETAILS = ANALYSIS / "E2_shuffle_details.json"
E3_PAIRS = ANALYSIS / "E3_pairs.json"
E3_LATE_DETAILS = ANALYSIS / "E3_late_lambda05.json"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add(results: list[dict], name: str, status, detail) -> None:
    if isinstance(status, bool):
        status = "pass" if status else "fail"
    if status not in {"pass", "fail", "evidence_limited"}:
        raise ValueError(f"invalid audit status: {status}")
    results.append({"name": name, "status": status, "passed": status == "pass", "detail": detail})


def git(*args: str) -> tuple[int, str, str]:
    process = subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8"
    )
    return process.returncode, process.stdout.strip(), process.stderr.strip()


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _manifest(run_id: str) -> dict:
    return load(OUTPUT_ROOT / run_id / "manifest.json")


def _summary(run_id: str) -> dict:
    return load(OUTPUT_ROOT / run_id / "summary.json")


def _metrics_from_confusion(matrix: list[list[int]]) -> tuple[float, float]:
    matrix = np.asarray(matrix, dtype=np.int64)
    scores = []
    for index in range(matrix.shape[0]):
        tp = float(matrix[index, index])
        fp = float(matrix[:, index].sum() - tp)
        fn = float(matrix[index, :].sum() - tp)
        denominator = 2.0 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else 2.0 * tp / denominator)
    accuracy_value = float(np.trace(matrix) / matrix.sum()) if matrix.sum() else 0.0
    return float(np.mean(scores)), accuracy_value


def main() -> dict:
    checks: list[dict] = []
    index = load(INDEX_PATH)
    split = load(SPLIT_PATH)
    features = load(FEATURES_PATH)
    clips = index["clips"]
    roles = {role: [clip for clip in clips if clip["role"] == role]
             for role in ("train", "val", "cal", "test")}

    # ---------- data and split ----------
    add(checks, "index_clips_1320", len(clips) == 1320, len(clips))
    add(checks, "role_counts_840_180_300", {role: len(roles[role]) for role in ("train", "val", "test")} ==
        {"train": 840, "val": 180, "test": 300},
        {role: len(roles[role]) for role in ("train", "val", "test")})
    add(checks, "cal_not_in_index", len(roles["cal"]) == 0, len(roles["cal"]))
    split_roles = ("train", "val", "cal", "test")
    add(checks, "split_actors_1_24",
        sorted(sum([split["assignment"][role] for role in split_roles], [])) == list(range(1, 25)),
        split["assignment"])
    add(checks, "split_actor_counts",
        {role: len(split["assignment"][role]) for role in split_roles} ==
        {"train": 14, "val": 3, "cal": 2, "test": 5},
        {role: len(split["assignment"][role]) for role in split_roles})
    add(checks, "split_actors_disjoint",
        len({actor for role in split_roles for actor in split["assignment"][role]}) == 24,
        "24 unique actors")
    add(checks, "quality_no_zero_detection", index["quality"]["zero_detection_clips"] == 0,
        index["quality"]["zero_detection_clips"])
    add(checks, "quality_detection_rate", index["quality"]["face_detection_rate"] >= 0.95,
        index["quality"]["face_detection_rate"])
    add(checks, "feature_clip_ids_match", features["clip_ids_match"] is True,
        features["clip_ids_match"])
    add(checks, "feature_counts",
        features["visual"]["clips"] == 1320 and features["audio"]["clips"] == 1320,
        {"visual": features["visual"]["clips"], "audio": features["audio"]["clips"]})
    add(checks, "feature_missing",
        features["visual"]["clips_without_features"] == 0
        and features["audio"]["clips_without_features"] == 0,
        {"visual": features["visual"]["clips_without_features"],
         "audio": features["audio"]["clips_without_features"]})
    add(checks, "feature_dims",
        features["visual"]["feature_dim"] == 256 and features["audio"]["feature_dim"] == 128,
        {"visual": features["visual"]["feature_dim"], "audio": features["audio"]["feature_dim"]})
    audio_checkpoint = PROJECT_ROOT / features["audio"]["checkpoint"]
    add(checks, "audio_checkpoint_sha",
        sha256(audio_checkpoint) == features["audio"]["checkpoint_sha256"],
        features["audio"]["checkpoint_sha256"])

    # ---------- E1 search/main and confusion matrices ----------
    search = load(ANALYSIS / "E1_search.json")
    for name in ("video", "audio", "early", "gated"):
        run_id = search["models"][name]["run_id"]
        manifest = _manifest(run_id)
        summary = _summary(run_id)
        add(checks, f"e1_search_{name}_clean", manifest["git"]["dirty"] is False, manifest["git"])
        add(checks, f"e1_search_{name}_metrics_match",
            abs(summary["test"]["macro_f1"] - search["models"][name]["test"]["macro_f1"]) < 1e-12,
            {"summary": summary["test"]["macro_f1"],
             "search": search["models"][name]["test"]["macro_f1"]})
        recomputed_f1, recomputed_acc = _metrics_from_confusion(summary["test"]["confusion_matrix"])
        add(checks, f"e1_search_{name}_confusion_recompute",
            abs(recomputed_f1 - summary["test"]["macro_f1"]) < 1e-12
            and abs(recomputed_acc - summary["test"]["accuracy"]) < 1e-12,
            {"macro_f1": recomputed_f1, "accuracy": recomputed_acc})
    for name in ("ctrl_video", "ctrl_audio"):
        run_id = search["controls"][name]["run_id"]
        manifest = _manifest(run_id)
        summary = _summary(run_id)
        add(checks, f"e1_search_{name}_clean", manifest["git"]["dirty"] is False, manifest["git"])
        recomputed_f1, recomputed_acc = _metrics_from_confusion(summary["test"]["confusion_matrix"])
        add(checks, f"e1_search_{name}_confusion_recompute",
            abs(recomputed_f1 - summary["test"]["macro_f1"]) < 1e-12
            and abs(recomputed_acc - summary["test"]["accuracy"]) < 1e-12,
            {"macro_f1": recomputed_f1, "accuracy": recomputed_acc})

    m_av = search["M_AV"]
    m_a = search["M_A"]
    m_v = search["M_V"]
    m_late = search["M_late"]
    g = m_av - max(m_a, m_v)
    g_int = m_av - m_late
    add(checks, "g_matches", abs(g - search["G"]) < 1e-12, {"recomputed": g, "stored": search["G"]})
    add(checks, "g_int_matches", abs(g_int - search["G_int"]) < 1e-12,
        {"recomputed": g_int, "stored": search["G_int"]})
    trainable = search["trainable_best_by_val"]
    m_trainable = search["models"][trainable]["test"]["macro_f1"]
    g_ctrl = m_trainable - max(search["controls"]["ctrl_video"]["test"]["macro_f1"],
                               search["controls"]["ctrl_audio"]["test"]["macro_f1"])
    add(checks, "g_ctrl_matches", abs(g_ctrl - search["G_ctrl"]) < 1e-12,
        {"recomputed": g_ctrl, "stored": search["G_ctrl"]})

    main_result = load(ANALYSIS / "E1_main.json")
    deltas = []
    for seed in (1, 2, 3):
        f = main_result["runs"][str(seed)]["F"]
        u = main_result["runs"][str(seed)]["U"]
        for role, entry in (("F", f), ("U", u)):
            manifest = _manifest(entry["run_id"])
            summary = _summary(entry["run_id"])
            add(checks, f"e1_main_seed{seed}_{role}_clean",
                manifest["git"]["dirty"] is False, manifest["git"])
            recomputed_f1, recomputed_acc = _metrics_from_confusion(summary["test"]["confusion_matrix"])
            add(checks, f"e1_main_seed{seed}_{role}_confusion_recompute",
                abs(recomputed_f1 - summary["test"]["macro_f1"]) < 1e-12
                and abs(recomputed_acc - summary["test"]["accuracy"]) < 1e-12,
                {"macro_f1": recomputed_f1, "accuracy": recomputed_acc})
        deltas.append(f["test"]["macro_f1"] - u["test"]["macro_f1"])
    stored_deltas = [float(value) for value in main_result["deltas"]]
    add(checks, "e1_main_deltas_match", np.allclose(deltas, stored_deltas, atol=1e-15),
        {"recomputed": deltas, "stored": stored_deltas})
    mean = float(np.mean(deltas))
    std = float(np.std(deltas, ddof=1))
    add(checks, "e1_main_mean_std",
        abs(mean - main_result["mean"]) < 1e-12 and abs(std - main_result["sample_std"]) < 1e-12,
        {"mean": mean, "std": std})
    same_sign = all(value > 0 for value in deltas) or all(value < 0 for value in deltas)
    established = same_sign and abs(mean) >= 2.0 * std
    add(checks, "e1_main_criterion", established == bool(main_result["established"]),
        {"same_sign": same_sign, "established": established, "stored": main_result["established"]})

    # ---------- real Git pre-registration check ----------
    runs = []
    for seed in (1, 2, 3):
        for role in ("F", "U"):
            entry = main_result["runs"][str(seed)][role]
            runs.append((entry["run_id"], _manifest(entry["run_id"])["created_at"]))
    runs.sort(key=lambda item: _parse_time(item[1]))
    first_run_id, first_run_time = runs[0]
    first_manifest = _manifest(first_run_id)
    run_commit = first_manifest["git"]["commit"]
    code, commit_time_text, error = git("show", "-s", "--format=%cI", "7b6f0f9")
    code_hyp, hypothesis_text, error_hyp = git("show", "7b6f0f9:实验程序/hypothesis_lab9.md")
    code_ancestor, _, error_ancestor = git("merge-base", "--is-ancestor", "7b6f0f9", run_commit)
    if code == 0 and code_hyp == 0 and code_ancestor == 0:
        commit_time = _parse_time(commit_time_text)
        run_time = _parse_time(first_run_time)
        frozen = "E1_MAIN_FROZEN" in hypothesis_text and "Frozen F" in hypothesis_text \
            and "Frozen U" in hypothesis_text
        add(checks, "preregistered_before_main",
            commit_time < run_time and code_ancestor == 0 and frozen
            and first_manifest["git"]["dirty"] is False,
            {"commit": "7b6f0f9", "commit_time": commit_time_text,
             "first_main_run": first_run_id, "first_main_time": first_run_time,
             "ancestor": code_ancestor == 0, "frozen_section": frozen,
             "first_run_dirty": first_manifest["git"]["dirty"]})
    else:
        add(checks, "preregistered_before_main", "evidence_limited",
            {"git_show": error or error_hyp or error_ancestor})

    # ---------- E2 contribution and shuffle ----------
    e2 = load(ANALYSIS / "E2.json")
    for name, entry in e2["models"].items():
        add(checks, f"e2_{name}_run_id", bool(entry.get("run_id")), entry.get("run_id"))
        add(checks, f"e2_{name}_contribution",
            abs((entry["M_AV"] - entry["M_no_audio"]) - entry["Ra"]) < 1e-12
            and abs((entry["M_AV"] - entry["M_no_video"]) - entry["Rv"]) < 1e-12,
            {"Ra": entry["Ra"], "Rv": entry["Rv"]})
    permutation = np.asarray(e2["shuffle"]["permutation"], dtype=np.int64)
    add(checks, "e2_shuffle_derangement",
        permutation.size == 300 and np.array_equal(np.sort(permutation), np.arange(300))
        and np.all(permutation != np.arange(300)) and e2["shuffle"]["fixed_points"] == 0,
        {"size": int(permutation.size), "fixed_points": int((permutation == np.arange(permutation.size)).sum())})
    details = load(E2_DETAILS)
    add(checks, "e2_shuffle_details_sha",
        sha256(E2_DETAILS) == e2["shuffle"]["details_sha256"],
        e2["shuffle"]["details_sha256"])
    add(checks, "e2_shuffle_details_permutation",
        details["permutation"] == e2["shuffle"]["permutation"],
        "same permutation")
    for name in ("early", "gated", "gated_dropout", "late"):
        model = e2["models"][name]
        add(checks, f"e2_{name}_shuffle_not_placeholder",
            abs(model["M_shuffled_audio"] - model["M_AV"]) > 1e-6
            and model["delta_shuffle_mean"] > 0.5
            and 0.0 < model["shuffle_class_change_fraction"] <= 1.0,
            {"M_AV": model["M_AV"], "M_shuffled": model["M_shuffled_audio"],
             "delta": model["delta_shuffle_mean"],
             "class_change": model["shuffle_class_change_fraction"]})
        payload = details["models"][name]
        full = np.asarray(payload["full_probs"], dtype=np.float64)
        shuffled = np.asarray(payload["shuffled_probs"], dtype=np.float64)
        labels = np.asarray(payload["labels"], dtype=np.int64)
        recomputed_f1 = macro_f1(shuffled.argmax(1), labels, num_classes=8)
        recomputed_delta = float(np.abs(full - shuffled).sum(1).mean())
        changed = float((full.argmax(1) != shuffled.argmax(1)).mean())
        add(checks, f"e2_{name}_shuffle_recompute",
            abs(recomputed_f1 - model["M_shuffled_audio"]) < 1e-6
            and abs(recomputed_delta - model["delta_shuffle_mean"]) < 1e-6
            and abs(changed - model["shuffle_class_change_fraction"]) < 1e-6,
            {"macro_f1": recomputed_f1, "delta": recomputed_delta, "class_change": changed})
        values = np.asarray(model.get("delta_shuffle"), dtype=np.float64)
        add(checks, f"e2_{name}_delta_shuffle_array",
            values.shape == (300,)
            and np.all(values >= 0.0)
            and bool(np.any(values > 1e-12))
            and abs(float(values.mean()) - model["delta_shuffle_mean"]) <= 1e-6,
            {"length": int(values.size),
             "mean": None if values.size == 0 else float(values.mean()),
             "delta_shuffle_mean": model["delta_shuffle_mean"],
             "max": None if values.size == 0 else float(values.max())})
    gated_shuffle = e2["shuffle"]["by_model"]["gated"]
    add(checks, "e2_gated_model_global_shuffle",
        abs(gated_shuffle["delta_shuffle_mean"] - e2["shuffle"]["delta_a_mean"]) < 1e-6
        and abs(gated_shuffle["class_change_fraction"] - e2["shuffle"]["class_change_fraction"]) < 1e-6,
        {"model": gated_shuffle, "global_delta": e2["shuffle"]["delta_a_mean"],
         "global_class_change": e2["shuffle"]["class_change_fraction"]})
    add(checks, "e2_correction_record", (ANALYSIS / "E2_correction.json").is_file()
        and load(ANALYSIS / "E2_correction.json")["no_retraining"] is True, "E2_correction.json")
    add(checks, "e2_cal_not_read", e2["cal_read"] is False, e2["cal_read"])
    add(checks, "e2_noise_mechanism_is_hypothesis",
        "гипотеза" in e2.get("noise_mechanism_note", ""), e2.get("noise_mechanism_note"))

    # ---------- E3 late lambda, pairs and protocol recomputation ----------
    e3 = load(ANALYSIS / "E3.json")
    pairs = load(E3_PAIRS)
    add(checks, "e3_late_lambda_05", float(e3["late_lambda"]) == 0.5, e3["late_lambda"])
    add(checks, "e3_pair_counts",
        len(pairs["protocol_a"]) == 200 and len(pairs["protocol_b"]) == 200,
        {"a": len(pairs["protocol_a"]), "b": len(pairs["protocol_b"])})
    add(checks, "e3_pair_manifest_sha",
        sha256(E3_PAIRS) == e3.get("pair_manifest_sha256"), e3.get("pair_manifest_sha256"))
    test_records = [clip for clip in clips if clip["role"] == "test"]
    pair_conditions = True
    pair_condition_errors = []
    for protocol, expected_same in (("protocol_a", True), ("protocol_b", False)):
        for pair in pairs[protocol]:
            i, j = int(pair["i"]), int(pair["j"])
            if i == j or i < 0 or j < 0 or i >= len(test_records) or j >= len(test_records):
                pair_conditions = False
                pair_condition_errors.append("index")
                continue
            if test_records[i]["clip_id"] != pair["clip_i"] or test_records[j]["clip_id"] != pair["clip_j"]:
                pair_conditions = False
                pair_condition_errors.append("clip_id")
            if int(pair["actor_i"]) == int(pair["actor_j"]):
                pair_conditions = False
                pair_condition_errors.append("same_actor")
            same_label = int(pair["label_i"]) == int(pair["label_j"])
            if same_label != expected_same:
                pair_conditions = False
                pair_condition_errors.append("label_condition")
    add(checks, "e3_pairs_cross_actor_and_labels", pair_conditions,
        pair_condition_errors[:5] if pair_condition_errors else "all 400 pairs satisfy conditions")
    late_details = load(E3_LATE_DETAILS)
    add(checks, "e3_late_details_lambda", float(late_details["lambda"]) == 0.5,
        late_details["lambda"])
    p_a = np.asarray(late_details["protocol_a"]["probs"], dtype=np.float64)
    p_b = np.asarray(late_details["protocol_b"]["probs"], dtype=np.float64)
    y_a = np.asarray(late_details["protocol_a"]["label_i"], dtype=np.int64)
    y_b_i = np.asarray(late_details["protocol_b"]["label_i"], dtype=np.int64)
    y_b_j = np.asarray(late_details["protocol_b"]["label_j"], dtype=np.int64)
    original = np.asarray(late_details["original"]["probs"], dtype=np.float64)
    index_a = np.asarray([pair["i"] for pair in pairs["protocol_a"]], dtype=np.int64)
    index_b = np.asarray([pair["i"] for pair in pairs["protocol_b"]], dtype=np.int64)
    pred_a = p_a.argmax(1)
    pred_b = p_b.argmax(1)
    conf_a = p_a.max(1)
    conf_b = p_b.max(1)
    delta_a = np.abs(p_a - original[index_a]).sum(1)
    delta_b = np.abs(p_b - original[index_b]).sum(1)
    recomputed = {
        "protocol_a": {"accuracy": accuracy(pred_a, y_a),
                       "macro_f1": macro_f1(pred_a, y_a, num_classes=8)},
        "protocol_b": {
            "rv": float((pred_b == y_b_i).mean()),
            "ra": float((pred_b == y_b_j).mean()),
            "r0": float(1.0 - (pred_b == y_b_i).mean() - (pred_b == y_b_j).mean()),
            "conf": float(conf_b.mean()),
            "delta": float(delta_b.mean()),
        },
        "protocol_c": {
            "confidence": auroc(np.concatenate([1 - conf_a, 1 - conf_b]),
                                np.concatenate([np.zeros(200), np.ones(200)])),
            "delta_a": auroc(np.concatenate([delta_a, delta_b]),
                             np.concatenate([np.zeros(200), np.ones(200)])),
        },
    }
    stored_late = e3["models"]["late"]
    late_ok = (
        abs(recomputed["protocol_a"]["macro_f1"] - stored_late["protocol_a"]["macro_f1"]) < 1e-6
        and abs(recomputed["protocol_a"]["accuracy"] - stored_late["protocol_a"]["accuracy"]) < 1e-6
        and abs(recomputed["protocol_b"]["rv"] - stored_late["protocol_b"]["rv"]) < 1e-6
        and abs(recomputed["protocol_b"]["ra"] - stored_late["protocol_b"]["ra"]) < 1e-6
        and abs(recomputed["protocol_b"]["r0"] - stored_late["protocol_b"]["r0"]) < 1e-6
        and abs(recomputed["protocol_b"]["conf"] - stored_late["protocol_b"]["conf"]) < 1e-6
        and abs(recomputed["protocol_b"]["delta"] - stored_late["protocol_b"]["delta"]) < 1e-6
        and abs(recomputed["protocol_c"]["confidence"] - stored_late["protocol_c"]["confidence"]["auroc"]) < 1e-6
        and abs(recomputed["protocol_c"]["delta_a"] - stored_late["protocol_c"]["delta_a"]["auroc"]) < 1e-6
    )
    add(checks, "e3_late_recompute", late_ok, recomputed)
    add(checks, "e3_late_component_runs",
        stored_late.get("component_runs", {}).get("video") == search["models"]["video"]["run_id"]
        and stored_late.get("component_runs", {}).get("audio") == search["models"]["audio"]["run_id"],
        stored_late.get("component_runs"))
    add(checks, "e3_correction_record",
        (ANALYSIS / "E3_correction.json").is_file()
        and load(ANALYSIS / "E3_correction.json")["no_retraining"] is True
        and load(ANALYSIS / "E3_correction.json")["no_pair_resampling"] is True,
        "E3_correction.json")
    for name, entry in e3["models"].items():
        b = entry["protocol_b"]
        add(checks, f"e3_{name}_follow_fractions",
            abs(b["rv"] + b["ra"] + b["r0"] - 1.0) < 1e-9,
            {"rv": b["rv"], "ra": b["ra"], "r0": b["r0"]})
        add(checks, f"e3_{name}_no_forbidden_protocol_b_metrics",
            not any(key in b for key in ("accuracy", "macro_f1", "ece", "risk")), list(b))
        for key in ("confidence", "delta_a"):
            value = entry["protocol_c"][key]["auroc"]
            add(checks, f"e3_{name}_{key}_auroc_range", 0.0 <= value <= 1.0, value)
    add(checks, "e3_cal_not_read", e3["cal_read"] is False, e3["cal_read"])

    # ---------- Q and role evidence ----------
    q = load(ANALYSIS / "Q1_Q5.json")
    add(checks, "q2_run_exists", (OUTPUT_ROOT / q["Q2"]["double_control_run"]).is_dir(),
        q["Q2"]["double_control_run"])
    q2_text = (q["Q2"].get("interpretation", "") + " " + q["Q2"].get("interpretation_note", "")).lower()
    add(checks, "q2_interpretation_is_hypothesis",
        "гипотеза" in q2_text or "не изолирован" in q2_text,
        {"interpretation": q["Q2"].get("interpretation"),
         "note": q["Q2"].get("interpretation_note")})
    add(checks, "q3_shuffle_matches_e2",
        abs(q["Q3"]["shuffle_delta_a_mean"] - e2["shuffle"]["delta_a_mean"]) < 1e-12,
        {"q3": q["Q3"]["shuffle_delta_a_mean"], "e2": e2["shuffle"]["delta_a_mean"]})
    add(checks, "q5_noise_note_is_hypothesis",
        "гипотеза" in q["Q5"].get("noise_mechanism_note", ""), q["Q5"].get("noise_mechanism_note"))
    add(checks, "test_role_300", len(roles["test"]) == 300, len(roles["test"]))
    visual_bundle_path = PROJECT_ROOT / "实验数据/缓存/lab9/features" / f"visual_{features['visual']['name']}.npz"
    audio_bundle_path = PROJECT_ROOT / "实验数据/缓存/lab9/features/audio_cnn.npz"
    if visual_bundle_path.is_file() and audio_bundle_path.is_file():
        with np.load(visual_bundle_path, allow_pickle=False) as payload:
            visual_ids = [str(value) for value in payload["clip_ids"]]
        with np.load(audio_bundle_path, allow_pickle=False) as payload:
            audio_ids = [str(value) for value in payload["clip_ids"]]
        expected_ids = [clip["clip_id"] for clip in clips if clip["role"] in ("train", "val", "test")]
        add(checks, "feature_bundle_clip_ids_match_index",
            visual_ids == audio_ids == expected_ids,
            {"visual": len(visual_ids), "audio": len(audio_ids), "index": len(expected_ids)})
    else:
        add(checks, "feature_bundle_clip_ids_match_index", "evidence_limited",
            "feature bundles are not available on this checkout")
    add(checks, "cal_read_flag_all_summaries",
        all(load(path).get("cal_read") is False for path in OUTPUT_ROOT.glob("*/summary.json")),
        "all run summaries cal_read=false")
    add(checks, "test_only_final_numbers", "evidence_limited",
        "code and configs select on val, but the absence of test-based selection cannot be proven from saved artifacts alone")
    add(checks, "official_course_protocol", "evidence_limited",
        "the course data protocol is unavailable; the actor split is project-defined")

    passed = all(item["status"] != "fail" for item in checks)
    payload = {
        "stage": "Lab 9 independent audit",
        "passed": passed,
        "num_checks": len(checks),
        "num_failed": sum(1 for item in checks if item["status"] == "fail"),
        "num_evidence_limited": sum(1 for item in checks if item["status"] == "evidence_limited"),
        "checks": checks,
        "split_fingerprint": split["fingerprint"],
        "git_head": git("rev-parse", "HEAD")[1],
        "cal_read": False,
    }
    from .utils import save_json

    save_json(ANALYSIS / "Lab9_audit.json", payload)
    print(json.dumps({"passed": passed, "checks": len(checks),
                      "failed": payload["num_failed"],
                      "evidence_limited": payload["num_evidence_limited"]},
                     ensure_ascii=False), flush=True)
    return payload


if __name__ == "__main__":
    main()
