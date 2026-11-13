# -*- coding: utf-8 -*-
"""One weighted progress plan for the whole Lab 9 pipeline."""
from __future__ import annotations

from pathlib import Path

from .engine.progress import ProgressTracker, build_plan, mark_completed

PROGRAM_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PROGRAM_ROOT.parent
OUTPUT_ROOT = PROJECT_ROOT / "实验结果/实验9"

STEPS_PER_EPOCH = 14  # 840 train clips / batch 64
FUSION_STEPS = 50 * STEPS_PER_EPOCH
AUDIO_STEPS = 30 * 53  # 840 train clips / batch 16


CAL_ACTORS = {7, 24}


def _runs() -> list[dict]:
    runs = []
    for actor in range(1, 25):
        runs.append({"name": f"download_actor_{actor:02d}", "steps": 1, "weight": 1})
    for actor in range(1, 25):
        if actor in CAL_ACTORS:
            continue
        # Calibrated from the measured 44 s per actor (60 clips).
        runs.append({"name": f"preprocess_actor_{actor:02d}", "steps": 60, "weight": 48})
    runs.append({"name": "visual_features", "steps": 1320, "weight": 70})
    runs.append({"name": "audio_cnn_train", "steps": AUDIO_STEPS, "weight": 360})
    runs.append({"name": "audio_features", "steps": 1320, "weight": 35})
    for name in ("video", "audio", "early", "gated", "ctrl_video", "ctrl_audio"):
        runs.append({"name": f"e1_search_{name}", "steps": FUSION_STEPS, "weight": 60})
    for seed in (1, 2, 3):
        for role in ("F", "U"):
            runs.append(
                {"name": f"e1_main_{role}_seed{seed}", "steps": FUSION_STEPS, "weight": 60}
            )
    runs.append({"name": "e2_gated_dropout", "steps": FUSION_STEPS, "weight": 60})
    runs.append({"name": "e2_eval", "steps": 1, "weight": 120})
    runs.append({"name": "e3_eval", "steps": 1, "weight": 60})
    return runs


def ensure_plan() -> Path:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_ROOT / "进度计划.json"
    if not path.is_file():
        info = build_plan("Lab 9", OUTPUT_ROOT, _runs())
        return Path(info["path"])
    return path


def tracker(run_name: str, *, start_step: int = 0) -> ProgressTracker:
    return ProgressTracker(
        ensure_plan(),
        run_name,
        start_step=int(start_step),
        min_interval_sec=60.0,
        step_interval=100,
    )


def complete(run_name: str) -> None:
    plan = ensure_plan()
    mark_completed(plan, run_name)


def total_runs() -> int:
    import json

    plan = json.loads(ensure_plan().read_text(encoding="utf-8"))
    return len(plan.get("runs", []))
