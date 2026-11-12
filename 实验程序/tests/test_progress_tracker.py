# -*- coding: utf-8 -*-
"""Tests for the long-training progress reporter."""
from __future__ import annotations

import json

from src.engine.progress import ProgressTracker, build_plan, mark_completed


def test_progress_plan_priority_and_resume(tmp_path):
    output_root = tmp_path / "实验结果/实验4"
    info = build_plan(
        "Lab 4",
        output_root,
        [
            {"name": "A", "steps": 100},
            {"name": "B", "steps": 300},
        ],
    )
    plan_path = info["path"]
    assert (output_root / "进度计划.json").is_file()

    clock = [0.0]
    tracker = ProgressTracker(
        plan_path,
        "A",
        clock=lambda: clock[0],
        wall_clock=lambda: 1_700_000_000.0,
        min_interval_sec=0.0,
    )
    tracker.update(50)
    snapshot = json.loads((output_root / "训练进度.json").read_text(encoding="utf-8"))
    assert snapshot["current_run"]["step"] == 50
    assert snapshot["current_run"]["percent"] == 50.0
    assert snapshot["overall_percent"] == 12.5  # 100/400 * 0.5

    tracker.finish()
    snapshot = json.loads((output_root / "训练进度.json").read_text(encoding="utf-8"))
    assert snapshot["status"] == "running"  # the whole plan is not finished yet
    assert snapshot["runs_completed"] == 1
    assert snapshot["overall_percent"] == 25.0
    assert "训练进度" in (output_root / "训练进度.txt").read_text(encoding="utf-8")
    first_started_at = snapshot["started_at"]

    mark_completed(plan_path, "A")
    clock[0] = 30.0
    resumed = ProgressTracker(
        plan_path,
        "B",
        start_step=150,
        clock=lambda: clock[0],
        wall_clock=lambda: 1_700_000_100.0,
        min_interval_sec=0.0,
    )
    snapshot = json.loads((output_root / "训练进度.json").read_text(encoding="utf-8"))
    assert snapshot["runs_completed"] == 1
    assert snapshot["overall_percent"] == 62.5  # 0.25 + 0.75 * 0.5
    assert snapshot["started_at"] == first_started_at
    assert snapshot["elapsed_sec"] >= 0
    resumed.finish()
    snapshot = json.loads((output_root / "训练进度.json").read_text(encoding="utf-8"))
    assert snapshot["status"] == "completed"
    assert snapshot["runs_completed"] == 2
    assert snapshot["overall_percent"] == 100.0


def test_progress_failure_state(tmp_path):
    output_root = tmp_path / "实验结果/实验4"
    info = build_plan("Lab 4", output_root, [{"name": "A", "steps": 10}])
    tracker = ProgressTracker(
        info["path"],
        "A",
        clock=lambda: 0.0,
        wall_clock=lambda: 0.0,
        min_interval_sec=0.0,
    )
    tracker.fail("boom")
    snapshot = json.loads((output_root / "训练进度.json").read_text(encoding="utf-8"))
    assert snapshot["status"] == "failed"
    assert snapshot["error"] == "boom"


def test_rebuilt_plan_resets_elapsed_window(tmp_path):
    output_root = tmp_path / "实验结果/实验7"
    info = build_plan("Lab 7", output_root, [{"name": "A", "steps": 10}])
    tracker = ProgressTracker(
        info["path"], "A", clock=lambda: 0.0, wall_clock=lambda: 1_700_000_000.0,
        min_interval_sec=0.0,
    )
    tracker.finish()
    build_plan("Lab 7", output_root, [{"name": "A", "steps": 10}])
    resumed = ProgressTracker(
        info["path"], "A", clock=lambda: 0.0, wall_clock=lambda: 1_700_000_100.0,
        min_interval_sec=0.0,
    )
    snapshot = json.loads((output_root / "训练进度.json").read_text(encoding="utf-8"))
    # The rebuilt plan must not inherit the old elapsed time.
    assert snapshot["elapsed_sec"] < 5.0
    resumed.finish()
