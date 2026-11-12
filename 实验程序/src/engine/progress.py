# -*- coding: utf-8 -*-
"""Lightweight training progress reporting for long Lab 4-9 runs.

The tracker only observes step counters; it never touches the RNG, the
optimizer or the training order.  Files are written atomically at most once
per ``min_interval_sec`` (default 60 s).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


def _format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds != seconds:
        return "—"
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours} 小时 {minutes} 分"
    if minutes:
        return f"{minutes} 分 {secs} 秒"
    return f"{secs} 秒"


class ProgressTracker:
    def __init__(
        self,
        plan_path: str | Path,
        run_name: str,
        *,
        start_step: int = 0,
        min_interval_sec: float = 60.0,
        step_interval: int = 100,
        clock=time.monotonic,
        wall_clock=time.time,
    ):
        self.plan_path = Path(plan_path)
        self.plan = json.loads(self.plan_path.read_text(encoding="utf-8"))
        self.lab = str(self.plan.get("lab", "Lab"))
        self.output_root = Path(self.plan["output_root"])
        self.state_path = self.output_root / "训练进度.json"
        self.text_path = self.output_root / "训练进度.txt"
        self.run_name = str(run_name)
        self.min_interval_sec = float(min_interval_sec)
        self.step_interval = int(step_interval)
        self._clock = clock
        self._wall_clock = wall_clock

        self.runs = list(self.plan.get("runs", []))
        self.weights = [float(run.get("weight", run.get("steps", 1))) for run in self.runs]
        self.total_weight = sum(self.weights) or 1.0
        self.completed_names = set(self.plan.get("completed", []))
        self.current_index = next(
            (index for index, run in enumerate(self.runs) if str(run["name"]) == self.run_name),
            None,
        )
        if self.current_index is None:
            raise ValueError(f"run {self.run_name!r} is not in the progress plan")
        self.current_steps = int(self.runs[self.current_index].get("steps", 0))
        self.current_step = max(0, min(int(start_step), self.current_steps))
        self.completed_weight = sum(
            weight for run, weight in zip(self.runs, self.weights) if str(run["name"]) in self.completed_names
        )
        self.status = "running"
        self.error = None
        self._last_write = 0.0
        self._last_step = -1
        self._started_at = self._restore_started_at()
        self._start_monotonic = self._clock()
        self.write(force=True)

    def _restore_started_at(self) -> str:
        if self.state_path.is_file():
            try:
                previous = json.loads(self.state_path.read_text(encoding="utf-8"))
                if previous.get("lab") == self.lab and previous.get("started_at"):
                    return str(previous["started_at"])
            except (json.JSONDecodeError, OSError):
                pass
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self._wall_clock()))

    def _elapsed_sec(self) -> float:
        """Wall-clock time since the plan started, across all phase processes."""
        try:
            started = time.mktime(time.strptime(self._started_at, "%Y-%m-%d %H:%M:%S"))
            return max(0.0, self._wall_clock() - started)
        except (ValueError, OverflowError):
            return max(0.0, self._clock() - self._start_monotonic)

    def _overall_fraction(self) -> float:
        fraction = 0.0
        if self.total_weight > 0:
            current = 0.0 if self.run_name in self.completed_names else self._current_weight_done()
            fraction = (self.completed_weight + current) / self.total_weight
        return max(0.0, min(1.0, fraction))

    def _current_weight_done(self) -> float:
        weight = self.weights[self.current_index]
        ratio = self.current_step / self.current_steps if self.current_steps > 0 else 0.0
        return weight * max(0.0, min(1.0, ratio))

    def _eta_sec(self) -> float | None:
        fraction = self._overall_fraction()
        if fraction <= 0.0 or self.status != "running":
            return None
        elapsed = self._elapsed_sec()
        return elapsed * (1.0 - fraction) / fraction

    def _snapshot(self) -> dict:
        fraction = self._overall_fraction()
        completed_runs = len(self.completed_names)
        if self.status == "completed" and self.run_name not in self.completed_names:
            completed_runs += 1
        run_ratio = self.current_step / self.current_steps if self.current_steps > 0 else 0.0
        return {
            "lab": self.lab,
            "status": self.status,
            "error": self.error,
            "started_at": self._started_at,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self._wall_clock())),
            "current_run": {
                "name": self.run_name,
                "step": int(self.current_step),
                "total_steps": int(self.current_steps),
                "percent": round(100.0 * run_ratio, 2),
            },
            "runs_completed": int(completed_runs),
            "runs_total": len(self.runs),
            "overall_percent": round(100.0 * fraction, 2),
            "elapsed_sec": round(self._elapsed_sec(), 1),
            "eta_sec": None if self._eta_sec() is None else round(self._eta_sec(), 1),
            "eta_note": "估计，按当前实测速度动态更新",
            "plan": self.runs,
        }

    def _text(self, snapshot: dict) -> str:
        status_map = {
            "running": "运行中",
            "completed": "已完成",
            "failed": "失败",
            "interrupted": "中断",
        }
        current = snapshot["current_run"]
        lines = [
            f"{self.lab} 训练进度",
            f"状态：{status_map.get(snapshot['status'], snapshot['status'])}",
            f"当前运行：{current['name']}（第 {current['step']} / {current['total_steps']} 步，{current['percent']:.1f}%）",
            f"已完成运行：{snapshot['runs_completed']} / {snapshot['runs_total']}",
            f"总进度：{snapshot['overall_percent']:.1f}%",
            f"已耗时：{_format_duration(snapshot['elapsed_sec'])}",
            f"预计剩余：{_format_duration(snapshot['eta_sec'])}（{snapshot['eta_note']}）",
            f"更新时间：{snapshot['updated_at']}",
        ]
        if snapshot.get("error"):
            lines.append(f"错误：{snapshot['error']}")
        return "\n".join(lines) + "\n"

    def _atomic_write(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)

    def write(self, force: bool = False) -> None:
        now = self._clock()
        if not force and now - self._last_write < self.min_interval_sec:
            return
        snapshot = self._snapshot()
        self._atomic_write(self.state_path, json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n")
        self._atomic_write(self.text_path, self._text(snapshot))
        self._last_write = now

    def update(self, step: int) -> None:
        self.current_step = max(0, min(int(step), self.current_steps))
        step_triggered = (
            self.current_step == self.current_steps
            or self.current_step - self._last_step >= self.step_interval
        )
        if step_triggered:
            self._last_step = self.current_step
            self.write(force=True)
        else:
            self.write()

    def finish(self) -> None:
        self.current_step = self.current_steps
        if self.run_name not in self.completed_names:
            self.completed_names.add(self.run_name)
            self.completed_weight += self.weights[self.current_index]
        all_done = all(str(run["name"]) in self.completed_names for run in self.runs)
        self.status = "completed" if all_done else "running"
        self.write(force=True)

    def fail(self, error: str) -> None:
        self.status = "failed"
        self.error = str(error)
        self.write(force=True)

    def interrupt(self) -> None:
        self.status = "interrupted"
        self.write(force=True)


def build_plan(lab: str, output_root: str | Path, runs: list[dict]) -> dict:
    """Build a plan file; ``runs`` entries need name, steps and an optional weight."""
    output_root = Path(output_root)
    plan = {
        "lab": str(lab),
        "output_root": str(output_root),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "completed": [],
        "runs": [
            {
                "name": str(run["name"]),
                "steps": int(run["steps"]),
                "weight": float(run.get("weight", run["steps"])),
            }
            for run in runs
        ],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    # A rebuilt plan starts a new progress window; stale state from superseded
    # runs must not leak into elapsed time or ETA.
    for stale in ("训练进度.json", "训练进度.txt"):
        stale_path = output_root / stale
        if stale_path.exists():
            stale_path.unlink()
    path = output_root / "进度计划.json"
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"path": str(path), "plan": plan}


def mark_completed(plan_path: str | Path, run_name: str) -> None:
    path = Path(plan_path)
    plan = json.loads(path.read_text(encoding="utf-8"))
    completed = list(plan.get("completed", []))
    if run_name not in completed:
        completed.append(str(run_name))
    plan["completed"] = completed
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
