from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from src.data.synthetic_sequence import prepare_dataset

PROGRAM_ROOT = Path(__file__).resolve().parents[1]


def test_lab3_training_smoke_and_resume(tmp_path):
    data_root = tmp_path / "data"
    prepare_dataset(
        data_root / "lab3_needle",
        task="needle",
        train_max=8,
        base_seed=7,
        train_seeds=[1],
        train_per_length=2,
        val_count=4,
        cal_count=2,
        test_count=4,
        test_lengths=[8, 16],
    )
    runs_root = tmp_path / "runs"
    base = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "src.train_lab3",
        "--config",
        "configs/lab3_e1.yaml",
        "--set",
        f"data.root={data_root}",
        "--set",
        "lab3.train_max=8",
        "--set",
        "model.max_len=8",
        "--set",
        "model.depth=1",
        "--set",
        "train.batch_size=2",
        "--set",
        "train.log_every_steps=1",
        "--set",
        f"experiment.output_root={runs_root}",
        "--set",
        "experiment.name=lab3_smoke_test",
    ]
    first = subprocess.run(base + ["--set", "train.steps=2"], cwd=PROGRAM_ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert first.returncode == 0, first.stdout[-2000:] + first.stderr[-2000:]
    run_dirs = [path for path in runs_root.iterdir() if path.is_dir()]
    assert len(run_dirs) == 1
    summary = json.loads((run_dirs[0] / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["steps"] == 2 and summary["stop_step"] == 2

    second = subprocess.run(
        base + ["--set", "train.steps=4", f"--resume-from={run_dirs[0]}"],
        cwd=PROGRAM_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    assert second.returncode == 0, second.stdout[-2000:] + second.stderr[-2000:]
    run_dirs = [path for path in runs_root.iterdir() if path.is_dir()]
    assert len(run_dirs) == 2
    resumed = max(run_dirs, key=lambda path: path.stat().st_mtime)
    summary = json.loads((resumed / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["steps"] == 4 and summary["start_step"] == 2 and summary["stop_step"] == 4
    assert summary["resume_from"] is not None
