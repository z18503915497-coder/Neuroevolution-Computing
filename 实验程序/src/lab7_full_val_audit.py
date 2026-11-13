# -*- coding: utf-8 -*-
"""Deterministic read-only full-validation L_simple for frozen Lab 7 checkpoints."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .diffusion.forward import q_sample
from .diffusion.objectives import epsilon_mse
from .lab7_analysis import data_from_config, load_model, load_run, schedule_from_config, target_from_config
from .utils import resolve_project_path, save_json

ANALYSIS = resolve_project_path("实验结果/实验7/分析")
OUTPUT = ANALYSIS / "Lab7_full_val_lsimple.json"
TAGS = ["e1_linear", "e1_cosine", "e3_cosine_s1", "e3_cosine_s2", "e3_cosine_s3",
        "e3_linear_s1", "e3_linear_s2", "e3_linear_s3", "q1_T5000"]


def _find_run(tag: str) -> Path:
    root = resolve_project_path("实验结果/实验7/runs")
    for path in root.glob("*/summary.json"):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("tag") == tag:
            return path.parent
    raise FileNotFoundError(tag)


def build_audit() -> dict:
    rows = []
    for tag in TAGS:
        run_dir = _find_run(tag)
        summary, config = load_run(run_dir)
        schedule = schedule_from_config(config)
        target = target_from_config(config)
        data = data_from_config(config, target)
        standardizer = data["datasets"]["standardizer"]
        val = standardizer.standardize(data["datasets"]["splits"]["val"]).float()
        model, _ = load_model(summary, run_dir)
        t_grid = sorted(
            set([1, schedule.T] + [max(1, int(round(x))) for x in np.geomspace(1, schedule.T, 18)])
        )
        values = []
        with torch.no_grad():
            for t in t_grid:
                t_tensor = torch.full((val.shape[0],), int(t), dtype=torch.long)
                noise = torch.randn(
                    val.shape, generator=torch.Generator().manual_seed(2000 + int(t))
                )
                x_t, _ = q_sample(val, t_tensor, schedule, noise=noise)
                values.append(float(epsilon_mse(model(x_t, t_tensor), noise).item()))
        rows.append(
            {
                "tag": tag,
                "run_id": summary["run_id"],
                "probe_512_val_loss": summary["final_val_loss"],
                "full_val_lsimple": float(np.mean(values)),
                "num_val_points": int(val.shape[0]),
                "t_grid": t_grid,
                "protocol": (
                    "all 5000 val points, fixed t grid of 20 values including 1 and T, "
                    "fixed noise per t; deterministic read-only evaluation"
                ),
            }
        )
    return {
        "stage": "Lab 7 full-validation L_simple audit",
        "note": (
            "Training-time final_val_loss is a fixed 512-point probe with fixed t/noise; "
            "these full-val values are a separate deterministic audit and do not "
            "overwrite the historical training records."
        ),
        "rows": rows,
    }


def main() -> None:
    save_json(OUTPUT, build_audit())
    print(json.dumps(json.loads(OUTPUT.read_text(encoding="utf-8")), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
