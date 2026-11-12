# -*- coding: utf-8 -*-
"""Re-measure 5000-sample generation time on frozen Lab 6 checkpoints."""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch

from .generative.distributions import get_target
from .generative.samplers import langevin_sample
from .lab6_analysis import load_model, load_run
from .utils import resolve_project_path, save_json

OUTPUT = resolve_project_path("实验结果/实验6/分析/Lab6_generation_timing.json")
REPEATS = 3
NUM_SAMPLES = 5000
WARMUP = 1


def _find_run(tag: str) -> Path:
    root = resolve_project_path("实验结果/实验6/runs")
    for summary_path in root.glob("*/summary.json"):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("tag") == tag:
            return summary_path.parent
    raise FileNotFoundError(tag)


def _sample_once(model, summary, config, target, generator):
    if summary["model_class"] == "ebm":
        samples, _ = langevin_sample(
            model,
            torch.randn((NUM_SAMPLES, 2), generator=generator),
            float(config["lab6"]["eta"]),
            float(config["lab6"]["temperature"]),
            int(config["lab6"]["langevin_steps"]),
            boundary="reflect",
            domain=target.domain,
            generator=generator,
            record_trajectory=False,
        )
        return samples
    return model.sample(NUM_SAMPLES, generator=generator)


def build_audit() -> dict:
    tags = ["e1_ebm"] + [f"e2_flow_kf{kf}" for kf in (2, 4, 8, 16)]
    tags += [f"e3_ebm_s{seed}" for seed in (1, 2, 3)]
    tags += [f"e3_flow_s{seed}" for seed in (1, 2, 3)]
    rows = []
    for tag in tags:
        run_dir = _find_run(tag)
        summary, config = load_run(run_dir)
        model, _ = load_model(summary, run_dir)
        target = get_target(str(config["lab6"]["target"]))
        for warmup_index in range(WARMUP):
            generator = torch.Generator().manual_seed(60000 + warmup_index)
            _sample_once(model, summary, config, target, generator)
        times = []
        for repeat in range(REPEATS):
            generator = torch.Generator().manual_seed(61000 + repeat)
            started = time.perf_counter()
            _sample_once(model, summary, config, target, generator)
            times.append(time.perf_counter() - started)
        rows.append(
            {
                "tag": tag,
                "run_id": summary["run_id"],
                "model_class": summary["model_class"],
                "target": summary["target"],
                "num_samples": NUM_SAMPLES,
                "old_generation_sec_5000": float(
                    summary["evaluation"]["generation_sec_5000"]
                ),
                "new_median_sec": float(statistics.median(times)),
                "new_mean_sec": float(statistics.mean(times)),
                "new_std_sec": float(statistics.stdev(times)),
                "new_repeats_sec": [float(value) for value in times],
                "warmup_runs": WARMUP,
                "repeats": REPEATS,
            }
        )
    return {
        "stage": "Lab 6 generation-time re-measurement",
        "old_protocol": (
            "one timed run during the formal evaluation, no warm-up; for EBM the "
            "record_trajectory=False bug still allocated the full trajectory, so "
            "the old time includes that overhead"
        ),
        "new_protocol": (
            "one warm-up run, then three timed repeats with fixed sampling seeds; "
            "median reported; trajectory recording disabled correctly"
        ),
        "rows": rows,
        "note": (
            "Original timings remain in the run summaries and are not overwritten; "
            "the new values are a performance audit only."
        ),
    }


def main() -> None:
    result = build_audit()
    save_json(OUTPUT, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
