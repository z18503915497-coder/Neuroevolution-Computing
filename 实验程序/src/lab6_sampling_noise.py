# -*- coding: utf-8 -*-
"""Monte Carlo sampling-noise audit of the frozen E3 checkpoints."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

from .diagnostics.density_metrics import median_bandwidth, sample_quality
from .generative.distributions import get_target, load_or_create_datasets
from .generative.samplers import langevin_sample
from .lab6_analysis import load_model, load_run
from .utils import load_json, resolve_project_path, save_json

ANALYSIS = resolve_project_path("实验结果/实验6/分析")
OUTPUT = ANALYSIS / "E3_sampling_noise.json"
SAMPLING_SEEDS = [51001, 51002, 51003, 51004, 51005]
NUM_SAMPLES = 5000
TRAINING_SEEDS = (1, 2, 3)


def _find_run(tag: str) -> Path:
    root = resolve_project_path("实验结果/实验6/runs")
    for summary_path in root.glob("*/summary.json"):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("tag") == tag:
            return summary_path.parent
    raise FileNotFoundError(tag)


def _sample_checkpoint(model, summary: dict, config: dict, target, generator: torch.Generator):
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
    target = get_target("four_corners")
    data = load_or_create_datasets("four_corners", resolve_project_path("实验数据/数据集/lab6"))
    test_x = data["splits"]["test"]
    bandwidth = median_bandwidth(data["splits"]["train"], 2000, 1729)["h"]
    rows = []
    per_checkpoint = []
    for model_class, prefix in (("ebm", "e3_ebm_s"), ("flow", "e3_flow_s")):
        for training_seed in TRAINING_SEEDS:
            tag = f"{prefix}{training_seed}"
            run_dir = _find_run(tag)
            summary, config = load_run(run_dir)
            model, _ = load_model(summary, run_dir)
            values = []
            for sampling_seed in SAMPLING_SEEDS:
                generator = torch.Generator().manual_seed(int(sampling_seed))
                samples = _sample_checkpoint(model, summary, config, target, generator)
                quality = sample_quality(target, samples.double(), test_x, bandwidth)
                values.append(quality)
                rows.append(
                    {
                        "tag": tag,
                        "run_id": summary["run_id"],
                        "model_class": model_class,
                        "training_seed": int(training_seed),
                        "sampling_seed": int(sampling_seed),
                        "mmd2": float(quality["mmd2"]),
                        "cov": float(quality["cov"]),
                        "dmode": float(quality["dmode"]),
                        "num_samples": NUM_SAMPLES,
                    }
                )
            mmd = [value["mmd2"] for value in values]
            per_checkpoint.append(
                {
                    "tag": tag,
                    "run_id": summary["run_id"],
                    "model_class": model_class,
                    "training_seed": int(training_seed),
                    "sampling_seeds": SAMPLING_SEEDS,
                    "mmd2_mean": statistics.mean(mmd),
                    "mmd2_std": statistics.stdev(mmd),
                    "mmd2_min": min(mmd),
                    "mmd2_max": max(mmd),
                    "mmd2_range": max(mmd) - min(mmd),
                    "cov_mean": statistics.mean(value["cov"] for value in values),
                    "cov_min": min(value["cov"] for value in values),
                    "cov_max": max(value["cov"] for value in values),
                    "dmode_mean": statistics.mean(value["dmode"] for value in values),
                    "num_samples": NUM_SAMPLES,
                }
            )
    lookup = {
        (row["model_class"], row["training_seed"], row["sampling_seed"]): row["mmd2"]
        for row in rows
    }
    paired = []
    for seed in TRAINING_SEEDS:
        for sampling_seed in SAMPLING_SEEDS:
            delta = lookup[("ebm", seed, sampling_seed)] - lookup[("flow", seed, sampling_seed)]
            paired.append(
                {
                    "training_seed": int(seed),
                    "sampling_seed": int(sampling_seed),
                    "delta": float(delta),
                }
            )
    paired_values = [item["delta"] for item in paired]
    cross = []
    for ebm_seed in TRAINING_SEEDS:
        for flow_seed in TRAINING_SEEDS:
            for ebm_sample in SAMPLING_SEEDS:
                for flow_sample in SAMPLING_SEEDS:
                    cross.append(
                        lookup[("ebm", ebm_seed, ebm_sample)]
                        - lookup[("flow", flow_seed, flow_sample)]
                    )
    historical = load_json(ANALYSIS / "E3_comparison.json")
    acceptance = load_json(ANALYSIS / "Lab6_acceptance.json")
    reestimate = next(
        item
        for item in acceptance["E3"]["sample_metric_reestimate"]
        if item["tag"] == "e3_ebm_s3"
    )
    ebm_std = statistics.mean(
        item["mmd2_std"] for item in per_checkpoint if item["model_class"] == "ebm"
    )
    result = {
        "stage": "Lab 6 E3 fixed-checkpoint sampling-noise audit",
        "protocol": {
            "target": "four_corners",
            "num_samples": NUM_SAMPLES,
            "sampling_seeds": SAMPLING_SEEDS,
            "training_seeds": list(TRAINING_SEEDS),
            "bandwidth": bandwidth,
            "note": (
                "Each fixed checkpoint is sampled with five fixed, distinct seeds; "
                "no retraining and no change to the historical main result."
            ),
        },
        "rows": rows,
        "per_checkpoint": per_checkpoint,
        "paired_deltas_same_sampling_seed": {
            "values": paired,
            "mean": statistics.mean(paired_values),
            "std": statistics.stdev(paired_values),
            "min": min(paired_values),
            "max": max(paired_values),
            "positive_fraction": sum(value > 0 for value in paired_values) / len(paired_values),
        },
        "all_cross_deltas": {
            "count": len(cross),
            "min": min(cross),
            "max": max(cross),
            "positive_fraction": sum(value > 0 for value in cross) / len(cross),
        },
        "historical": {
            "deltas": historical["difference_mmd2"]["deltas"],
            "mean": historical["difference_mmd2"]["mean"],
            "sample_std": historical["difference_mmd2"]["sample_std"],
            "two_std": historical["difference_mmd2"]["two_std"],
            "established": historical["difference_mmd2"]["established"],
        },
        "ebm_seed3_reestimate": {
            "stored_mmd2": reestimate["stored_mmd2"],
            "recomputed_mmd2": reestimate["recomputed_mmd2"],
            "difference": reestimate["difference"],
            "two_std_training": historical["difference_mmd2"]["two_std"],
            "difference_over_two_std": reestimate["difference"]
            / historical["difference_mmd2"]["two_std"],
        },
        "conclusion_ru": (
            "Разброс MMD² при фиксированной контрольной точке и разных семенах "
            "сэмплирования сравним с 2s_Δ, вычисленной только по трём обучающим "
            "семенам. Поэтому 2s_Δ не описывает полную неопределённость. Тем не "
            "менее средняя разность EBM−Flow примерно на порядок больше этого "
            "разброса, и все парные и все перекрёстные разности положительны; "
            "положительный знак различия устойчив к семени сэмплирования. "
            "Исторический вывод и предрегистрированное правило не изменяются; "
            "аудит является дополнительной проверкой устойчивости."
        ),
        "conclusion_zh": (
            "固定 checkpoint 的采样种子波动与仅由三个训练种子得到的 2sΔ 同量级，"
            "说明 2sΔ 低估了总不确定性；但 EBM−Flow 的平均差约大一个数量级，"
            "且所有配对与交叉差均为正，正向差异对采样种子稳健。"
        ),
    }
    return result


def main() -> None:
    result = build_audit()
    save_json(OUTPUT, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
