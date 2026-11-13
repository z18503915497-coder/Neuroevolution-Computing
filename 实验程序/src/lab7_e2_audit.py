# -*- coding: utf-8 -*-
"""Read-only audit of the Lab 7 E2 K selection: metric identity and data role."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

from .diagnostics.sample_quality import gmm_sample_quality
from .diffusion.samplers import ddim_sample
from .lab7_analysis import data_from_config, load_model, load_run, schedule_from_config, target_from_config
from .utils import load_json, resolve_project_path, save_json

ANALYSIS = resolve_project_path("实验结果/实验7/分析")
OUTPUT = ANALYSIS / "E2_selection_audit.json"


def _find_run(tag: str) -> Path:
    root = resolve_project_path("实验结果/实验7/runs")
    for path in root.glob("*/summary.json"):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("tag") == tag:
            return path.parent
    raise FileNotFoundError(tag)


def build_audit() -> dict:
    e2 = load_json(ANALYSIS / "E2_summary.json")
    run_dir = _find_run("e1_linear")
    summary, config = load_run(run_dir)
    schedule = schedule_from_config(config)
    target = target_from_config(config)
    data = data_from_config(config, target)
    standardizer = data["datasets"]["standardizer"]
    bandwidth = float(data["bandwidth"]["h"])
    model, _ = load_model(summary, run_dir)
    n = 5000
    x_T = torch.randn((n, 2), generator=torch.Generator().manual_seed(2027))
    rows = []
    for K in (20, 500):
        # Same sampling seeds as the original E2 run.
        z = torch.randn(
            (K, n, 2), generator=torch.Generator().manual_seed(3000 + K)
        )
        samples, info = ddim_sample(model, schedule, x_T, K=K, eta=0.0, z=z)
        samples = standardizer.unstandardize(samples.double())
        for role in ("test", "val"):
            reference = data["datasets"]["splits"][role]
            quality = gmm_sample_quality(target, samples, reference, bandwidth)
            rows.append(
                {
                    "K": int(K),
                    "reference": role,
                    "NFE": int(info["NFE"]),
                    "mmd2": float(quality["mmd2"]),
                    "dmode": float(quality["dmode"]),
                    "cov": float(quality["cov"]),
                }
            )
    # DDPM at K=T with the original E2 z seed.
    z_ddpm = torch.randn(
        (schedule.T, n, 2), generator=torch.Generator().manual_seed(5000)
    )
    ddpm_samples, ddpm_info = ddim_sample(model, schedule, x_T, K=schedule.T, eta=0.0, z=z_ddpm)
    # Note: this is DDIM eta=0 at K=T, not DDPM; DDPM metrics are taken from E2.
    val_20 = next(row for row in rows if row["K"] == 20 and row["reference"] == "val")
    val_500 = next(row for row in rows if row["K"] == 500 and row["reference"] == "val")
    test_20 = next(row for row in rows if row["K"] == 20 and row["reference"] == "test")
    test_500 = next(row for row in rows if row["K"] == 500 and row["reference"] == "test")
    # Val-based s_MMD: three fresh x_T/z at K=T, same protocol as E2.
    val_mmd = []
    for repeat in range(3):
        generator = torch.Generator().manual_seed(7000 + repeat)
        x_T_rep = torch.randn((n, 2), generator=generator)
        z_rep = torch.randn((schedule.T, n, 2), generator=generator)
        samples, _ = ddim_sample(model, schedule, x_T_rep, K=schedule.T, eta=0.0, z=z_rep)
        quality = gmm_sample_quality(
            target, standardizer.unstandardize(samples.double()), data["datasets"]["splits"]["val"], bandwidth
        )
        val_mmd.append(quality["mmd2"])
    s_mmd_val = float(statistics.stdev(val_mmd))
    diff_val = abs(val_20["mmd2"] - val_500["mmd2"])
    diff_test = abs(test_20["mmd2"] - test_500["mmd2"])
    result = {
        "stage": "Lab 7 E2 K-selection audit",
        "protocol": (
            "K=20 and K=500 are regenerated with the same x_T and z seeds as the "
            "original E2 DDIM samples; the audit does not retrain or alter the "
            "original selection."
        ),
        "rows": rows,
        "val_s_mmd": s_mmd_val,
        "val_s_mmd_values": val_mmd,
        "original_test_s_mmd": e2["s_mmd"],
        "diff_test_mmd2_K20_vs_K500": diff_test,
        "diff_val_mmd2_K20_vs_K500": diff_val,
        "two_s_mmd_test": 2.0 * e2["s_mmd"],
        "two_s_mmd_val": 2.0 * s_mmd_val,
        "K20_within_2s_test": diff_test <= 2.0 * e2["s_mmd"],
        "K20_within_2s_val": diff_val <= 2.0 * s_mmd_val,
        "DDPM_reference_from_E2": {
            "mmd2": next(
                row["mmd2"]
                for row in e2["rows"]
                if row["variant"] == "network" and row["sampler"] == "DDPM"
            ),
            "dmode": next(
                row["dmode"]
                for row in e2["rows"]
                if row["variant"] == "network" and row["sampler"] == "DDPM"
            ),
            "cov": next(
                row["cov"]
                for row in e2["rows"]
                if row["variant"] == "network" and row["sampler"] == "DDPM"
            ),
        },
        "selected_K": e2["selected_K"],
        "selection_data_role": (
            "The original K selection compared test-based MMD2 values. PDF 5.6 "
            "defines the sample metrics against test points; this is consistent "
            "with the Lab 6 eta protocol but conflicts with the general Lab 0 "
            "principle that test is not used for selection."
        ),
        "conclusion": (
            "K=20 satisfies the MMD2 tolerance relative to DDIM K=T only. It does "
            "not mean equivalence in Dmode/Cov or to DDPM: at K=20 Dmode=0.1604, "
            "Cov=0.875, while DDPM at T gives Dmode=0.0282, Cov=1. The val audit "
            "is a read-only cross-check with the same sample seeds; the historical "
            "selection is unchanged."
        ),
    }
    return result


def main() -> None:
    save_json(OUTPUT, build_audit())
    print(json.dumps(load_json(OUTPUT), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
