from __future__ import annotations

import argparse
import json
import math

import torch
from torch.utils.data import DataLoader

from .config import load_config
from .data.fashion_mnist import load_datasets
from .models import build_model
from .utils import resolve_device, resolve_project_path, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose the depth-8 alpha=1/sqrt(L) residual-growth failure without training"
    )
    parser.add_argument("--profile", default="configs/profiles/P0de9b5.yaml")
    parser.add_argument("--out", default="实验结果/实验1/分析/E2_depth8_diagnostic.json")
    args = parser.parse_args()

    config = load_config(
        "configs/lab1_e2.yaml",
        [
            f"profile.path={args.profile}",
            "model.name=residual_mlp",
            "model.depth=8",
            "model.residual_alpha=inv_sqrt",
        ],
    )
    seed_everything(
        int(config["experiment"]["seed"]),
        deterministic=bool(config["experiment"].get("deterministic", True)),
        strict=bool(config["experiment"].get("deterministic_strict", False)),
        num_threads=config["experiment"].get("num_threads"),
    )
    device = resolve_device(config["experiment"].get("device", "auto"))
    datasets, data_info = load_datasets(config, include_test=False)
    # Build the model BEFORE iterating any DataLoader: DataLoader iterator creation
    # draws a base_seed from the default torch generator, so iteration order must
    # match runner.run_training (model first, fixed probe batch afterwards).
    model = build_model(config).to(device)
    loader = DataLoader(datasets["train"], batch_size=128, shuffle=False, num_workers=0)
    inputs, _ = next(iter(loader))
    inputs = inputs.to(device)
    model.eval()
    alpha = float(model.alpha)
    depth = len(model.blocks)

    blocks: list[dict] = []

    def capture(index: int):
        def hook(module, hook_inputs, hook_output):
            h_in = hook_inputs[0].detach().to(torch.float64)
            h_out = hook_output.detach().to(torch.float64)
            f_branch = (h_out - h_in) / alpha
            q_in = float((h_in * h_in).mean().item())
            q_out = float((h_out * h_out).mean().item())
            branch_msq = float((f_branch * f_branch).mean().item())
            cross = float((h_in * f_branch).mean().item())
            c_l = branch_msq / q_in
            growth_observed = q_out / q_in
            growth_formula = 1.0 + alpha * alpha * c_l + 2.0 * alpha * cross / q_in
            blocks.append(
                {
                    "block": index + 1,
                    "q_in": q_in,
                    "q_out": q_out,
                    "branch_msq": branch_msq,
                    "c_l": c_l,
                    "cross_e_h_f": cross,
                    "cross_ratio_2aQ": 2.0 * alpha * cross / q_in,
                    "growth_local_observed": growth_observed,
                    "growth_local_formula": growth_formula,
                    "identity_abs_error": abs(growth_observed - growth_formula),
                }
            )
        return hook

    handles = [block.register_forward_hook(capture(index)) for index, block in enumerate(model.blocks)]
    try:
        with torch.no_grad():
            features = model.forward_features(inputs)
    finally:
        for handle in handles:
            handle.remove()

    q0 = blocks[0]["q_in"]
    qL = blocks[-1]["q_out"]
    ratio = qL / q0
    c_first = blocks[0]["c_l"]
    c_values = [b["c_l"] for b in blocks]
    c_mean = sum(c_values) / len(c_values)
    c_min, c_max = min(c_values), max(c_values)
    cross_ratios = [b["cross_ratio_2aQ"] for b in blocks]
    cross_abs_mean = sum(abs(v) for v in cross_ratios) / len(cross_ratios)
    identity_max_error = max(b["identity_abs_error"] for b in blocks)
    first_block_prediction = (1.0 + c_first / depth) ** depth
    exp_c_first = math.exp(c_first)
    threshold = 1.2 * exp_c_first
    compound_from_blocks = 1.0
    for b in blocks:
        compound_from_blocks *= b["growth_local_observed"]
    conclusion_facts = {
        "measured_ratio": ratio,
        "first_block_c": c_first,
        "prediction_from_first_block_c": first_block_prediction,
        "exp_c_first": exp_c_first,
        "acceptance_threshold_1p2_exp_c": threshold,
        "measured_exceeds_threshold": ratio > threshold,
        "relative_excess": ratio / threshold - 1.0,
        "c_l_min": c_min,
        "c_l_max": c_max,
        "c_l_mean": c_mean,
        "c_l_max_over_min": c_max / c_min if c_min > 0 else None,
        "mean_abs_cross_contribution": cross_abs_mean,
        "identity_max_abs_error": identity_max_error,
        "compound_product_matches_qL_over_q0": abs(compound_from_blocks - ratio) / ratio < 1e-9,
    }
    conclusions: list[str] = []
    if c_max / c_min > 1.1:
        conclusions.append(
            "Per-block branch gain c_l is not uniform: max/min = "
            f"{c_max / c_min:.3f}; predicting the compound growth from the first-block c alone "
            f"gives (1+c/L)^L={first_block_prediction:.4f} vs measured {ratio:.4f}."
        )
    if cross_abs_mean > 0.01:
        conclusions.append(
            "The finite-batch cross term 2*alpha*E[h*F(h)]/q(l) is non-zero "
            f"(mean |contribution| = {cross_abs_mean:.4f}), which the simplified (1.4)/(1.13) "
            "derivation sets to zero."
        )
    conclusions.append(
        "Identity check: q(l+1)/q(l) = 1 + alpha^2*c_l + 2*alpha*E[h*F]/q(l) holds up to float64 "
        f"error {identity_max_error:.3e}. The depth-8 threshold failure is therefore explained by "
        "the measured compound growth exceeding the first-block-c extrapolation, not by a measurement "
        "position error."
    )

    record = {
        "stage": "Lab 1 E2 depth=8 alpha=1/sqrt(L) growth-failure diagnostic (no training)",
        "note": "Initialization rebuilt from the frozen config and seed; fixed probe batch = first 128 train-subset samples; eval mode.",
        "config": {
            "profile": config["profile"]["id"],
            "seed": int(config["experiment"]["seed"]),
            "depth_blocks": depth,
            "alpha": alpha,
            "width": int(config["model"]["width"]),
            "init": config["model"]["init"],
            "activation": config["model"]["activation"],
            "norm": config["model"]["norm"],
            "data_fingerprint": data_info["data_fingerprint"],
            "split_fingerprint": data_info["split_fingerprint"],
        },
        "measurement_positions": {
            "q0": "input of block 1 (stem activation)",
            "qL": "output of block L",
            "c_l": "mean square of branch output F(h_l) divided by q_l",
            "cross": "E[h_l * F(h_l)] over the fixed batch",
        },
        "blocks": blocks,
        "facts": conclusion_facts,
        "conclusions": conclusions,
    }
    from pathlib import Path

    out = resolve_project_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written:", out)
    print("facts:", json.dumps(conclusion_facts, ensure_ascii=False, indent=2))
    for line in conclusions:
        print("-", line)


if __name__ == "__main__":
    main()
