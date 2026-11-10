from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import load_config
from .data.fashion_mnist import load_datasets
from .diagnostics.trainability import make_probe_vector
from .models.deep_mlp import DeepMLP
from .utils import load_yaml, resolve_device, resolve_program_path, resolve_project_path, seed_everything


def measure_init(config: dict, init: str) -> dict:
    seed_everything(
        int(config["experiment"]["seed"]),
        deterministic=bool(config["experiment"].get("deterministic", True)),
        strict=bool(config["experiment"].get("deterministic_strict", False)),
        num_threads=config["experiment"].get("num_threads"),
    )
    device = resolve_device(config["experiment"].get("device", "auto"))
    datasets, data_info = load_datasets(config, include_test=False)
    model = DeepMLP(
        input_dim=int(config["model"]["input_dim"]),
        num_classes=int(config["model"]["num_classes"]),
        width=int(config["model"]["width"]),
        depth=int(config["model"]["depth"]),
        activation=str(config["model"]["activation"]),
        norm=str(config["model"]["norm"]),
        init=init,
        gaussian_sigma=config["model"].get("gaussian_sigma"),
    ).to(device)
    # DataLoader iteration draws a base_seed from the default generator; keep the
    # same order as runner.run_training: model first, fixed probe batch afterwards.
    loader = DataLoader(datasets["train"], batch_size=128, shuffle=False, num_workers=0)
    inputs, _ = next(iter(loader))
    inputs = inputs.to(device)
    model.eval()

    h = inputs.flatten(1)
    hs = []
    for block in model.blocks:
        h = block(h)
        h.retain_grad()
        hs.append(h)
    probe_seed = int(config["experiment"]["seed"])
    u = make_probe_vector(h.shape[1], probe_seed, device=device, dtype=h.dtype)
    loss = (h @ u).mean()
    model.zero_grad(set_to_none=True)
    loss.backward()

    layers = []
    for index, block in enumerate(model.blocks):
        linear = block[0]
        q_in = float((hs[index - 1].detach().to(torch.float64) ** 2).mean()) if index > 0 else float(
            (inputs.flatten(1).to(torch.float64) ** 2).mean()
        )
        q_out = float((hs[index].detach().to(torch.float64) ** 2).mean())
        delta_msq = float((hs[index].grad.detach().to(torch.float64) ** 2).mean())
        w_norm = float(linear.weight.grad.detach().to(torch.float64).norm())
        b_norm = float(linear.bias.grad.detach().to(torch.float64).norm())
        count = int(linear.weight.numel() + linear.bias.numel())
        g_total = math.sqrt(w_norm * w_norm + b_norm * b_norm) / math.sqrt(count)
        g_weight_only = w_norm / math.sqrt(int(linear.weight.numel()))
        layers.append(
            {
                "layer": index + 1,
                "q_in": q_in,
                "q_out": q_out,
                "delta_msq": delta_msq,
                "w_grad_norm": w_norm,
                "b_grad_norm": b_norm,
                "param_count": count,
                "g_l_total": g_total,
                "g_l_weight_only": g_weight_only,
                "bias_share_of_grad_sq": (b_norm * b_norm) / (w_norm * w_norm + b_norm * b_norm + 1e-300),
            }
        )
    return {
        "init": init,
        "sigma": config["model"].get("gaussian_sigma"),
        "seed": int(config["experiment"]["seed"]),
        "data_fingerprint": data_info["data_fingerprint"],
        "layers": layers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Q3 gradient direction/attribution diagnostic (no training)")
    parser.add_argument("--profile", default="configs/profiles/P0de9b5.yaml")
    parser.add_argument("--out", default="实验结果/实验1/分析/Q3_gradient_diagnostic.json")
    args = parser.parse_args()

    profile = load_yaml(resolve_program_path(args.profile))["profile"]
    bad_sigma = float(profile["lab1_bad_sigma"])
    results = {}
    for init in ["xavier", "gaussian"]:
        overrides = [f"profile.path={args.profile}", "model.depth=96", f"model.init={init}"]
        if init == "gaussian":
            overrides.append(f"model.gaussian_sigma={bad_sigma}")
        config = load_config("configs/lab1_e1.yaml", overrides)
        results[init] = measure_init(config, init)

    def tail_summary(entry: dict) -> dict:
        layers = entry["layers"]
        delta = [x["delta_msq"] for x in layers]
        g_total = [x["g_l_total"] for x in layers]
        g_w = [x["g_l_weight_only"] for x in layers]
        hidden = g_total[1:]
        return {
            "delta_first": delta[0],
            "delta_last": delta[-1],
            "delta_first_over_last": delta[0] / delta[-1] if delta[-1] else None,
            "delta_decays_from_output_to_input": delta[0] < delta[-1],
            "g_l_total_first": g_total[0],
            "g_l_total_min_hidden2": min(hidden),
            "g_l_total_max_hidden2": max(hidden),
            "g_l_total_hidden_ratio": max(hidden) / min(hidden) if min(hidden) > 0 else None,
            "g_l_weight_only_min_hidden2": min(g_w[1:]),
            "g_l_weight_only_max_hidden2": max(g_w[1:]),
            "bias_share_last": layers[-1]["bias_share_of_grad_sq"],
            "bias_share_layer48": layers[47]["bias_share_of_grad_sq"],
        }

    out = {
        "stage": "Lab 1 Q3 diagnostic: gradient direction and parameter-group attribution (no training)",
        "note": "Deterministic reconstruction with the same seed; fixed probe batch = first 128 train-subset samples; eval mode.",
        "xavier": results["xavier"],
        "gaussian": results["gaussian"],
        "summary": {
            "xavier": tail_summary(results["xavier"]),
            "gaussian": tail_summary(results["gaussian"]),
        },
        "interpretation": {
            "xavier": (
                "Vanishing-gradient case: delta^2 drops from the first to the last layer by many orders of magnitude, "
                "meaning backward propagation from layer 96 to layer 1 decays. However measured g_l is NOT flat: the "
                "weight-gradient norm stays ~1e-14 at all layers while the bias-gradient norm grows with delta(l), and the "
                "bias term dominates g_l at deep layers. Therefore the PDF's idealized 'g_l almost equal except the first "
                "layer' is not reproduced for Xavier in this setup."
            ),
            "gaussian": (
                "Exploding case: delta^2 at the first layer is much larger than at the last layer (gradient grows when "
                "propagating from output to input), while the total g_l over hidden layers 2..96 stays within a small "
                "factor because the weight-gradient term scales as delta(l)*h(l-1) with q(l)=chi^l and delta^2 ~ chi^(L-l)."
            ),
        },
    }
    path = resolve_project_path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written:", path)
    for name in ["xavier", "gaussian"]:
        summary = out["summary"][name]
        print(name, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in summary.items()})


if __name__ == "__main__":
    main()
