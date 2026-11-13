# -*- coding: utf-8 -*-
"""Save qualitative FGSM examples for the Lab 8 report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from .attacks import fgsm_attack
from .lab8_common import load_cifar10_roles, load_lab8_config, load_lab2_model
from .utils import resolve_project_path

ANALYSIS = resolve_project_path("实验结果/实验8/分析")
FIG_DIR = ANALYSIS / "figures"


def main() -> None:
    config = load_lab8_config("configs/lab8_e3.yaml")
    summary = json.loads((ANALYSIS / "E3_summary.json").read_text(encoding="utf-8"))
    train_full, test_full, manifest = load_cifar10_roles(config)
    subset = list(summary["subset"]["indices"])[:5]
    row = summary["rows"][0]
    model, meta, _ = load_lab2_model(row["run_id"])
    batch = [test_full[index] for index in subset]
    images = torch.stack([item[0] for item in batch])
    labels = torch.tensor([item[1] for item in batch])
    adversarial, info = fgsm_attack(model, images, labels, 8)
    delta = adversarial - images
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, len(subset), figsize=(2.4 * len(subset), 7.2))
    for column in range(len(subset)):
        axes[0, column].imshow(images[column].permute(1, 2, 0).numpy())
        axes[0, column].set_title(f"y={int(labels[column])}", fontsize=9)
        axes[1, column].imshow(adversarial[column].permute(1, 2, 0).numpy())
        with torch.no_grad():
            prediction = int(model(adversarial[column:column + 1]).argmax(1))
        axes[1, column].set_title(f"ŷ={prediction}", fontsize=9)
        axes[2, column].imshow(delta[column].abs().max(dim=0).values.numpy(),
                               cmap="seismic", vmin=0.0, vmax=8.0 / 255.0)
        axes[2, column].set_title(f"max|δ|={float(delta[column].abs().max()):.4f}", fontsize=8)
        for row_index in range(3):
            axes[row_index, column].axis("off")
    fig.text(0.01, 0.5, "исходное / состязательное / |δ|", va="center", rotation=90, fontsize=11)
    fig.tight_layout(rect=(0.04, 0.0, 1.0, 1.0))
    path = FIG_DIR / "E3_examples.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    print(f"saved: {path}; max|δ|={info['max_linf']:.6f}")


if __name__ == "__main__":
    main()
