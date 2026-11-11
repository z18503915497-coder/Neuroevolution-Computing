# -*- coding: utf-8 -*-
"""Evaluate a trained Lab 4 encoder from saved frozen features."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .diagnostics.representation import summarize_representation
from .evaluation.knn import knn_accuracy
from .evaluation.linear_probe import train_linear_probe
from .utils import load_yaml, relative_path, resolve_project_path, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 4 encoder evaluation")
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    run_dir = resolve_project_path(args.run)
    config = load_yaml(run_dir / "config.resolved.yaml")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    features = torch.load(run_dir / "features.pt", map_location="cpu", weights_only=False)
    probe_cfg = config["probe"]
    knn_cfg = config["knn"]
    probe = train_linear_probe(
        features["train"]["h"],
        features["train"]["labels"],
        features["val"]["h"],
        features["val"]["labels"],
        features["test"]["h"],
        features["test"]["labels"],
        epochs=int(probe_cfg.get("epochs", 100)),
        batch_size=int(probe_cfg.get("batch_size", 512)),
        lr=float(probe_cfg.get("lr", 0.1)),
        weight_decay_grid=tuple(probe_cfg.get("weight_decay_grid", [1e-4, 1e-3, 1e-2])),
        seed=int(config["experiment"]["seed"]),
    )
    probe.pop("state_dict", None)
    knn = knn_accuracy(
        features["train"]["h"],
        features["train"]["labels"],
        features["test"]["h"],
        features["test"]["labels"],
        k=int(knn_cfg.get("k", 20)),
        tau=float(knn_cfg.get("tau", 0.07)),
    )
    count = min(5000, int(features["train"]["h"].shape[0]))
    diagnostics = summarize_representation(
        features["train"]["h"][:count],
        features["train"].get("z")[:count] if "z" in features["train"] else None,
    )
    record = {
        "stage": "Lab 4 encoder evaluation",
        "run_id": summary["run_id"],
        "run_dir": relative_path(run_dir),
        "mode": summary.get("mode"),
        "tag": summary.get("tag"),
        "tau": summary.get("tau"),
        "augmentations": summary.get("augmentations"),
        "removed_augmentations": summary.get("removed_augmentations", []),
        "probe": probe,
        "knn": knn,
        "diagnostics": diagnostics,
        "feature_source": summary.get("features"),
        "git": summary.get("git"),
    }
    out = resolve_project_path(args.out) if args.out else run_dir / "evaluation.json"
    save_json(out, record)
    print(json.dumps({"run_id": summary["run_id"], "probe": probe["test_accuracy"], "knn": knn["accuracy"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
