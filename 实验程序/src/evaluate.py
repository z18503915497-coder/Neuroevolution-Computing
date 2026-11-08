from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import validate_config
from .data.cifar10 import build_loaders, load_datasets
from .engine.checkpoint import load_checkpoint
from .engine.manifest import find_run_dir_any
from .engine.metrics import evaluate_model
from .models import build_model
from .utils import load_json, load_yaml, resolve_device, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved Lab 0 run")
    parser.add_argument("--run", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--checkpoint", default="best")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default="evaluation.json")
    args = parser.parse_args()

    run_dir = find_run_dir_any(args.run)
    config = load_yaml(run_dir / "config.resolved.yaml")
    validate_config(config)
    device = resolve_device(args.device if args.device is not None else config["experiment"].get("device", "auto"))
    datasets, _ = load_datasets(config)
    loaders = build_loaders(config, datasets)
    model = build_model(config).to(device)

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        if args.checkpoint in {"best", "last"}:
            checkpoint = run_dir / "checkpoints" / f"{args.checkpoint}.pt"
        else:
            checkpoint = run_dir / args.checkpoint
    load_checkpoint(checkpoint, model, device=device, restore_rng=False)
    metrics = evaluate_model(model, loaders[args.split], device)
    summary = load_json(run_dir / "summary.json")
    summary_key = None
    expected = None
    if args.split == "val":
        if args.checkpoint in {"best", "last"}:
            summary_key = "best_val_accuracy" if args.checkpoint == "best" else "final_val_accuracy"
            expected = summary.get(summary_key)
    difference = None if expected is None else abs(float(metrics["accuracy"]) - float(expected))
    record = {
        "run_id": args.run,
        "run_dir": str(run_dir),
        "split": args.split,
        "checkpoint": str(checkpoint),
        "metrics": metrics,
        "summary_key": summary_key,
        "summary_expected": expected,
        "absolute_difference": difference,
    }
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = run_dir / out_path
    save_json(out_path, record)
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
