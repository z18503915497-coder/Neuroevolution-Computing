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
    include_test = args.split == "test"
    datasets, _ = load_datasets(config, include_test=include_test)
    loaders = build_loaders(config, datasets, include_test=include_test)
    model = build_model(config).to(device)

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        if args.checkpoint in {"best", "last"}:
            checkpoint = run_dir / "checkpoints" / f"{args.checkpoint}.pt"
        else:
            checkpoint = run_dir / args.checkpoint
    payload = load_checkpoint(checkpoint, model, device=device, restore_rng=False)
    metrics = evaluate_model(model, loaders[args.split], device)
    summary = load_json(run_dir / "summary.json")
    summary_key = None
    expected = None
    checkpoint_name = args.checkpoint if args.checkpoint in {"best", "last"} else None
    checkpoint_summary = summary.get("checkpoints", {}).get(checkpoint_name, {})
    if args.split == "val" and checkpoint_name:
        fallback_key = "best_val_accuracy" if checkpoint_name == "best" else "final_val_accuracy"
        expected = checkpoint_summary.get("val_accuracy", summary.get(fallback_key))
        summary_key = f"checkpoints.{checkpoint_name}.val_accuracy" if checkpoint_summary else fallback_key
    elif args.split == "test" and checkpoint_name == "best":
        if summary.get("test_evaluated") and summary.get("test_accuracy") is not None:
            expected = summary.get("test_accuracy")
            summary_key = "test_accuracy"
        elif summary.get("test_accuracy") is not None:
            expected = summary.get("test_accuracy")
            summary_key = "test_accuracy"
    difference = None if expected is None else abs(float(metrics["accuracy"]) - float(expected))
    record = {
        "run_id": args.run,
        "run_dir": str(run_dir),
        "split": args.split,
        "checkpoint": str(checkpoint),
        "checkpoint_epoch": payload.get("epoch"),
        "checkpoint_global_step": payload.get("global_step"),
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
