from __future__ import annotations

import argparse
import json
from pathlib import Path

from .engine.manifest import find_run_dir_any, load_manifest
from .utils import flatten_dict, load_json, load_yaml


def diff_runs(run_a: Path, run_b: Path) -> list[tuple[str, object, object]]:
    cfg_a = load_yaml(run_a / "config.resolved.yaml")
    cfg_b = load_yaml(run_b / "config.resolved.yaml")
    flat_a = flatten_dict(cfg_a)
    flat_b = flatten_dict(cfg_b)
    keys = sorted(set(flat_a) | set(flat_b))
    return [
        (key, flat_a.get(key), flat_b.get(key))
        for key in keys
        if flat_a.get(key) != flat_b.get(key)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Lab 0 runs")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    records = []
    for run_id in args.runs:
        run_dir = find_run_dir_any(run_id)
        manifest = load_manifest(run_dir)
        summary = load_json(run_dir / "summary.json")
        records.append(
            {
                "run_id": run_id,
                "exp_id": summary.get("exp_id", manifest.get("exp_id")),
                "seed": summary.get("seed"),
                "val_accuracy": summary.get("best_val_accuracy"),
                "val_loss": summary.get("best_val_loss"),
                "test_accuracy": summary.get("test_accuracy"),
                "time_sec": summary.get("train_time_sec"),
                "num_parameters": summary.get("num_parameters"),
            }
        )

    if args.json:
        print(json.dumps(records, ensure_ascii=False, indent=2))
        return

    def fmt(value, digits=4):
        return "n/a" if value is None else f"{float(value):.{digits}f}"

    header = f"{'RUN_ID':<44} {'EXP_ID':<20} {'seed':>6} {'val_acc':>8} {'val_loss':>9} {'test_acc':>9} {'time_s':>9} {'params':>10}"
    print(header)
    print("-" * len(header))
    for row in records:
        print(
            f"{row['run_id']:<44} {str(row['exp_id'])[:20]:<20} {str(row['seed']):>6} "
            f"{fmt(row['val_accuracy']):>8} {fmt(row['val_loss']):>9} {fmt(row['test_accuracy']):>9} "
            f"{fmt(row['time_sec'], 1):>9} {row['num_parameters']:>10}"
        )

    if len(args.runs) >= 2:
        for index in range(len(args.runs) - 1):
            dir_a = find_run_dir_any(args.runs[index])
            dir_b = find_run_dir_any(args.runs[index + 1])
            differences = diff_runs(dir_a, dir_b)
            exp_a = load_manifest(dir_a).get("exp_id")
            exp_b = load_manifest(dir_b).get("exp_id")
            print(f"\ndiff {args.runs[index]} vs {args.runs[index + 1]}: {len(differences)} differing keys")
            for key, value_a, value_b in differences:
                print(f"  {key}: {value_a!r} -> {value_b!r}")
            if exp_a == exp_b and differences:
                print("ERROR: same EXP_ID but resolved configs differ (canonicalization bug)")


if __name__ == "__main__":
    main()
