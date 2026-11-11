# -*- coding: utf-8 -*-
"""Generate the deterministic Lab 3 synthetic sequence dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data.synthetic_sequence import prepare_dataset
from .lab3_common import dataset_dir, load_lab3_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Lab 3 synthetic sequences")
    parser.add_argument("--config", default="configs/lab3_e1.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = load_lab3_config(args.config, args.set)
    out_dir = dataset_dir(config)
    manifest_path = out_dir / "dataset_manifest.json"
    if manifest_path.is_file() and not args.force:
        print(json.dumps({"status": "exists", "manifest": str(manifest_path)}, ensure_ascii=False, indent=2))
        return

    manifest = prepare_dataset(
        out_dir,
        task=str(config["lab3"]["task"]),
        train_max=int(config["lab3"]["train_max"]),
        base_seed=int(config["profile"]["base_seed"]),
        train_seeds=[1, 2, 3],
        save_train=False,
        train_per_length=64,
        val_count=512,
        cal_count=256,
        test_count=512,
        test_lengths=[int(x) for x in config["lab3"].get("test_lengths", [])]
        or [
            int(config["lab3"]["train_max"]),
            2 * int(config["lab3"]["train_max"]),
            4 * int(config["lab3"]["train_max"]),
            8 * int(config["lab3"]["train_max"]),
        ],
    )
    print(json.dumps({"status": "written", "dir": str(out_dir), "files": sorted(manifest["files"])}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
