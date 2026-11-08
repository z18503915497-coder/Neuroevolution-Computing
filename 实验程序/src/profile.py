from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .engine.profiling import profile_model
from .models import build_model
from .utils import iso_now, relative_path, resolve_device, resolve_project_path, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile a Lab 0 model configuration")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    config = load_config(args.config, args.set)
    device = resolve_device(config["experiment"].get("device", "auto"))
    model = build_model(config).to(device)
    prof_cfg = config.get("profiling", {})
    report = profile_model(
        model,
        input_shape=tuple(config["data"].get("input_shape", [3, 32, 32])),
        batch_sizes=list(prof_cfg.get("batch_sizes", [1, 8, 32, 128])),
        device=device,
        warmup=int(prof_cfg.get("warmup", 10)),
        repeats=int(prof_cfg.get("repeats", 30)),
    )
    report["timestamp"] = iso_now()
    report["config_hash_note"] = "profile report is not a training run"
    out = (
        resolve_project_path(args.out)
        if args.out
        else resolve_project_path("实验结果/实验0/性能分析")
        / f"profiling_{report['timestamp'].replace(':', '').replace('+', '_')}.json"
    )
    save_json(out, report)
    print(json.dumps({**report, "output": relative_path(out)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
