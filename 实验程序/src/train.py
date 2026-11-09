from __future__ import annotations

import argparse
import json

from .config import load_config
from .engine.runner import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 0 experiment runner")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--resume-model-only", default=None)
    parser.add_argument("--start-epoch", type=int, default=None)
    parser.add_argument("--start-global-step", type=int, default=None)
    parser.add_argument("--stop-after-epoch", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config, args.set)
    summary = run_training(
        config,
        config_path=args.config,
        overrides=args.set,
        resume=args.resume,
        resume_model_only=args.resume_model_only,
        start_epoch_override=args.start_epoch,
        start_global_step_override=args.start_global_step,
        stop_after_epoch=args.stop_after_epoch,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
