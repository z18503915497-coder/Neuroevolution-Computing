# -*- coding: utf-8 -*-
"""Fixed-batch overfit probe used to audit the Lab 3 E1 negative result."""
from __future__ import annotations

import argparse
import json
import math
import time

import torch
import torch.nn.functional as F

from .data.synthetic_sequence import generate_batch
from .lab3_common import build_lab3_model, load_lab3_config
from .utils import get_git_state, resolve_project_path, save_json, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 3 fixed-batch overfit probe")
    parser.add_argument("--config", default="configs/lab3_e1.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--out", default="实验结果/实验3/分析/E1_fixed_batch_probe.json")
    args = parser.parse_args()

    config = load_lab3_config(args.config, args.set)
    seed = int(config["experiment"]["seed"])
    seed_everything(
        seed,
        deterministic=bool(config["experiment"].get("deterministic", True)),
        strict=bool(config["experiment"].get("deterministic_strict", False)),
        num_threads=config["experiment"].get("num_threads"),
    )
    device = torch.device("cpu")
    task = str(config["lab3"]["task"])
    train_max = int(config["lab3"]["train_max"])
    batch_size = int(config["train"]["batch_size"])
    generator = torch.Generator().manual_seed(seed + 424242)
    batch = generate_batch(task, batch_size, train_max, generator)
    tokens = batch.tokens.to(device)
    targets = batch.targets.to(device)

    model = build_lab3_model(config, seed=seed).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["optimizer"]["lr"]),
        weight_decay=float(config["optimizer"].get("weight_decay", 0.01)),
    )
    warmup_steps = max(1, int(config.get("scheduler", {}).get("warmup_steps", 100)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: (step + 1) / warmup_steps if step < warmup_steps else 1.0
    )
    model.train()
    history = []
    start_time = time.perf_counter()
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(tokens)
        flat_logits = logits.reshape(-1, logits.shape[-1])
        flat_targets = targets.reshape(-1)
        mask = flat_targets != -100
        loss = F.cross_entropy(flat_logits[mask], flat_targets[mask])
        loss.backward()
        optimizer.step()
        scheduler.step()
        if (step + 1) % 50 == 0 or step == 0:
            with torch.no_grad():
                prediction = flat_logits[mask].argmax(dim=-1)
                accuracy = float((prediction == flat_targets[mask]).float().mean().item())
                counts = torch.bincount(prediction, minlength=logits.shape[-1])
            history.append(
                {
                    "step": step + 1,
                    "loss": float(loss.item()),
                    "accuracy": accuracy,
                    "unique_predicted_classes": int(torch.unique(prediction).numel()),
                    "top_predicted_class_share": float(counts.max().item() / prediction.numel()),
                }
            )
            print(json.dumps(history[-1], ensure_ascii=False), flush=True)
    record = {
        "stage": "Lab 3 fixed-batch overfit probe",
        "note": "same architecture, optimizer and LR as E1; one fixed batch repeated",
        "task": task,
        "train_max": train_max,
        "batch_size": batch_size,
        "steps": args.steps,
        "position_mode": model.position_mode,
        "lr": float(config["optimizer"]["lr"]),
        "uniform_loss": float(math.log(64)),
        "history": history,
        "final": history[-1] if history else None,
        "elapsed_sec": float(time.perf_counter() - start_time),
        "git": get_git_state(),
    }
    out_path = resolve_project_path(args.out)
    save_json(out_path, record)
    print(json.dumps({"out": str(out_path), "final": record["final"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
