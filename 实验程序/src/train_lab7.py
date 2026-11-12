# -*- coding: utf-8 -*-
"""Lab 7 training entry: one diffusion model, one RUN_ID."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .config import (
    config_hash,
    experiment_conditions_hash,
    load_config,
    materialize_runtime_conditions,
    validate_config,
)
from .data.gmm2d import GMM2DTarget, load_or_create_datasets
from .diagnostics.density_metrics import median_bandwidth
from .diagnostics.sample_quality import gmm_sample_quality
from .diffusion.forward import q_sample
from .diffusion.objectives import epsilon_mse
from .diffusion.samplers import ddpm_sample
from .diffusion.schedules import make_schedule
from .engine.manifest import (
    build_exp_id,
    build_manifest,
    create_run_dir,
    write_environment,
    write_git_artifacts,
    write_manifest,
    write_resolved_config,
)
from .engine.progress import ProgressTracker
from .models.diffusion.mlp_eps import EpsilonMLP
from .utils import (
    append_jsonl,
    get_git_state,
    load_yaml,
    relative_path,
    resolve_program_path,
    resolve_project_path,
    save_json,
    seed_everything,
    sha256_json,
)


def _explicit(overrides: list[str] | None, key: str) -> bool:
    return any(str(item).split("=", 1)[0].strip() == key for item in (overrides or []))


def load_lab7_config(
    path: str | Path,
    *,
    overrides: list[str] | None = None,
    seed: int | None = None,
    schedule_kind: str | None = None,
    steps: int | None = None,
    T: int | None = None,
) -> dict:
    raw = load_yaml(resolve_program_path(path))
    config = load_config(path, overrides)
    profile = config.get("profile", {})
    for field in ("lab7_T_beta", "lab7_modes", "lab7_rare_weight"):
        if field not in profile:
            raise ValueError(f"profile is missing {field}; run src.profile_gen --lab 7 first")
    raw_model = raw.get("model", {})
    for key in ("name", "width", "depth"):
        if key in raw_model:
            config["model"][key] = raw_model[key]
    if not _explicit(overrides, "optimizer.name"):
        config["optimizer"]["name"] = "adam"
    if not _explicit(overrides, "scheduler.name"):
        config["scheduler"]["name"] = "none"
    yaml_seed = raw.get("experiment", {}).get("seed")
    config["experiment"]["seed"] = int(seed if seed is not None else (yaml_seed or 1))
    if schedule_kind is not None:
        config["lab7"]["schedule"] = str(schedule_kind)
    if steps is not None:
        config["lab7"]["steps"] = int(steps)
    T_value, beta_min, beta_max = [float(v) if index else int(v) for index, v in enumerate(profile["lab7_T_beta"])]
    config["lab7"]["T"] = int(T if T is not None else T_value)
    config["lab7"]["beta_min"] = float(config["lab7"].get("beta_min") or beta_min)
    config["lab7"]["beta_max"] = float(config["lab7"].get("beta_max") or beta_max)
    config["lab7"]["mode_count"] = int(profile["lab7_modes"][0])
    config["lab7"]["rho"] = float(profile["lab7_modes"][1])
    config["lab7"]["rare_weight"] = float(profile["lab7_rare_weight"])
    validate_config(config)
    return config


def build_target(config: dict) -> GMM2DTarget:
    return GMM2DTarget(
        num_modes=int(config["lab7"]["mode_count"]),
        rho=float(config["lab7"]["rho"]),
        rare_weight=float(config["lab7"]["rare_weight"]),
    )


def build_data(config: dict, target: GMM2DTarget) -> dict:
    datasets = load_or_create_datasets(
        target, resolve_project_path(config["data"]["root"])
    )
    bandwidth = median_bandwidth(
        datasets["splits"]["train"],
        max_points=int(config["lab7"].get("bandwidth_points", 2000)),
        seed=int(config["lab7"].get("bandwidth_seed", 1729)),
    )
    meta = dict(datasets["meta"])
    meta["bandwidth"] = bandwidth["h"]
    meta["bandwidth_seed"] = bandwidth["selection_seed"]
    meta["data_fingerprint"] = sha256_json({"target": datasets["meta"], "bandwidth": bandwidth})
    return {"datasets": datasets, "bandwidth": bandwidth, "data_info": meta}


def save_checkpoint(path: Path, model, optimizer, step: int, history: list[dict]) -> None:
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": int(step),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "history": list(history),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def restore_checkpoint(payload: dict) -> None:
    if payload.get("python_rng") is not None:
        random.setstate(payload["python_rng"])
    if payload.get("numpy_rng") is not None:
        np.random.set_state(payload["numpy_rng"])
    if payload.get("torch_rng") is not None:
        torch.set_rng_state(payload["torch_rng"])


def run(config_path: str, args) -> dict:
    config = load_lab7_config(
        config_path,
        overrides=args.set,
        seed=args.seed,
        schedule_kind=args.schedule,
        steps=args.steps,
        T=args.T,
    )
    config["experiment"]["tag"] = str(args.tag)
    config["experiment"]["schedule"] = str(config["lab7"]["schedule"])
    torch.set_num_threads(int(config["experiment"].get("num_threads", 4)))
    seed = int(config["experiment"]["seed"])
    seed_everything(seed, deterministic=bool(config["experiment"].get("deterministic", True)))
    target = build_target(config)
    data = build_data(config, target)
    standardizer = data["datasets"]["standardizer"]
    train_x = standardizer.standardize(data["datasets"]["splits"]["train"]).float()
    val_x = standardizer.standardize(data["datasets"]["splits"]["val"]).float()
    test_original = data["datasets"]["splits"]["test"]
    schedule = make_schedule(
        str(config["lab7"]["schedule"]),
        int(config["lab7"]["T"]),
        float(config["lab7"]["beta_min"]),
        float(config["lab7"]["beta_max"]),
        alpha_bar_max=float(config["lab7"].get("alpha_bar_max", 1e-3)),
    )
    model = EpsilonMLP(
        input_dim=2,
        width=int(config["lab7"]["width"]),
        depth=int(config["lab7"]["depth"]),
        embed_dim=int(config["lab7"]["time_embed_dim"]),
    )
    conditions = {
        "lab": 7,
        "schedule": schedule.to_dict(),
        "model": {
            "name": "mlp_eps",
            "width": int(config["lab7"]["width"]),
            "depth": int(config["lab7"]["depth"]),
            "time_embed_dim": int(config["lab7"]["time_embed_dim"]),
        },
        "target": {
            "M": target.num_modes,
            "rho": target.rho,
            "rare_weight": target.rare_weight,
        },
        "steps": int(config["lab7"]["steps"]),
        "batch_size": int(config["lab7"]["batch_size"]),
        "lr": float(config["lab7"]["lr"]),
        "optimizer": "adam",
        "sigma_mode": str(config["lab7"]["sigma_mode"]),
    }
    materialize_runtime_conditions(config, conditions)
    condition_hash = experiment_conditions_hash(config)
    git_state = get_git_state()
    data_info = data["data_info"]
    exp_id = build_exp_id(condition_hash, data_info["data_fingerprint"], seed, git_state)
    run_id, run_dir = create_run_dir(
        resolve_project_path(config["experiment"]["output_root"]), exp_id
    )
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(
        run_id=run_id,
        exp_id=exp_id,
        config=config,
        config_hash=config_hash(config),
        git_state=git_state,
        data_info=data_info,
        seed=seed,
        device=torch.device("cpu"),
        num_parameters=model.num_parameters(),
        run_dir=run_dir,
        condition_hash=condition_hash,
    )
    write_resolved_config(run_dir, config)
    write_environment(run_dir, torch.device("cpu"))
    write_git_artifacts(run_dir, git_state)
    write_manifest(run_dir, manifest)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lab7"]["lr"]))
    history: list[dict] = []
    start_step = 0
    resume_payload = None
    if args.resume:
        resume_payload = torch.load(
            resolve_project_path(args.resume), map_location="cpu", weights_only=False
        )
        model.load_state_dict(resume_payload["model"])
        if resume_payload.get("optimizer") is not None:
            optimizer.load_state_dict(resume_payload["optimizer"])
        restore_checkpoint(resume_payload)
        start_step = int(resume_payload.get("step", 0))
        history = list(resume_payload.get("history") or [])
    progress = None
    if args.progress_plan:
        progress = ProgressTracker(
            args.progress_plan,
            args.progress_run or args.tag,
            start_step=start_step,
            min_interval_sec=float(config["lab7"].get("progress_interval_sec", 30.0)),
        )
    steps = int(config["lab7"]["steps"])
    batch_size = int(config["lab7"]["batch_size"])
    log_every = int(config["lab7"].get("log_every", 100))
    checkpoint_every = int(config["lab7"].get("checkpoint_every", 1000))
    probe_x = val_x[:512]
    probe_t = torch.randint(1, schedule.T + 1, (512,), generator=torch.Generator().manual_seed(123))
    probe_noise = torch.randn(probe_x.shape, generator=torch.Generator().manual_seed(321))
    probe_xt, _ = q_sample(probe_x, probe_t, schedule, noise=probe_noise)
    started = time.time()
    for step in range(int(start_step), steps):
        model.train()
        indices = torch.randint(0, train_x.shape[0], (batch_size,))
        x0 = train_x[indices]
        t = torch.randint(1, schedule.T + 1, (batch_size,))
        noise = torch.randn(x0.shape)
        x_t, _ = q_sample(x0, t, schedule, noise=noise)
        prediction = model(x_t, t)
        loss = epsilon_mse(prediction, noise)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite diffusion loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % log_every == 0 or step == steps - 1:
            model.eval()
            with torch.no_grad():
                val_loss = float(epsilon_mse(model(probe_xt, probe_t), probe_noise).item())
            record = {
                "step": int(step),
                "train_loss": float(loss.detach().item()),
                "val_loss": val_loss,
            }
            history.append(record)
            append_jsonl(checkpoint_dir / "metrics.jsonl", record)
        if (step + 1) % checkpoint_every == 0 or step == steps - 1:
            save_checkpoint(checkpoint_dir / "last.pt", model, optimizer, step + 1, history)
        if progress is not None:
            progress.update(step + 1)
    training_sec = time.time() - started
    model.eval()
    generator = torch.Generator().manual_seed(seed + 777)
    x_T = torch.randn((int(config["lab7"]["n_samples"]), 2), generator=generator)
    samples_std, info = ddpm_sample(
        model,
        schedule,
        x_T,
        sigma_mode=str(config["lab7"]["sigma_mode"]),
        generator=generator,
    )
    samples = standardizer.unstandardize(samples_std.double())
    quality = gmm_sample_quality(
        target, samples, test_original, float(data["bandwidth"]["h"])
    )
    if progress is not None:
        progress.finish()
    summary = {
        "stage": "Lab 7 training run",
        "run_id": run_id,
        "exp_id": exp_id,
        "condition_hash": condition_hash,
        "config_hash": config_hash(config),
        "tag": str(args.tag),
        "seed": seed,
        "schedule": schedule.to_dict(),
        "target": conditions["target"],
        "num_parameters": model.num_parameters(),
        "train_steps": steps,
        "resumed_from": args.resume,
        "training_sec": training_sec,
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "final_val_loss": history[-1]["val_loss"] if history else None,
        "sample_quality": quality,
        "generation": {
            "sampler": "DDPM",
            "n_samples": int(config["lab7"]["n_samples"]),
            "NFE": info["NFE"],
            "time_sec": info["time_sec"],
        },
        "data": data_info,
        "hyperparameters": conditions,
        "environment": manifest["environment"],
        "git": manifest["git"],
        "run_dir": relative_path(run_dir),
    }
    save_json(run_dir / "summary.json", summary)
    torch.save(
        {
            "model": model.state_dict(),
            "run_id": run_id,
            "exp_id": exp_id,
            "schedule": schedule.to_dict(),
            "config": config,
            "config_hash": config_hash(config),
            "condition_hash": condition_hash,
            "num_parameters": model.num_parameters(),
        },
        checkpoint_dir / "model.pt",
    )
    print(json.dumps({"tag": args.tag, "run_id": run_id, "summary": summary}, ensure_ascii=False), flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train one Lab 7 diffusion model")
    parser.add_argument("--config", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--schedule", default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--T", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--progress-plan", default=None)
    parser.add_argument("--progress-run", default=None)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run(args.config, args=args)


if __name__ == "__main__":
    main()
