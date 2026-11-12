# -*- coding: utf-8 -*-
"""Lab 6 training entry: one EBM or one flow, one RUN_ID."""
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
from .diagnostics.density_metrics import (
    flow_nll,
    median_bandwidth,
    sample_quality,
)
from .diagnostics.invertibility import invertibility_error, logdet_check, to_float64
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
from .generative.density import GridDensityEstimator
from .generative.distributions import get_target, load_or_create_datasets
from .generative.ebm import EnergyModel, energy_loss, tail_bound
from .generative.flows import NormalizingFlow
from .generative.samplers import (
    ReplayBuffer,
    langevin_sample,
    reflect_into_domain,
    trajectory_diagnostics,
)
from .utils import (
    append_jsonl,
    get_git_state,
    relative_path,
    resolve_program_path,
    resolve_project_path,
    save_json,
    seed_everything,
    sha256_json,
    load_yaml,
)


def _explicit(overrides: list[str] | None, key: str) -> bool:
    return any(str(item).split("=", 1)[0].strip() == key for item in (overrides or []))


def load_lab6_config(
    path: str | Path,
    *,
    overrides: list[str] | None = None,
    seed: int | None = None,
    target: str | None = None,
    model: str | None = None,
    steps: int | None = None,
    eta: float | None = None,
    kf: int | None = None,
    width: int | None = None,
) -> dict:
    raw = load_yaml(resolve_program_path(path))
    config = load_config(path, overrides)
    profile = config.get("profile", {})
    for field in ("lab6_target", "lab6_eta", "lab6_scale"):
        if field not in profile:
            raise ValueError(f"profile is missing {field}; run src.profile_gen --lab 6 first")
    # Lab 0-5 profile fields must not silently replace Lab 6 architecture or
    # the PDF-mandated optimizer.  Restore the Lab 6 config values.
    raw_model = raw.get("model", {})
    for key in ("name", "width", "depth"):
        if key in raw_model:
            config["model"][key] = raw_model[key]
    if not _explicit(overrides, "optimizer.name"):
        config["optimizer"]["name"] = "adam"
    if not _explicit(overrides, "scheduler.name"):
        config["scheduler"]["name"] = "none"
    yaml_seed = raw.get("experiment", {}).get("seed")
    if seed is None:
        config["experiment"]["seed"] = int(yaml_seed if yaml_seed is not None else 1)
    else:
        config["experiment"]["seed"] = int(seed)
    if target is not None:
        config["lab6"]["target"] = str(target)
    if not config["lab6"].get("target"):
        config["lab6"]["target"] = str(profile["lab6_target"])
    if config["lab6"].get("eta") is None:
        if eta is None:
            config["lab6"]["eta"] = float(profile["lab6_eta"][1])
        else:
            config["lab6"]["eta"] = float(eta)
    if config["lab6"].get("scale_limit") is None:
        config["lab6"]["scale_limit"] = float(profile["lab6_scale"])
    if not _explicit(overrides, "data.name"):
        config["data"]["name"] = str(config["lab6"]["target"])
    if model is not None:
        config["lab6"]["model"] = str(model)
    if steps is not None:
        config["lab6"]["steps"] = int(steps)
    if eta is not None:
        config["lab6"]["eta"] = float(eta)
    if kf is not None:
        config["lab6"]["flow_kf"] = int(kf)
    if width is not None:
        config["lab6"]["energy_width" if str(config["lab6"].get("model")) == "ebm" else "flow_width"] = int(width)
    validate_config(config)
    return config


def build_data(config: dict) -> dict:
    datasets = load_or_create_datasets(
        str(config["lab6"]["target"]), resolve_project_path(config["data"]["root"])
    )
    bandwidth = median_bandwidth(
        datasets["splits"]["train"],
        max_points=int(config["lab6"].get("bandwidth_points", 2000)),
        seed=int(config["lab6"].get("bandwidth_seed", 1729)),
    )
    meta = dict(datasets["meta"])
    meta["bandwidth"] = bandwidth["h"]
    meta["bandwidth_seed"] = bandwidth["selection_seed"]
    meta["data_fingerprint"] = sha256_json(
        {
            "target_meta": datasets["meta"],
            "bandwidth": bandwidth,
        }
    )
    return {"datasets": datasets, "bandwidth": bandwidth, "data_info": meta}


def build_energy(config: dict) -> EnergyModel:
    return EnergyModel(
        input_dim=2,
        width=int(config["lab6"]["energy_width"]),
        hidden_layers=int(config["lab6"]["energy_hidden"]),
        scale=float(config["lab6"]["s"]),
        rmin=float(config["lab6"]["rmin"]),
    )


def build_flow(config: dict, num_layers: int | None = None) -> NormalizingFlow:
    return NormalizingFlow(
        dim=2,
        num_layers=int(num_layers if num_layers is not None else config["lab6"]["flow_kf"]),
        width=int(config["lab6"]["flow_width"]),
        hidden_layers=int(config["lab6"]["flow_hidden"]),
        scale_limit=float(config["lab6"]["scale_limit"]),
    )


def save_checkpoint(
    path: Path,
    *,
    model,
    optimizer,
    step: int,
    kind: str,
    buffer: ReplayBuffer | None,
    history: list[dict],
) -> None:
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": int(step),
        "kind": kind,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "history": list(history),
    }
    if buffer is not None:
        state = buffer.state_dict()
        payload.update(
            {
                "buffer_points": state.points,
                "buffer_size": int(state.size),
                "buffer_generator_state": state.generator_state,
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def restore_checkpoint(payload: dict) -> None:
    if payload.get("python_rng") is not None:
        random.setstate(payload["python_rng"])
    if payload.get("numpy_rng") is not None:
        np.random.set_state(payload["numpy_rng"])
    if payload.get("torch_rng") is not None:
        torch.set_rng_state(payload["torch_rng"])


def train_energy(
    energy: EnergyModel,
    train_x: torch.Tensor,
    config: dict,
    *,
    history: list[dict],
    start_step: int,
    resume: dict | None,
    buffer: ReplayBuffer,
    checkpoint_dir: Path,
    progress: ProgressTracker | None,
) -> dict:
    lab = config["lab6"]
    steps = int(lab["steps"])
    batch_size = int(lab["batch_size"])
    eta = float(lab["eta"])
    temperature = float(lab["temperature"])
    langevin_steps = int(lab["langevin_steps"])
    domain = get_target(str(lab["target"])).domain
    log_every = int(lab.get("log_every", 50))
    checkpoint_every = int(lab.get("checkpoint_every", 500))
    penalty_coefficient = float(lab.get("energy_penalty", 0.0))

    optimizer = torch.optim.Adam(energy.parameters(), lr=float(lab["lr"]))
    if resume is not None:
        if resume.get("optimizer") is not None:
            optimizer.load_state_dict(resume["optimizer"])
        if resume.get("buffer_points") is not None:
            buffer.load_state_dict(
                {
                    "points": resume["buffer_points"],
                    "size": int(resume["buffer_size"]),
                    "generator_state": resume["buffer_generator_state"],
                }
            )
    target = get_target(str(lab["target"]))
    started = time.time()
    for step in range(int(start_step), steps):
        energy.train()
        indices = torch.randint(0, train_x.shape[0], (batch_size,))
        x_pos = train_x[indices]
        x0 = buffer.sample_initial(batch_size)
        x_neg, trajectory = langevin_sample(
            energy,
            x0,
            eta,
            temperature,
            langevin_steps,
            boundary="reflect",
            domain=domain,
            generator=None,
        )
        optimizer.zero_grad(set_to_none=True)
        loss = energy_loss(energy, x_pos, x_neg)
        penalty = None
        if penalty_coefficient > 0.0:
            # The penalty must carry gradients to the parameters; a no_grad
            # wrapper here would silently make the configured coefficient inert.
            e_pos = energy(x_pos)
            e_neg = energy(x_neg.detach())
            penalty = penalty_coefficient * (e_pos.pow(2).mean() + e_neg.pow(2).mean())
            loss = loss + penalty
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite EBM loss at step {step}")
        loss.backward()
        grad_norm = float(
            torch.sqrt(
                sum(
                    parameter.grad.pow(2).sum()
                    for parameter in energy.parameters()
                    if parameter.grad is not None
                )
            ).item()
        )
        optimizer.step()
        buffer.push(x_neg)

        if step % log_every == 0 or step == steps - 1:
            with torch.no_grad():
                e_pos_mean = float(energy(x_pos).mean().item())
                e_neg_mean = float(energy(x_neg).mean().item())
            diagnostics = trajectory_diagnostics(trajectory, energy, target.mode_id)
            record = {
                "step": int(step),
                "loss": float(loss.detach().item()),
                "energy_pos": e_pos_mean,
                "energy_neg": e_neg_mean,
                "grad_norm": grad_norm,
                "buffer_size": int(buffer.size),
                "dk": diagnostics["dk"],
                "energy_trajectory_initial": diagnostics["energy_initial_mean"],
                "energy_trajectory_final": diagnostics["energy_final_mean"],
                "mode_switches_mean": diagnostics["mode_switches_mean"],
                "mode_switch_fraction": diagnostics["mode_switch_fraction"],
            }
            history.append(record)
            append_jsonl(checkpoint_dir / "metrics.jsonl", record)
        if (step + 1) % checkpoint_every == 0 or step == steps - 1:
            save_checkpoint(
                checkpoint_dir / "last.pt",
                model=energy,
                optimizer=optimizer,
                step=step + 1,
                kind="ebm",
                buffer=buffer,
                history=history,
            )
        if progress is not None:
            progress.update(step + 1)
    elapsed = time.time() - started
    return {"elapsed_sec": elapsed, "steps_completed": steps - int(start_step)}


def train_flow(
    flow: NormalizingFlow,
    train_x: torch.Tensor,
    val_x: torch.Tensor,
    config: dict,
    *,
    history: list[dict],
    start_step: int,
    resume: dict | None,
    checkpoint_dir: Path,
    progress: ProgressTracker | None,
) -> dict:
    lab = config["lab6"]
    steps = int(lab["steps"])
    batch_size = int(lab["batch_size"])
    log_every = int(lab.get("log_every", 50))
    checkpoint_every = int(lab.get("checkpoint_every", 500))
    optimizer = torch.optim.Adam(flow.parameters(), lr=float(lab["lr"]))
    if resume is not None and resume.get("optimizer") is not None:
        optimizer.load_state_dict(resume["optimizer"])
    started = time.time()
    for step in range(int(start_step), steps):
        flow.train()
        indices = torch.randint(0, train_x.shape[0], (batch_size,))
        x_batch = train_x[indices]
        loss = -flow.log_prob(x_batch).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite flow loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(
            torch.sqrt(
                sum(
                    parameter.grad.pow(2).sum()
                    for parameter in flow.parameters()
                    if parameter.grad is not None
                )
            ).item()
        )
        optimizer.step()
        if step % log_every == 0 or step == steps - 1:
            with torch.no_grad():
                val_log_prob = flow.log_prob(val_x[:1000])
            record = {
                "step": int(step),
                "loss": float(loss.detach().item()),
                "train_nll_batch": float(loss.detach().item()),
                "val_nll_subset": float(-val_log_prob.mean().item()),
                "grad_norm": grad_norm,
            }
            history.append(record)
            append_jsonl(checkpoint_dir / "metrics.jsonl", record)
        if (step + 1) % checkpoint_every == 0 or step == steps - 1:
            save_checkpoint(
                checkpoint_dir / "last.pt",
                model=flow,
                optimizer=optimizer,
                step=step + 1,
                kind="flow",
                buffer=None,
                history=history,
            )
        if progress is not None:
            progress.update(step + 1)
    elapsed = time.time() - started
    return {"elapsed_sec": elapsed, "steps_completed": steps - int(start_step)}


def evaluate_energy_run(energy: EnergyModel, data: dict, config: dict) -> dict:
    lab = config["lab6"]
    target = data["datasets"]["target"]
    test_x = data["datasets"]["splits"]["test"]
    val_x = data["datasets"]["splits"]["val"]
    bandwidth = float(data["bandwidth"]["h"])
    estimator = GridDensityEstimator(step=float(lab["grid_step"]))
    energy.eval()
    grid = estimator.grid_error(energy, target)
    tail = estimator.tail_mass(energy, radius=float(lab.get("tail_radius", 14.0)))
    centers = target.centers.float()
    with torch.no_grad():
        energy_centers = energy(centers).tolist()
        energy_zero = float(energy(torch.zeros((1, 2), dtype=torch.float32))[0].item())
        energy_test_mean = float(energy(test_x.float()).mean().item())
        energy_val_mean = float(energy(val_x.float()).mean().item())
    samples, trajectory = langevin_sample(
        energy,
        torch.randn((int(lab["n_eval_samples"]), 2)),
        float(lab["eta"]),
        float(lab["temperature"]),
        int(lab["langevin_steps"]),
        boundary="reflect",
        domain=target.domain,
    )
    quality = sample_quality(target, samples.double(), test_x, bandwidth)
    start = time.perf_counter()
    _ = langevin_sample(
        energy,
        torch.randn((int(lab["n_eval_samples"]), 2)),
        float(lab["eta"]),
        float(lab["temperature"]),
        int(lab["langevin_steps"]),
        boundary="reflect",
        domain=target.domain,
        record_trajectory=False,
    )
    generation_sec = time.perf_counter() - start
    outside = float(
        (samples.abs() > float(target.domain_high)).any(dim=-1).to(torch.float64).mean().item()
    )
    return {
        "grid": grid,
        "tail": tail,
        "tail_bound_formula": tail_bound(float(lab["s"]), float(lab["rmin"]), 14.0),
        "energy_at_centers": [float(value) for value in energy_centers],
        "energy_at_zero": energy_zero,
        "energy_test_mean": energy_test_mean,
        "energy_val_mean": energy_val_mean,
        "sample_quality": quality,
        "dk": float((((samples - trajectory[0]) ** 2).sum(dim=-1)).mean().item()),
        "outside_fraction": outside,
        "generation_sec_5000": generation_sec,
        "nominal_on_omega": True,
        "exact_log_prob": False,
        "sampler": {
            "eta": float(lab["eta"]),
            "temperature": float(lab["temperature"]),
            "steps": int(lab["langevin_steps"]),
            "boundary": "reflect",
        },
    }


def evaluate_flow_run(flow: NormalizingFlow, data: dict, config: dict) -> dict:
    lab = config["lab6"]
    target = data["datasets"]["target"]
    test_x = data["datasets"]["splits"]["test"]
    val_x = data["datasets"]["splits"]["val"]
    bandwidth = float(data["bandwidth"]["h"])
    flow.eval()
    val_metrics = flow_nll(flow, val_x.float())
    test_metrics = flow_nll(flow, test_x.float())
    start = time.perf_counter()
    samples = flow.sample(int(lab["n_eval_samples"]))
    generation_sec = time.perf_counter() - start
    quality = sample_quality(target, samples.double(), test_x, bandwidth)
    flow64 = to_float64(flow)
    inv = invertibility_error(flow64, test_x)
    logdet = logdet_check(flow64, test_x[:16])
    return {
        "nll_val": val_metrics,
        "nll_test": test_metrics,
        "sample_quality": quality,
        "generation_sec_5000": generation_sec,
        "invertibility": inv,
        "logdet_check": logdet,
        "exact_log_prob": True,
    }


def run(config_path: str, args) -> dict:
    config = load_lab6_config(
        config_path,
        overrides=args.set,
        seed=args.seed,
        target=args.target,
        model=args.model,
        steps=args.steps,
        eta=args.eta,
        kf=args.kf,
        width=args.width,
    )
    config["experiment"]["tag"] = str(args.tag)
    config["experiment"]["model_class"] = str(config["lab6"]["model"])
    torch.set_num_threads(int(config["experiment"].get("num_threads", 4)))
    seed = int(config["experiment"]["seed"])
    # Seed before data sampling and model construction so initial weights and
    # Langevin noise are process-independent for a fixed seed.
    seed_everything(seed, deterministic=bool(config["experiment"].get("deterministic", True)))
    data = build_data(config)
    train_x = data["datasets"]["splits"]["train"].float()
    val_x = data["datasets"]["splits"]["val"].float()
    model_kind = str(config["lab6"]["model"]).lower()
    if model_kind == "ebm":
        model = build_energy(config)
        buffer = ReplayBuffer(
            capacity=int(config["lab6"]["buffer_capacity"]),
            prestart=float(config["lab6"]["prestart"]),
            seed=seed + 101,
        )
    elif model_kind == "flow":
        model = build_flow(config)
        buffer = None
    else:
        raise ValueError(f"unknown Lab 6 model class: {model_kind}")
    conditions = {
        "lab": 6,
        "model_class": model_kind,
        "target": str(config["lab6"]["target"]),
        "steps": int(config["lab6"]["steps"]),
        "batch_size": int(config["lab6"]["batch_size"]),
        "lr": float(config["lab6"]["lr"]),
        "optimizer": "adam",
        "langevin_steps": int(config["lab6"]["langevin_steps"]),
        "temperature": float(config["lab6"]["temperature"]),
        "eta": float(config["lab6"]["eta"]),
        "energy_width": int(config["lab6"]["energy_width"]),
        "energy_hidden": int(config["lab6"]["energy_hidden"]),
        "s": float(config["lab6"]["s"]),
        "flow_kf": int(config["lab6"]["flow_kf"]),
        "flow_width": int(config["lab6"]["flow_width"]),
        "flow_hidden": int(config["lab6"]["flow_hidden"]),
        "scale_limit": float(config["lab6"]["scale_limit"]),
        "buffer_capacity": int(config["lab6"]["buffer_capacity"]),
        "prestart": float(config["lab6"]["prestart"]),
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

    history: list[dict] = []
    start_step = 0
    resume_payload = None
    if args.resume:
        resume_payload = torch.load(
            resolve_project_path(args.resume), map_location="cpu", weights_only=False
        )
        model.load_state_dict(resume_payload["model"])
        restore_checkpoint(resume_payload)
        start_step = int(resume_payload.get("step", 0))
        history = list(resume_payload.get("history") or [])
    progress = None
    if args.progress_plan:
        progress = ProgressTracker(
            args.progress_plan,
            args.progress_run or args.tag,
            start_step=start_step,
            min_interval_sec=float(config["lab6"].get("progress_interval_sec", 30.0)),
        )
    if model_kind == "ebm":
        training = train_energy(
            model,
            train_x,
            config,
            history=history,
            start_step=start_step,
            resume=resume_payload,
            buffer=buffer,
            checkpoint_dir=checkpoint_dir,
            progress=progress,
        )
        evaluation = evaluate_energy_run(model, data, config)
    else:
        training = train_flow(
            model,
            train_x,
            val_x,
            config,
            history=history,
            start_step=start_step,
            resume=resume_payload,
            checkpoint_dir=checkpoint_dir,
            progress=progress,
        )
        evaluation = evaluate_flow_run(model, data, config)
    if progress is not None:
        progress.finish()

    model.eval()
    summary = {
        "stage": "Lab 6 training run",
        "run_id": run_id,
        "exp_id": exp_id,
        "condition_hash": condition_hash,
        "config_hash": config_hash(config),
        "tag": str(args.tag),
        "seed": seed,
        "model_class": model_kind,
        "target": str(config["lab6"]["target"]),
        "num_parameters": model.num_parameters(),
        "train_steps": int(config["lab6"]["steps"]),
        "resumed_from": args.resume,
        "steps_completed_this_run": training["steps_completed"],
        "training_sec": training["elapsed_sec"],
        "evaluation": evaluation,
        "data": data_info,
        "hyperparameters": conditions,
        "history_last": history[-5:],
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
            "model_class": model_kind,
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
    parser = argparse.ArgumentParser(description="Train one Lab 6 EBM or flow")
    parser.add_argument("--config", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--eta", type=float, default=None)
    parser.add_argument("--kf", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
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
