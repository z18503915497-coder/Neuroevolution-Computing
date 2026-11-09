from __future__ import annotations

import argparse
import json

import torch

from .config import config_hash, experiment_conditions_hash, load_config
from .data import cifar10 as _cifar10
from .data import fashion_mnist as _fashion_mnist
from .diagnostics.trainability import (
    build_trainability_summary,
    chi_estimates,
    measure_forward_backward,
)
from .engine.manifest import (
    build_exp_id,
    build_manifest,
    create_run_dir,
    write_environment,
    write_git_artifacts,
    write_manifest,
    write_resolved_config,
)
from .models import build_model
from .utils import (
    get_git_state,
    normalize_output_root,
    relative_path,
    resolve_device,
    resolve_project_path,
    save_json,
    seed_everything,
)


def _dataset_module(name: str):
    normalized = str(name).lower()
    if normalized in {"cifar10", "cifar-10"}:
        return _cifar10
    if normalized in {"fashion_mnist", "fashionmnist", "fashion-mnist"}:
        return _fashion_mnist
    raise ValueError(f"unknown dataset: {name}")


def _fixed_probe_batch(dataset, batch_size: int) -> torch.Tensor:
    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset, batch_size=int(batch_size), shuffle=False, num_workers=0, drop_last=False
    )
    inputs, _ = next(iter(loader))
    return inputs


def _chi_check(config: dict, chi: dict) -> dict:
    model_cfg = config["model"]
    init = str(model_cfg.get("init", "he")).lower()
    width = int(model_cfg["width"])
    if init == "he":
        theory = 1.0
    elif init == "xavier":
        theory = 0.5
    elif init == "gaussian":
        sigma = model_cfg.get("gaussian_sigma")
        if sigma is None:
            raise ValueError("gaussian init requires model.gaussian_sigma")
        theory = width * float(sigma) ** 2 / 2.0
    else:
        raise ValueError(f"unknown init scheme: {init}")
    rel_fwd = (
        abs(chi["chi_fwd"] - theory) / theory
        if chi.get("chi_fwd") is not None and theory != 0
        else None
    )
    rel_bwd = (
        abs(chi["chi_bwd"] - theory) / theory
        if chi.get("chi_bwd") is not None and theory != 0
        else None
    )
    threshold = float(config.get("diagnostics", {}).get("chi_threshold", 0.2))
    computable = rel_fwd is not None and rel_bwd is not None
    if not computable:
        status = "not_computable"
    elif rel_fwd <= threshold and rel_bwd <= threshold:
        status = "pass"
    else:
        status = "fail"
    return {
        "chi_theory": theory,
        "rel_err_fwd": rel_fwd,
        "rel_err_bwd": rel_bwd,
        "threshold": threshold,
        "pass_fwd": rel_fwd is not None and rel_fwd <= threshold,
        "pass_bwd": rel_bwd is not None and rel_bwd <= threshold,
        "status": status,
        "reason": chi.get("reason"),
        "note": "acceptance applies to the largest profile depth; evaluate here per run",
    }


def run_probe(
    config: dict,
    *,
    config_path: str | None = None,
    overrides: list[str] | None = None,
) -> dict:
    seed = int(config["experiment"]["seed"])
    seed_everything(
        seed,
        deterministic=bool(config["experiment"].get("deterministic", True)),
        strict=bool(config["experiment"].get("deterministic_strict", False)),
        num_threads=config["experiment"].get("num_threads"),
    )
    device = resolve_device(config["experiment"].get("device", "auto"))
    data_module = _dataset_module(config["data"]["name"])
    datasets, data_info = data_module.load_datasets(config, include_test=False)
    model = build_model(config).to(device)
    diag_cfg = config.get("diagnostics") or {}
    probe_batch_size = int(diag_cfg.get("probe_batch_size", 64))
    if probe_batch_size < 64:
        raise ValueError("probe batch must have B >= 64 (Lab 1 PDF)")
    probe_seed = int(seed) + int(diag_cfg.get("probe_seed_offset", 0))
    inputs = _fixed_probe_batch(datasets["train"], probe_batch_size).to(device)

    model.eval()
    measurement = measure_forward_backward(model, inputs, probe_seed=probe_seed)
    chi = chi_estimates(measurement["activations"], measurement["delta"])
    check = _chi_check(config, chi)
    trainability = build_trainability_summary(measurement)

    git_state = get_git_state()
    cfg_hash = config_hash(config)
    condition_hash = experiment_conditions_hash(config)
    data_fingerprint = data_info["data_fingerprint"]
    exp_id = build_exp_id(condition_hash, data_fingerprint, seed, git_state)
    runs_root = resolve_project_path(
        normalize_output_root(config["experiment"].get("output_root", "实验结果/实验1"))
    )
    run_id, run_dir = create_run_dir(runs_root, exp_id)
    write_resolved_config(run_dir, config)
    manifest = build_manifest(
        run_id=run_id,
        exp_id=exp_id,
        config=config,
        config_hash=cfg_hash,
        git_state=git_state,
        data_info=data_info,
        seed=seed,
        device=device,
        num_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        resume_from=None,
        run_dir=run_dir,
        condition_hash=condition_hash,
    )
    manifest["config_path"] = config_path
    manifest["overrides"] = overrides or []
    manifest["probe"] = {
        "probe_seed": probe_seed,
        "probe_batch_size": probe_batch_size,
        "measurement_mode": "eval",
        "probe_batch_source": "first N samples of the deterministic train subset",
        "u": "fixed unit vector u ~ N(0, I)/||.|| from probe_seed; loss (1.18)",
    }
    write_manifest(run_dir, manifest)
    write_environment(run_dir, device)
    write_git_artifacts(run_dir, git_state)

    save_json(
        run_dir / "probe.json",
        {
            "probe_seed": probe_seed,
            "probe_batch_size": probe_batch_size,
            "measurement": measurement,
            "chi": chi,
            "chi_check": check,
        },
    )
    summary = {
        "status": "completed",
        "kind": "lab1_probe",
        "run_id": run_id,
        "exp_id": exp_id,
        "profile": config.get("profile", {}),
        "seed": seed,
        "probe": {
            "probe_seed": probe_seed,
            "probe_batch_size": probe_batch_size,
            "mode": "eval",
        },
        "chi": chi,
        "chi_check": check,
        "trainability": trainability,
        "num_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "data": data_info,
        "config_hash": cfg_hash,
        "condition_hash": condition_hash,
        "git": {
            "commit": git_state.get("commit"),
            "dirty": bool(git_state.get("dirty")),
            "code_fingerprint": git_state.get("code_fingerprint"),
        },
        "run_dir": relative_path(run_dir),
        "summary_path": relative_path(run_dir / "summary.json"),
        "evidence": {"probe": relative_path(run_dir / "probe.json")},
    }
    save_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 1 pre-training probe (E1)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    run_probe(config, config_path=args.config, overrides=args.set)


if __name__ == "__main__":
    main()
