# -*- coding: utf-8 -*-
"""SimCLR and supervised baseline training for Lab 4."""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import apply_profile, config_hash, experiment_conditions_hash, materialize_runtime_conditions
from .data.fingerprint import cifar10_raw_data_fingerprint
from .data.splits import load_or_create_split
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
from .evaluation.features import extract_features
from .evaluation.linear_probe import train_linear_probe
from .lab4_data import load_lab4_datasets
from .ssl.augmentations import build_view_transform, remove_operation
from .ssl.losses import nt_xent
from .ssl.simclr import build_simclr_model, SupervisedResNet18
from .ssl.views import make_eval_dataset, make_two_view_dataset, worker_init
from .diagnostics.representation import summarize_representation, pair_similarity
from .utils import (
    append_jsonl,
    get_git_state,
    load_yaml,
    parse_scalar,
    relative_path,
    resolve_data_path,
    resolve_project_path,
    resolve_program_path,
    save_json,
    seed_everything,
    sha256_json,
    set_dotted,
)


def load_lab4_config(path: str, overrides: list[str] | None = None) -> dict:
    config = copy.deepcopy(load_yaml(Path(path) if Path(path).is_absolute() else resolve_program_path(path)))
    yaml_seed = config.get("experiment", {}).get("seed")
    config.setdefault("profile", {})
    for item in overrides or []:
        if item.startswith("profile.path="):
            set_dotted(config, "profile.path", parse_scalar(item.split("=", 1)[1]))
    profile = load_yaml(resolve_program_path(config["profile"]["path"]))
    apply_profile(config, profile)
    if yaml_seed is not None:
        config["experiment"]["seed"] = int(yaml_seed)
    for item in overrides or []:
        key, value = item.split("=", 1)
        set_dotted(config, key.strip(), parse_scalar(value))
    for key in ("lab4_tau", "lab4_third_aug", "lab4_label_fractions"):
        if key not in config["profile"]:
            raise ValueError(f"profile is missing {key}; run src.profile_gen --lab 4 first")
    return config


def base_augmentations(config: dict) -> list[dict]:
    third = str(config["profile"]["lab4_third_aug"]).lower()
    third_ops = {
        "grayscale": {"name": "grayscale", "p": 0.2},
        "flip": {"name": "flip", "p": 0.5},
        "blur": {"name": "blur", "p": 0.5, "kernel_size": 3, "sigma": [0.1, 2.0]},
    }
    if third not in third_ops:
        raise ValueError(f"unknown lab4_third_aug: {third}")
    return [
        {"name": "random_resized_crop", "p": 1.0, "scale": [0.08, 1.0]},
        {
            "name": "color_jitter",
            "p": 0.8,
            "brightness": 0.4,
            "contrast": 0.4,
            "saturation": 0.4,
            "hue": 0.1,
        },
        dict(third_ops[third]),
    ]


def _data_info(config: dict, datasets: dict) -> dict:
    manifest = datasets["split_manifest"]
    train_indices = datasets["train_indices"]
    return {
        "dataset": "cifar10",
        "dataset_version": "cifar10-python",
        "split_manifest": datasets["split_path"],
        "split_fingerprint": manifest["fingerprint"],
        "label_fingerprint": manifest["label_fingerprint"],
        "raw_data_fingerprint": cifar10_raw_data_fingerprint(resolve_data_path(config["data"]["root"])),
        "train_indices_sha256": sha256_json(train_indices),
        "train_size": len(train_indices),
        "val_size": len(datasets["val_indices"]),
        "test_size": len(datasets["test_indices"]),
        "cal_read": False,
        "data_fingerprint": sha256_json(
            {
                "split": manifest["fingerprint"],
                "train": sha256_json(train_indices),
            }
        ),
    }


def _make_optimizer(config: dict, model: torch.nn.Module) -> torch.optim.Optimizer:
    opt = config["optimizer"]
    name = str(opt["name"]).lower()
    if name in {"sgd", "sgd_momentum"}:
        return torch.optim.SGD(
            model.parameters(),
            lr=float(opt["lr"]),
            momentum=float(opt.get("momentum", 0.9)),
            weight_decay=float(opt.get("weight_decay", 0.0)),
        )
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=float(opt["lr"]),
            weight_decay=float(opt.get("weight_decay", 0.0)),
        )
    raise ValueError(f"unknown optimizer: {name}")


def _make_scheduler(config: dict, optimizer, epochs: int):
    name = str(config.get("scheduler", {}).get("name", "cosine")).lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)


def _save_features(model, datasets: dict, config: dict, device: torch.device, run_dir: Path) -> dict:
    mean = tuple(config["data"].get("mean", [0.4914, 0.4822, 0.4465]))
    std = tuple(config["data"].get("std", [0.2023, 0.1994, 0.2010]))
    batch_size = int(config["train"].get("feature_batch_size", 256))
    features = {}
    for name, base, indices in (
        ("train", datasets["train_full"], datasets["train_indices"]),
        ("val", datasets["train_full"], datasets["val_indices"]),
        ("test", datasets["test_full"], datasets["test_indices"]),
    ):
        dataset = make_eval_dataset(base, indices, mean=mean, std=std)
        features[name] = extract_features(model, dataset, batch_size=batch_size, device=device)
    path = run_dir / "features.pt"
    torch.save(features, path)
    return {"path": relative_path(path), "splits": {name: int(value["h"].shape[0]) for name, value in features.items()}}


def _diagnostics(
    model,
    train_full,
    diagnostics_indices: list[int],
    pair_indices: list[int],
    config: dict,
    device: torch.device,
) -> dict:
    mean = tuple(config["data"].get("mean", [0.4914, 0.4822, 0.4465]))
    std = tuple(config["data"].get("std", [0.2023, 0.1994, 0.2010]))
    batch_size = int(config["train"].get("diagnostic_batch_size", 256))
    eval_dataset = make_eval_dataset(train_full, diagnostics_indices, mean=mean, std=std)
    features = extract_features(model, eval_dataset, batch_size=batch_size, device=device)
    summary = summarize_representation(features["h"], features.get("z"))
    pair_dataset = make_two_view_dataset(
        train_full,
        pair_indices,
        base_augmentations(config),
        mean=mean,
        std=std,
    )
    pair_loader = DataLoader(pair_dataset, batch_size=batch_size, shuffle=False)
    z1_parts = []
    z2_parts = []
    with torch.no_grad():
        for view1, view2, _labels, _indices in pair_loader:
            h1 = model.forward_features(view1.to(device))
            h2 = model.forward_features(view2.to(device))
            head = getattr(model, "head", None)
            if head is None:
                continue
            z1_parts.append(head(h1).cpu())
            z2_parts.append(head(h2).cpu())
    if z1_parts:
        summary["pairs"] = pair_similarity(torch.cat(z1_parts), torch.cat(z2_parts), random_seed=0)
    return summary


def _probe(
    model,
    train_full,
    datasets: dict,
    config: dict,
    device: torch.device,
) -> dict:
    mean = tuple(config["data"].get("mean", [0.4914, 0.4822, 0.4465]))
    std = tuple(config["data"].get("std", [0.2023, 0.1994, 0.2010]))
    batch_size = int(config["train"].get("feature_batch_size", 256))
    probe_cfg = config["probe"]
    splits = {}
    for name, indices in (
        ("train", datasets["train_indices"]),
        ("val", datasets["val_indices"]),
        ("test", datasets["test_indices"]),
    ):
        dataset = make_eval_dataset(
            train_full if name != "test" else datasets["test_full"],
            indices,
            mean=mean,
            std=std,
        )
        splits[name] = extract_features(model, dataset, batch_size=batch_size, device=device)
    result = train_linear_probe(
        splits["train"]["h"],
        splits["train"]["labels"],
        splits["val"]["h"],
        splits["val"]["labels"],
        splits["test"]["h"],
        splits["test"]["labels"],
        epochs=int(probe_cfg.get("epochs", 100)),
        batch_size=int(probe_cfg.get("batch_size", 512)),
        lr=float(probe_cfg.get("lr", 0.1)),
        weight_decay_grid=tuple(probe_cfg.get("weight_decay_grid", [1e-4, 1e-3, 1e-2])),
        seed=int(config["experiment"]["seed"]),
        device=device,
    )
    result.pop("state_dict", None)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 4 SimCLR / supervised training")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--mode", choices=["simclr", "supervised"], default="simclr")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--remove-aug", action="append", default=[])
    parser.add_argument("--subset-indices", default=None, help="JSON with {'indices': [...]} to replace train split")
    parser.add_argument("--progress-plan", default=None)
    parser.add_argument("--progress-run", default=None)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    config = load_lab4_config(args.config, args.set)
    seed = int(config["experiment"]["seed"])
    seed_everything(
        seed,
        deterministic=bool(config["experiment"].get("deterministic", True)),
        strict=bool(config["experiment"].get("deterministic_strict", False)),
        num_threads=config["experiment"].get("num_threads"),
    )
    device = torch.device(config["experiment"].get("device", "cpu"))
    epochs = int(args.epochs if args.epochs is not None else config["train"]["epochs"])
    datasets = load_lab4_datasets(config)
    subset_info = None
    if args.subset_indices:
        subset = json.loads(Path(args.subset_indices).read_text(encoding="utf-8"))
        datasets["train_indices"] = [int(x) for x in subset["indices"]]
        subset_info = {"path": str(args.subset_indices), "size": len(datasets["train_indices"])}
    mean = tuple(config["data"].get("mean", [0.4914, 0.4822, 0.4465]))
    std = tuple(config["data"].get("std", [0.2023, 0.1994, 0.2010]))

    if args.mode == "simclr":
        specs = base_augmentations(config)
        for name in args.remove_aug:
            specs = remove_operation(specs, name)
        model = build_simclr_model(
            width=int(config["model"]["width"]),
            projection_hidden=int(config["model"].get("projection_hidden", 512)),
            projection_dim=int(config["model"].get("projection_dim", 128)),
        )
    else:
        specs = [
            {"name": "random_resized_crop", "p": 1.0, "scale": [0.08, 1.0]},
            {"name": "flip", "p": 0.5},
        ]
        model = SupervisedResNet18(width=int(config["model"]["width"]), num_classes=10)
    model.to(device)
    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    optimizer = _make_optimizer(config, model)
    scheduler = _make_scheduler(config, optimizer, epochs)

    start_epoch = 0
    global_step = 0
    resume_from = None
    if args.resume_from:
        checkpoint_path = resolve_project_path(args.resume_from)
        if checkpoint_path.is_dir():
            checkpoint_path = checkpoint_path / "checkpoints" / "last.pt"
        payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        start_epoch = int(payload.get("epoch", 0))
        global_step = int(payload.get("global_step", 0))
        resume_from = relative_path(checkpoint_path.parent.parent)

    materialize_runtime_conditions(
        config,
        {
            "mode": args.mode,
            "augmentations": specs,
            "removed_augmentations": list(args.remove_aug),
            "subset": subset_info,
        },
    )
    cfg_hash = config_hash(config)
    condition_hash = experiment_conditions_hash(config)
    data_info = _data_info(config, datasets)
    git_state = get_git_state()
    exp_id = build_exp_id(condition_hash, data_info["data_fingerprint"], seed, git_state)
    run_id, run_dir = create_run_dir(resolve_project_path(config["experiment"]["output_root"]), exp_id)
    write_resolved_config(run_dir, config)
    manifest_record = build_manifest(
        run_id=run_id,
        exp_id=exp_id,
        config=config,
        config_hash=cfg_hash,
        git_state=git_state,
        data_info=data_info,
        seed=seed,
        device=device,
        num_parameters=num_parameters,
        resume_from=resume_from,
        run_dir=run_dir,
        condition_hash=condition_hash,
    )
    manifest_record["lab4"] = {
        "mode": args.mode,
        "tag": args.tag,
        "epochs": epochs,
        "batch_size": int(config["train"]["batch_size"]),
        "tau": float(config["profile"]["lab4_tau"]),
        "third_aug": str(config["profile"]["lab4_third_aug"]),
        "augmentations": specs,
        "removed_augmentations": list(args.remove_aug),
        "model": {"width": int(config["model"]["width"]), "out_dim": 32 * 8},
        "subset": subset_info,
    }
    write_manifest(run_dir, manifest_record)
    write_environment(run_dir, device)
    write_git_artifacts(run_dir, git_state)

    tracker = None
    if args.progress_plan and args.progress_run:
        tracker = ProgressTracker(
            args.progress_plan,
            args.progress_run,
            start_step=global_step,
        )

    metrics_path = run_dir / "metrics.jsonl"
    diagnostics_path = run_dir / "diagnostics.jsonl"
    steps_per_epoch = len(datasets["train_indices"]) // int(config["train"]["batch_size"])
    log_every = int(config["train"].get("log_every_steps", 50))
    eval_every = max(1, int(config["train"].get("eval_every_epochs", 4)))
    diagnostics_count = int(config["train"].get("diagnostics_count", 5000))
    diagnostics_indices = datasets["train_indices"][:diagnostics_count]
    pair_indices = diagnostics_indices[: min(1000, len(diagnostics_indices))]
    probe_history = []
    best_probe = None
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()
    if args.mode == "simclr" and start_epoch == 0:
        probe = _probe(model, datasets["train_full"], datasets, config, device)
        probe["epoch"] = 0
        probe_history.append(probe)
        best_probe = probe
        print(json.dumps({"probe": probe}, ensure_ascii=False), flush=True)
    try:
        for epoch in range(start_epoch, epochs):
            epoch_start = time.perf_counter()
            generator = torch.Generator().manual_seed(seed + epoch)
            if args.mode == "simclr":
                dataset = make_two_view_dataset(
                    datasets["train_full"],
                    datasets["train_indices"],
                    specs,
                    mean=mean,
                    std=std,
                )
                loader = DataLoader(
                    dataset,
                    batch_size=int(config["train"]["batch_size"]),
                    shuffle=True,
                    generator=generator,
                    num_workers=int(config["data"].get("num_workers", 0)),
                    worker_init_fn=worker_init if int(config["data"].get("num_workers", 0)) > 0 else None,
                    drop_last=True,
                )
            else:
                dataset = make_eval_dataset(
                    datasets["train_full"],
                    datasets["train_indices"],
                    mean=mean,
                    std=std,
                )
                loader = DataLoader(
                    dataset,
                    batch_size=int(config["train"]["batch_size"]),
                    shuffle=True,
                    generator=generator,
                    num_workers=int(config["data"].get("num_workers", 0)),
                    worker_init_fn=worker_init if int(config["data"].get("num_workers", 0)) > 0 else None,
                    drop_last=True,
                )
            model.train()
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_count = 0
            for step, batch in enumerate(loader, 1):
                optimizer.zero_grad(set_to_none=True)
                if args.mode == "simclr":
                    view1, view2, _labels, _indices = batch
                    h1, z1 = model(view1.to(device))
                    h2, z2 = model(view2.to(device))
                    loss, negatives, positive_similarity, negative_similarity = nt_xent(
                        z1, z2, tau=float(config["profile"]["lab4_tau"])
                    )
                else:
                    images, labels, _indices = batch
                    logits = model(images.to(device))
                    loss = F.cross_entropy(logits, labels.to(device))
                    correct = int((logits.argmax(dim=-1) == labels.to(device)).sum().item())
                    epoch_correct += correct
                    epoch_count += int(labels.numel())
                loss.backward()
                optimizer.step()
                global_step += 1
                epoch_loss += float(loss.item())
                if tracker is not None:
                    tracker.update(global_step)
                if step % log_every == 0 or step == len(loader):
                    record = {
                        "epoch": epoch + 1,
                        "step": global_step,
                        "loss": float(loss.item()),
                        "lr": float(optimizer.param_groups[0]["lr"]),
                    }
                    if args.mode == "simclr":
                        record["positive_similarity"] = float(positive_similarity.item())
                        record["negative_similarity"] = float(negative_similarity.item())
                    else:
                        record["train_accuracy"] = epoch_correct / max(1, epoch_count)
                    append_jsonl(metrics_path, record)
                if args.max_steps is not None and step >= int(args.max_steps):
                    break
            scheduler.step()
            epoch_time = time.perf_counter() - epoch_start
            epoch_record = {
                "epoch": epoch + 1,
                "train_loss": epoch_loss / max(1, len(loader)),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "epoch_time_sec": float(epoch_time),
                "global_step": global_step,
            }
            if args.mode == "supervised":
                epoch_record["train_accuracy"] = epoch_correct / max(1, epoch_count)
            print(json.dumps(epoch_record, ensure_ascii=False), flush=True)
            append_jsonl(metrics_path, {"epoch_end": True, **epoch_record})

            diagnostics = _diagnostics(
                model,
                datasets["train_full"],
                diagnostics_indices,
                pair_indices,
                config,
                device,
            )
            diagnostics["epoch"] = epoch + 1
            append_jsonl(diagnostics_path, diagnostics)
            if args.mode == "simclr" and ((epoch + 1) % eval_every == 0 or (epoch + 1) == epochs):
                probe = _probe(model, datasets["train_full"], datasets, config, device)
                probe["epoch"] = epoch + 1
                probe_history.append(probe)
                if best_probe is None or probe["test_accuracy"] > best_probe["test_accuracy"]:
                    best_probe = probe
                print(json.dumps({"probe": probe}, ensure_ascii=False), flush=True)
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "seed": seed,
                    "config_hash": cfg_hash,
                },
                run_dir / "checkpoints" / "last.pt",
            )
        if args.mode == "simclr" and (not probe_history or probe_history[-1]["epoch"] != epochs):
            probe = _probe(model, datasets["train_full"], datasets, config, device)
            probe["epoch"] = epochs
            probe_history.append(probe)
            if best_probe is None or probe["test_accuracy"] > best_probe["test_accuracy"]:
                best_probe = probe
    except Exception as error:
        if tracker is not None:
            tracker.fail(str(error))
        raise
    train_time = time.perf_counter() - start_time
    features_info = _save_features(model, datasets, config, device, run_dir)
    summary = {
        "status": "completed",
        "kind": "lab4_train",
        "run_id": run_id,
        "exp_id": exp_id,
        "mode": args.mode,
        "tag": args.tag,
        "seed": seed,
        "epochs": epochs,
        "batch_size": int(config["train"]["batch_size"]),
        "tau": float(config["profile"]["lab4_tau"]),
        "third_aug": str(config["profile"]["lab4_third_aug"]),
        "augmentations": specs,
        "removed_augmentations": list(args.remove_aug),
        "num_parameters": int(num_parameters),
        "probe_history": probe_history,
        "best_probe": best_probe,
        "train_time_sec": float(train_time),
        "data": data_info,
        "git": {
            "commit": git_state.get("commit"),
            "dirty": bool(git_state.get("dirty")),
            "code_fingerprint": git_state.get("code_fingerprint"),
        },
        "config_hash": cfg_hash,
        "condition_hash": condition_hash,
        "resume_from": resume_from,
        "run_dir": relative_path(run_dir),
        "checkpoints": {"last": "checkpoints/last.pt"},
        "features": features_info,
        "subset": subset_info,
        "evidence": {"metrics": relative_path(metrics_path), "diagnostics": relative_path(diagnostics_path)},
    }
    save_json(run_dir / "summary.json", summary)
    if tracker is not None:
        tracker.finish()
    print(json.dumps({"run_id": run_id, "summary": summary}, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
