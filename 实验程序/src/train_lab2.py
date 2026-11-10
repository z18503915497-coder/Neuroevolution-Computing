from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets

from .config import apply_profile, config_hash, experiment_conditions_hash
from .data.augmentations import (
    A2,
    TransformSubset,
    build_eval_transform,
    build_train_transform,
    compute_train_stats,
    cutmix_batch,
    mixup_batch,
)
from .data.cifar10 import make_loader
from .data.fingerprint import cifar10_raw_data_fingerprint
from .data.regimes import build_nested_subsets, load_train_role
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
from .models.vision import ResNet8, ViTTiny
from .profiling.model_profiler import profile_model
from .utils import (
    append_jsonl,
    resolve_program_path,
    get_git_state,
    load_json,
    load_yaml,
    parse_scalar,
    relative_path,
    resolve_data_path,
    resolve_device,
    resolve_project_path,
    save_json,
    seed_everything,
    set_dotted,
)


def load_lab2_config(path: str, overrides: list[str]) -> dict:
    config = copy.deepcopy(load_yaml(Path(path) if Path(path).is_absolute() else resolve_program_path(path)))
    yaml_seed = config.get("experiment", {}).get("seed")
    config.setdefault("profile", {})
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set value must be key=value: {item}")
        key, value = item.split("=", 1)
        if key.strip() == "profile.path":
            set_dotted(config, "profile.path", parse_scalar(value))
    profile_path = config["profile"].get("path")
    if not profile_path:
        raise ValueError("profile.path is required")
    profile = load_yaml(resolve_program_path(profile_path))
    apply_profile(config, profile)
    # Lab 2 seeds are the PDF protocol seeds (1,2,3), not the Lab 0/1 profile base seed.
    if yaml_seed is not None:
        config["experiment"]["seed"] = yaml_seed
    for item in overrides:
        key, value = item.split("=", 1)
        set_dotted(config, key.strip(), parse_scalar(value))
    validate_lab2_config(config)
    return config


def validate_lab2_config(config: dict) -> None:
    required = [
        "experiment.seed",
        "experiment.output_root",
        "data.root",
        "data.split_dir",
        "data.split_seed",
        "data.base_seed",
        "model.name",
        "train.steps",
        "train.batch_size",
        "train.augmentation",
        "optimizer.name",
        "optimizer.lr",
        "lab2.fraction",
        "profile.path",
    ]
    for key in required:
        current = config
        for part in key.split("."):
            if not isinstance(current, dict) or part not in current:
                raise ValueError(f"missing Lab 2 config key: {key}")
            current = current[part]
    if int(config["train"]["steps"]) <= 0:
        raise ValueError("train.steps must be positive")
    if float(config["optimizer"]["lr"]) <= 0:
        raise ValueError("optimizer.lr must be positive")
    if str(config["optimizer"]["name"]).lower() != "adamw":
        raise ValueError("Lab 2 protocol requires AdamW")
    if str(config["model"]["name"]) not in {"resnet8", "vit_tiny"}:
        raise ValueError("model.name must be resnet8 or vit_tiny")
    if float(config["lab2"]["fraction"]) <= 0 or float(config["lab2"]["fraction"]) > 1:
        raise ValueError("lab2.fraction must be in (0,1]")
    policies = [float(x) for x in config["profile"].get("lab2_fractions", [])]
    if policies and not any(abs(float(config["lab2"]["fraction"]) - p) < 1e-12 for p in policies):
        raise ValueError("lab2.fraction must be one of the profile fractions")


def build_model(config: dict) -> nn.Module:
    name = str(config["model"]["name"])
    if name == "resnet8":
        return ResNet8(num_classes=int(config["model"].get("num_classes", 10)))
    if name == "vit_tiny":
        return ViTTiny(
            image_size=int(config["model"].get("image_size", 32)),
            patch_size=int(config["model"].get("patch_size", 4)),
            num_layers=int(config["model"].get("num_layers", 3)),
            num_heads=int(config["model"].get("num_heads", 3)),
            hidden_dim=int(config["model"].get("hidden_dim", 192)),
            mlp_dim=int(config["model"].get("mlp_dim", 768)),
            num_classes=int(config["model"].get("num_classes", 10)),
        )
    raise ValueError(name)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion) -> dict:
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, memory_format=torch.channels_last)
            targets = targets.to(device)
            logits = model(inputs)
            loss = criterion(logits, targets)
            total_loss += float(loss.item()) * targets.numel()
            correct += int((logits.argmax(1) == targets).sum().item())
            count += int(targets.numel())
    return {"loss": total_loss / count, "accuracy": correct / count, "count": count}


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 2 training run")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    config = load_lab2_config(args.config, args.set)
    seed = int(config["experiment"]["seed"])
    threads = config["experiment"].get("num_threads")
    seed_everything(
        seed,
        deterministic=bool(config["experiment"].get("deterministic", True)),
        strict=bool(config["experiment"].get("deterministic_strict", False)),
        num_threads=threads,
    )
    device = resolve_device(config["experiment"].get("device", "cpu"))
    channels_last = bool(config["train"].get("channels_last", True))

    root = resolve_data_path(config["data"]["root"])
    split_dir = resolve_data_path(config["data"].get("split_dir", "实验数据/数据划分"))
    split_seed = int(config["data"]["split_seed"])
    train_dataset = datasets.CIFAR10(root=str(root), train=True, download=False, transform=None)
    test_dataset = datasets.CIFAR10(root=str(root), train=False, download=False, transform=None)
    train_labels = [int(x) for x in train_dataset.targets]
    split_manifest_path = split_dir / f"cifar10_seed{split_seed}.json"
    split_manifest = load_or_create_split(
        path=split_manifest_path,
        dataset_name="cifar10",
        dataset_version="cifar10-python",
        train_labels=train_labels,
        test_size=len(test_dataset),
        split_seed=split_seed,
        val_size=int(config["data"].get("val_size", 5000)),
        cal_size=int(config["data"].get("cal_size", 2000)),
        dataset_size=len(train_dataset) + len(test_dataset),
    )
    roles = split_manifest["roles"]
    base_seed = int(config["data"]["base_seed"])
    fractions = [float(x) for x in config["profile"]["lab2_fractions"]]
    subsets, subset_info = build_nested_subsets(roles["train"], train_labels, fractions, base_seed)
    fraction_key = f"{float(config['lab2']['fraction']):g}"
    if fraction_key not in subsets:
        raise ValueError(f"fraction {fraction_key} not in profile fractions {list(subsets)}")
    subset_indices = subsets[fraction_key]

    stats_cache = resolve_data_path("实验数据/缓存/lab2_train_stats.json")
    if stats_cache.is_file():
        train_stats = load_json(stats_cache)
    else:
        train_stats = compute_train_stats(train_dataset, roles["train"])
        save_json(stats_cache, train_stats)
    mean, std = train_stats["mean"], train_stats["std"]

    augmentation = str(config["train"]["augmentation"]).upper()
    strong_policy = config["profile"].get("lab2_strong_aug")
    train_transform = build_train_transform(augmentation, mean, std, strong_policy)
    eval_transform = build_eval_transform(mean, std)

    train_ds = TransformSubset(train_dataset, subset_indices, train_transform)
    val_ds = TransformSubset(train_dataset, roles["val"], eval_transform)
    test_indices = list(range(len(test_dataset)))
    test_ds = TransformSubset(test_dataset, test_indices, eval_transform)

    train_loader, train_generator = make_loader(
        train_ds,
        batch_size=int(config["train"]["batch_size"]),
        shuffle=True,
        num_workers=int(config["data"].get("num_workers", 0)),
        seed=seed,
    )
    eval_batch = int(config["train"].get("eval_batch_size", 256))
    val_loader, _ = make_loader(val_ds, eval_batch, False, int(config["data"].get("num_workers", 0)), seed + 1)
    test_loader, _ = make_loader(test_ds, eval_batch, False, int(config["data"].get("num_workers", 0)), seed + 2)

    model = build_model(config).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    resources = profile_model(model, device)
    num_parameters = sum(p.numel() for p in model.parameters())
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["optimizer"]["lr"]),
        weight_decay=float(config["optimizer"].get("weight_decay", 0.05)),
    )
    steps = int(config["train"]["steps"])
    warmup_fraction = float(config["scheduler"].get("warmup_fraction", 0.05))

    def lr_lambda(step: int) -> float:
        warmup = max(1, int(warmup_fraction * steps))
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss()
    mixer = None
    mixer_generator = torch.Generator()
    mixer_generator.manual_seed(seed + 777)
    if augmentation == A2:
        strong = str(strong_policy or "").lower()
        if strong.endswith("+mixup"):
            mixer = mixup_batch
        elif strong.endswith("+cutmix"):
            mixer = cutmix_batch

    git_state = get_git_state()
    cfg_hash = config_hash(config)
    condition_hash = experiment_conditions_hash(config)
    raw_fingerprint = cifar10_raw_data_fingerprint(root)
    from .utils import sha256_json
    from .data.fingerprint import compose_data_fingerprint

    subset_fingerprint = sha256_json(subset_indices)
    data_fingerprint = compose_data_fingerprint(
        dataset="cifar10",
        dataset_version="cifar10-python",
        raw_data_fingerprint=raw_fingerprint,
        split_fingerprint=split_manifest["fingerprint"],
        train_subset_indices=subset_indices,
        train_fraction=float(config["lab2"]["fraction"]),
        subset_seed=base_seed,
    )
    exp_id = build_exp_id(condition_hash, data_fingerprint, seed, git_state)
    runs_root = resolve_project_path(config["experiment"]["output_root"])
    run_id, run_dir = create_run_dir(runs_root, exp_id)
    write_resolved_config(run_dir, config)
    data_info = {
        "dataset": "cifar10",
        "dataset_version": "cifar10-python",
        "root": relative_path(root),
        "split_manifest": relative_path(split_manifest_path),
        "split_fingerprint": split_manifest["fingerprint"],
        "label_fingerprint": split_manifest["label_fingerprint"],
        "raw_data_fingerprint": raw_fingerprint,
        "train_subset_fingerprint": subset_fingerprint,
        "split_sizes": split_manifest["sizes"],
        "train_fraction": float(config["lab2"]["fraction"]),
        "train_subset_size": len(subset_indices),
        "subset_seed": base_seed,
        "test_loaded": True,
        "data_fingerprint": data_fingerprint,
        "train_stats": train_stats,
        "official_protocol": False,
        "split_policy": "project-defined Lab 0 split; official course data protocol is missing",
    }
    manifest = build_manifest(
        run_id=run_id,
        exp_id=exp_id,
        config=config,
        config_hash=cfg_hash,
        git_state=git_state,
        data_info=data_info,
        seed=seed,
        device=device,
        num_parameters=num_parameters,
        resume_from=None,
        run_dir=run_dir,
        condition_hash=condition_hash,
    )
    manifest["lab2"] = {
        "fraction": float(config["lab2"]["fraction"]),
        "subset_size": len(subset_indices),
        "subset_fingerprint": subset_fingerprint,
        "base_seed_lab0": base_seed,
        "augmentation": augmentation,
        "strong_policy": strong_policy,
        "steps": steps,
        "batch_size": int(config["train"]["batch_size"]),
        "warmup_fraction": warmup_fraction,
        "weight_decay": float(config["optimizer"].get("weight_decay", 0.05)),
        "optimizer": "adamw",
        "lr": float(config["optimizer"]["lr"]),
        "channels_last": channels_last,
        "comparison_mode": "param_matched",
        "resources": resources,
        "num_threads": torch.get_num_threads(),
    }
    write_manifest(run_dir, manifest)
    write_environment(run_dir, device)
    write_git_artifacts(run_dir, git_state)

    metrics_path = run_dir / "metrics.jsonl"
    steps_path = run_dir / "train_steps.jsonl"
    start = time.perf_counter()
    total_loss = 0.0
    correct = 0
    seen = 0
    step = 0
    epoch = 0
    epoch_records = []
    while step < steps:
        epoch += 1
        epoch_start = time.perf_counter()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_seen = 0
        reached = False
        for inputs, targets in train_loader:
            inputs = inputs.to(device, memory_format=torch.channels_last)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            if mixer is not None:
                inputs, targets_a, targets_b, lam, mix_name = mixer(inputs, targets, mixer_generator)
                logits = model(inputs)
                loss = lam * criterion(logits, targets_a) + (1.0 - lam) * criterion(logits, targets_b)
                batch_correct = (
                    lam * (logits.argmax(1) == targets_a).sum().item()
                    + (1.0 - lam) * (logits.argmax(1) == targets_b).sum().item()
                )
            else:
                logits = model(inputs)
                loss = criterion(logits, targets)
                batch_correct = int((logits.argmax(1) == targets).sum().item())
                mix_name = None
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
            batch = targets.numel()
            total_loss += float(loss.item()) * batch
            correct += int(batch_correct)
            seen += batch
            epoch_loss += float(loss.item()) * batch
            epoch_correct += int(batch_correct)
            epoch_seen += batch
            append_jsonl(
                steps_path,
                {
                    "step": step,
                    "epoch": epoch,
                    "loss": float(loss.item()),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "mixer": mix_name,
                },
            )
            if step % int(config["train"].get("log_every_steps", 500)) == 0:
                print(
                    f"step {step}/{steps} loss={loss.item():.4f} lr={optimizer.param_groups[0]['lr']:.5g}",
                    flush=True,
                )
            if step >= steps:
                reached = True
                break
        append_jsonl(
            metrics_path,
            {
                "epoch": epoch,
                "steps": step,
                "train_loss": epoch_loss / max(1, epoch_seen),
                "train_accuracy": epoch_correct / max(1, epoch_seen),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "epoch_time_sec": time.perf_counter() - epoch_start,
            },
        )
        epoch_records.append(
            {
                "epoch": epoch,
                "steps": step,
                "train_loss": epoch_loss / max(1, epoch_seen),
                "train_accuracy": epoch_correct / max(1, epoch_seen),
            }
        )
        if reached:
            break

    train_time = time.perf_counter() - start
    val_metrics = evaluate(model, val_loader, device, criterion)
    test_metrics = evaluate(model, test_loader, device, criterion) if bool(config["train"].get("evaluate_test", True)) else None

    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "epochs": epoch,
        "seed": seed,
        "config_hash": cfg_hash,
        "condition_hash": condition_hash,
        "run_id": run_id,
        "fraction": float(config["lab2"]["fraction"]),
        "augmentation": augmentation,
        "val_accuracy": val_metrics["accuracy"],
        "test_accuracy": None if test_metrics is None else test_metrics["accuracy"],
        "python_rng": None,
        "numpy_rng": None,
        "torch_rng": torch.get_rng_state(),
    }
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, run_dir / "checkpoints" / "last.pt")
    if abs(float(config["lab2"]["fraction"]) - 1.0) < 1e-12:
        torch.save(checkpoint, run_dir / "checkpoints" / "best.pt")

    summary = {
        "status": "completed",
        "kind": "lab2_train",
        "run_id": run_id,
        "exp_id": exp_id,
        "profile": config.get("profile", {}),
        "seed": seed,
        "model": str(config["model"]["name"]),
        "fraction": float(config["lab2"]["fraction"]),
        "train_subset_size": len(subset_indices),
        "subset_fingerprint": subset_fingerprint,
        "base_seed_lab0": base_seed,
        "augmentation": augmentation,
        "strong_policy": strong_policy,
        "steps": step,
        "batch_size": int(config["train"]["batch_size"]),
        "epochs_completed": epoch,
        "epochs_target_approx": steps * int(config["train"]["batch_size"]) / len(subset_indices),
        "lr": float(config["optimizer"]["lr"]),
        "optimizer": "adamw",
        "weight_decay": float(config["optimizer"].get("weight_decay", 0.05)),
        "final_val_accuracy": val_metrics["accuracy"],
        "final_val_loss": val_metrics["loss"],
        "final_test_accuracy": None if test_metrics is None else test_metrics["accuracy"],
        "final_test_loss": None if test_metrics is None else test_metrics["loss"],
        "num_parameters": num_parameters,
        "resources": resources,
        "train_time_sec": float(train_time),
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
        "checkpoints": {
            "last": "checkpoints/last.pt",
            "best": "checkpoints/best.pt" if abs(float(config["lab2"]["fraction"]) - 1.0) < 1e-12 else None,
        },
        "evidence": {
            "metrics": relative_path(metrics_path),
            "train_steps": relative_path(steps_path),
        },
    }
    save_json(run_dir / "summary.json", summary)
    print(json.dumps({"run_id": run_id, "summary": summary}, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
