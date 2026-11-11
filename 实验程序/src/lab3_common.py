# -*- coding: utf-8 -*-
"""Shared Lab 3 configuration, model, data and evaluation helpers."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import apply_profile, config_hash, experiment_conditions_hash
from .data.synthetic_sequence import (
    INPUT_VOCAB_SIZE,
    OUTPUT_SIZE,
    TASKS,
    dataset_fingerprint,
    load_sequence_dataset,
)
from .models.sequence import SequenceTransformer
from .utils import (
    get_dotted,
    load_yaml,
    parse_scalar,
    resolve_data_path,
    resolve_program_path,
    set_dotted,
    sha256_json,
)


def load_lab3_config(path: str, overrides: list[str] | None = None) -> dict:
    config_path = Path(path) if Path(path).is_absolute() else resolve_program_path(path)
    config = copy.deepcopy(load_yaml(config_path))
    yaml_seed = config.get("experiment", {}).get("seed")
    config.setdefault("profile", {})
    for item in overrides or []:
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
    # Lab 3 seeds are the PDF common seeds 1,2,3, not the Lab 0 profile base seed.
    if yaml_seed is not None:
        config["experiment"]["seed"] = int(yaml_seed)
    for item in overrides or []:
        key, value = item.split("=", 1)
        set_dotted(config, key.strip(), parse_scalar(value))
    if config["model"].get("depth") is None:
        config["model"]["depth"] = int(config["profile"]["lab3_depth"])
    if config["model"].get("max_len") is None:
        config["model"]["max_len"] = int(config["profile"]["lab3_train_max"])
    if config["lab3"].get("task") is None:
        config["lab3"]["task"] = str(config["profile"]["lab3_task"])
    if config["lab3"].get("train_max") is None:
        config["lab3"]["train_max"] = int(config["profile"]["lab3_train_max"])
    validate_lab3_config(config)
    return config


def validate_lab3_config(config: dict) -> None:
    required = [
        "experiment.seed",
        "experiment.output_root",
        "data.root",
        "data.name",
        "model.name",
        "model.d",
        "model.heads",
        "model.depth",
        "model.mlp_ratio",
        "model.max_len",
        "model.position_mode",
        "model.position_rule",
        "model.attention_backend",
        "train.steps",
        "train.batch_size",
        "optimizer.name",
        "optimizer.lr",
        "lab3.task",
        "lab3.train_max",
        "profile.path",
    ]
    for key in required:
        current = config
        for part in key.split("."):
            if not isinstance(current, dict) or part not in current:
                raise ValueError(f"missing Lab 3 config key: {key}")
            current = current[part]
    if str(config["model"]["name"]) != "sequence_transformer":
        raise ValueError("Lab 3 model.name must be sequence_transformer")
    if str(config["lab3"]["task"]) not in TASKS:
        raise ValueError(f"unknown Lab 3 task: {config['lab3']['task']}")
    if int(config["model"]["d"]) <= 0 or int(config["model"]["d"]) % int(config["model"]["heads"]) != 0:
        raise ValueError("model.d must be positive and divisible by model.heads")
    if int(config["model"]["depth"]) <= 0:
        raise ValueError("model.depth must be positive")
    if str(config["optimizer"]["name"]).lower() != "adamw":
        raise ValueError("Lab 3 protocol requires AdamW")
    if float(config["optimizer"]["lr"]) <= 0:
        raise ValueError("optimizer.lr must be positive")
    if int(config["train"]["steps"]) <= 0:
        raise ValueError("train.steps must be positive")
    if int(config["train"]["batch_size"]) <= 0:
        raise ValueError("train.batch_size must be positive")
    if str(config["model"]["position_mode"]).lower() not in {"none", "learned", "sinusoidal", "rope"}:
        raise ValueError("unknown position_mode")
    if str(config["model"]["position_rule"]).upper() not in {"P1", "P2", "P3"}:
        raise ValueError("unknown position_rule")
    if str(config["model"]["attention_backend"]).lower() not in {"math", "sdpa"}:
        raise ValueError("unknown attention_backend")


def build_lab3_model(config: dict, seed: int | None = None) -> SequenceTransformer:
    model_cfg = config["model"]
    return SequenceTransformer(
        vocab_size=INPUT_VOCAB_SIZE,
        num_classes=OUTPUT_SIZE,
        d=int(model_cfg["d"]),
        heads=int(model_cfg["heads"]),
        depth=int(model_cfg["depth"]),
        mlp_ratio=int(model_cfg["mlp_ratio"]),
        max_len=int(model_cfg["max_len"]),
        position_mode=str(model_cfg["position_mode"]),
        position_rule=str(model_cfg["position_rule"]),
        attention_backend=str(model_cfg["attention_backend"]),
        seed=int(config["experiment"]["seed"] if seed is None else seed),
    )


def dataset_dir(config: dict) -> Path:
    return resolve_data_path(config["data"]["root"]) / f"lab3_{config['lab3']['task']}"


def load_dataset_manifest(config: dict) -> dict:
    path = dataset_dir(config) / "dataset_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Lab 3 dataset manifest not found: {path}; run src.lab3_data first")
    return json.loads(path.read_text(encoding="utf-8"))


def load_split(config: dict, name: str) -> dict:
    return load_sequence_dataset(dataset_dir(config) / f"{name}.pt")


def build_data_info(config: dict, manifest: dict) -> dict:
    seed = int(config["experiment"]["seed"])
    train_key = f"train_s{seed}"
    generation = str(manifest.get("train_generation", "saved"))
    train_meta = manifest["files"].get(train_key)
    if generation == "saved" and train_meta is None:
        raise KeyError(f"dataset manifest has no {train_key}; available: {sorted(manifest['files'])}")
    data_fingerprint = sha256_json(manifest)
    return {
        "dataset": f"lab3_{config['lab3']['task']}",
        "dataset_version": "synthetic-v1",
        "root": str(dataset_dir(config)),
        "task": config["lab3"]["task"],
        "train_max": int(config["lab3"]["train_max"]),
        "dataset_manifest": str(dataset_dir(config) / "dataset_manifest.json"),
        "dataset_manifest_fingerprint": sha256_json(manifest),
        "train_generation": generation,
        "train_seed": seed,
        "train_seeds": [int(x) for x in manifest.get("train_seeds", [])],
        "train_file": train_key if train_meta is not None else None,
        "train_file_sha256": train_meta["sha256"] if train_meta is not None else None,
        "train_array_fingerprint": train_meta["fingerprint"] if train_meta is not None else None,
        "train_fraction": 1.0,
        "train_subset_size": int(train_meta["tokens_shape"][0]) if train_meta is not None else None,
        "test_lengths": [int(x) for x in manifest["test_lengths"]],
        "test_count_per_length": int(manifest["test_count"]),
        "cal_loaded": False,
        "data_fingerprint": data_fingerprint,
        "official_protocol": False,
        "split_policy": "synthetic generator manifest from Lab 3 PDF section 6",
    }


def condition_hashes(config: dict) -> tuple[str, str]:
    return config_hash(config), experiment_conditions_hash(config)


def _target_mask(batch: dict) -> torch.BoolTensor:
    return batch["targets"] != -100


def evaluate_dataset(
    model: SequenceTransformer,
    batch: dict,
    *,
    device: torch.device,
    batch_size: int,
    return_attention: bool = False,
) -> dict:
    tokens = batch["tokens"]
    targets = batch["targets"]
    answer_positions = batch["answer_positions"]
    source_positions = batch["source_positions"]
    total_loss = 0.0
    correct = 0
    count = 0
    attention_batches = []
    answer_parts = []
    source_parts = []
    model.eval()
    with torch.no_grad():
        for start in range(0, tokens.shape[0], batch_size):
            stop = min(start + batch_size, tokens.shape[0])
            x = tokens[start:stop].to(device)
            y = targets[start:stop].to(device)
            if return_attention:
                logits, attentions = model(x, return_attention=True)
                attention_batches.append([attention.detach().cpu() for attention in attentions])
                answer_parts.append(answer_positions[start:stop].cpu())
                source_parts.append(source_positions[start:stop].cpu())
            else:
                logits = model(x)
            flat_logits = logits.reshape(-1, logits.shape[-1])
            flat_targets = y.reshape(-1)
            mask = flat_targets != -100
            loss = F.cross_entropy(flat_logits[mask], flat_targets[mask], reduction="sum")
            total_loss += float(loss.item())
            correct += int((flat_logits[mask].argmax(-1) == flat_targets[mask]).sum().item())
            count += int(mask.sum().item())
    result = {
        "loss": total_loss / max(1, count),
        "accuracy": correct / max(1, count),
        "count": count,
        "task": batch.get("task"),
        "length": int(tokens.shape[1]),
    }
    if return_attention:
        # concatenate blocks: list of (B,h,L,L) per block
        merged = []
        for block_index in range(len(attention_batches[0])):
            merged.append(torch.cat([batch_attention[block_index] for batch_attention in attention_batches], dim=0))
        result["attention"] = merged
        result["answer_positions"] = torch.cat(answer_parts, dim=0)
        result["source_positions"] = torch.cat(source_parts, dim=0)
    return result


def data_fingerprint_for_manifest(manifest: dict) -> str:
    return sha256_json(manifest)
