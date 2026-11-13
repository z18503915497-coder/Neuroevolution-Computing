# -*- coding: utf-8 -*-
"""Shared Lab 8 infrastructure: Lab 2 checkpoints, CIFAR-10 roles, logits."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .train_lab2 import build_model
from .utils import load_json, resolve_data_path, resolve_program_path, resolve_project_path

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)
MODEL_ARCH = {"cnn": "resnet8", "vit": "vit_tiny"}
ROLES = ("train", "val", "cal", "test")


class NormalizedModel(nn.Module):
    """Wrap a Lab 2 model so that its input is [0,1] pixels.

    Normalization becomes the first layer, as required by Lab 8; the wrapped
    parameters are exactly the saved Lab 2 checkpoint.
    """

    def __init__(self, model: nn.Module, mean=CIFAR_MEAN, std=CIFAR_STD):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model((x - self.mean) / self.std)

    def forward_features(self, x: torch.Tensor, **kwargs):
        return self.model.forward_features((x - self.mean) / self.std, **kwargs)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_lab8_config(path: str | Path) -> dict:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = resolve_program_path(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    checkpoints_path = config.get("checkpoints_path")
    if checkpoints_path:
        reference = Path(checkpoints_path)
        if not reference.is_absolute():
            reference = resolve_program_path(reference)
        config["checkpoints"] = yaml.safe_load(reference.read_text(encoding="utf-8"))["checkpoints"]
    return config


def load_lab2_model(run_id: str, *, device: str = "cpu") -> tuple[NormalizedModel, dict, dict]:
    run_dir = resolve_project_path("实验结果/实验2") / run_id
    summary = load_json(run_dir / "summary.json")
    config = yaml.safe_load((run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
    checkpoint_path = run_dir / "checkpoints" / "last.pt"
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(config)
    model.load_state_dict(payload["model"])
    model.to(device)
    model.eval()
    stats_path = resolve_data_path("实验数据/缓存/lab2_train_stats.json")
    if stats_path.is_file():
        train_stats = load_json(stats_path)
    else:
        train_stats = summary.get("data", {}).get("train_stats")
    if not train_stats:
        raise RuntimeError("Lab 2 train normalization statistics are missing")
    wrapper = NormalizedModel(model, mean=train_stats["mean"], std=train_stats["std"]).to(device)
    wrapper.eval()
    meta = {
        "run_id": run_id,
        "arch": summary["model"],
        "seed": int(summary["seed"]),
        "fraction": float(summary["fraction"]),
        "checkpoint": str(checkpoint_path.relative_to(resolve_project_path("."))),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "test_accuracy_recorded": summary.get("final_test_accuracy"),
        "git_commit": summary.get("git", {}).get("commit"),
        "data_fingerprint": summary.get("data", {}).get("data_fingerprint"),
    }
    return wrapper, meta, config


class SVHNTestDataset(Dataset):
    """SVHN test images from the project-local npz; labels are never used."""

    def __init__(self, path: str | Path):
        with np.load(Path(path), allow_pickle=False) as payload:
            self.images = np.asarray(payload["images"], dtype=np.uint8)
        if self.images.ndim != 4 or self.images.shape[1:] != (3, 32, 32):
            raise ValueError(f"unexpected SVHN image shape: {self.images.shape}")

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, index: int):
        image = torch.from_numpy(self.images[index]).float() / 255.0
        return image, -1


def load_svhn_test(config: dict) -> dict:
    entry = config.get("ood", {}).get("svhn", {})
    if not bool(entry.get("available", False)):
        return {"available": False, "reason": entry.get("note", "SVHN not available")}
    npz_path = resolve_project_path(entry["npz"])
    manifest_path = resolve_project_path(entry["manifest"])
    if not npz_path.is_file() or not manifest_path.is_file():
        return {"available": False, "reason": "SVHN npz or manifest is missing"}
    manifest = load_json(manifest_path)
    dataset = SVHNTestDataset(npz_path)
    if int(manifest["num_images"]) != len(dataset):
        raise ValueError("SVHN manifest and npz disagree on the number of images")
    return {"available": True, "dataset": dataset, "info": manifest}


def load_cifar10_roles(config: dict) -> tuple[datasets.CIFAR10, datasets.CIFAR10, dict]:
    root = resolve_data_path(config["data"]["root"])
    train_full = datasets.CIFAR10(root=str(root), train=True, download=False,
                                  transform=transforms.ToTensor())
    test_full = datasets.CIFAR10(root=str(root), train=False, download=False,
                                 transform=transforms.ToTensor())
    manifest_path = resolve_data_path(config["data"]["split_dir"]) / f"cifar10_seed{config['data']['split_seed']}.json"
    manifest = load_json(manifest_path)
    return train_full, test_full, manifest


def role_dataset(train_full, test_full, manifest: dict, role: str) -> Subset:
    if role not in ROLES:
        raise ValueError(f"unknown role: {role}")
    indices = list(manifest["roles"][role])
    source = test_full if role == "test" else train_full
    return Subset(source, indices)


def collect_logits(model: nn.Module, dataset, indices: list[int] | None = None, *,
                   batch_size: int = 256, device: str = "cpu") -> dict:
    subset = dataset if indices is None else Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    logits_out = []
    labels_out = []
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            logits_out.append(model(images.to(device)).cpu())
            labels_out.append(labels.cpu())
    return {
        "logits": torch.cat(logits_out).numpy().astype(np.float32),
        "labels": torch.cat(labels_out).numpy().astype(np.int64),
    }


def collect_corrupted_logits(model: nn.Module, dataset, indices: list[int], *,
                             name: str, severity: int, seed: int, role: str,
                             batch_size: int = 256, device: str = "cpu") -> dict:
    """Collect logits for a corrupted role; severity 0 returns the clean input."""
    from .corruptions.image import apply_corruption

    logits_out = []
    labels_out = []
    ids_out = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start + batch_size]
            batch = [dataset[index] for index in batch_indices]
            images = torch.stack([item[0] for item in batch])
            labels = torch.tensor([item[1] for item in batch])
            for position, index in enumerate(batch_indices):
                images[position] = apply_corruption(
                    images[position], name, severity, seed=seed, index=index
                )
            logits_out.append(model(images.to(device)).cpu())
            labels_out.append(labels)
            ids_out.extend(f"{role}:{index}" for index in batch_indices)
    return {
        "logits": torch.cat(logits_out).numpy().astype(np.float32),
        "labels": torch.cat(labels_out).numpy().astype(np.int64),
        "object_ids": ids_out,
    }


def collect_subset_logits(model: nn.Module, dataset, indices: list[int], *, role: str,
                          batch_size: int = 256, device: str = "cpu") -> dict:
    data = collect_logits(model, dataset, indices, batch_size=batch_size, device=device)
    data["object_ids"] = [f"{role}:{index}" for index in indices]
    return data


def save_logits(path: str | Path, logits: np.ndarray, labels: np.ndarray,
                object_ids: list[str], meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, logits=logits.astype(np.float32),
                        labels=labels.astype(np.int64),
                        object_ids=np.asarray(object_ids, dtype=str),
                        meta=np.asarray(json.dumps(meta, ensure_ascii=False)))


def load_logits(path: str | Path) -> dict:
    with np.load(Path(path), allow_pickle=False) as payload:
        return {
            "logits": payload["logits"],
            "labels": payload["labels"],
            "object_ids": [str(x) for x in payload["object_ids"]],
            "meta": json.loads(str(payload["meta"])),
        }
