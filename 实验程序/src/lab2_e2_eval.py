from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

from .data.augmentations import build_eval_transform
from .data.cifar10 import make_loader
from .diagnostics.corruptions import apply_corruption, corruption_spec
from .engine.manifest import find_run_dir_any, load_manifest
from .models.vision import ResNet8, ViTTiny
from .utils import load_json, load_yaml, relative_path, resolve_data_path, resolve_project_path, save_json, seed_everything


class CorruptionSubset(Dataset):
    def __init__(self, dataset, indices, name, severity, seed, mean, std):
        self.dataset = dataset
        self.indices = list(indices)
        self.name = name
        self.severity = severity
        self.seed = seed
        self.transform = build_eval_transform(mean, std)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        image, target = self.dataset[self.indices[position]]
        tensor = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
        corrupted = apply_corruption(tensor, self.name, self.severity, seed=self.seed, index=position)
        return self.transform(corrupted.permute(1, 2, 0).numpy()), int(target)


def build_model(config: dict):
    name = config["model"]["name"]
    if name == "resnet8":
        return ResNet8(num_classes=int(config["model"].get("num_classes", 10)))
    if name == "vit_tiny":
        return ViTTiny(
            patch_size=int(config["model"].get("patch_size", 4)),
            num_layers=int(config["model"].get("num_layers", 3)),
            num_heads=int(config["model"].get("num_heads", 3)),
            hidden_dim=int(config["model"].get("hidden_dim", 192)),
            mlp_dim=int(config["model"].get("mlp_dim", 768)),
            num_classes=int(config["model"].get("num_classes", 10)),
        )
    raise ValueError(name)


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    count = 0
    hasher = hashlib.sha256()
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, memory_format=torch.channels_last)
            hasher.update(inputs.cpu().numpy().tobytes())
            hasher.update(targets.cpu().numpy().tobytes())
            logits = model(inputs)
            correct += int((logits.argmax(1) == targets.to(device)).sum().item())
            count += int(targets.numel())
    return correct / count, hasher.hexdigest()


def load_run(run_id: str):
    run_dir = find_run_dir_any(run_id)
    summary = load_json(run_dir / "summary.json")
    config = load_yaml(run_dir / "config.resolved.yaml")
    checkpoint_path = run_dir / summary["checkpoints"]["last"]
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(config)
    model.load_state_dict(payload["model"])
    model = model.to(memory_format=torch.channels_last)
    return run_dir, summary, config, model


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 2 E2 corruption evaluation")
    parser.add_argument("--config", default="configs/lab2_e2.yaml")
    parser.add_argument("--cnn-run", required=True)
    parser.add_argument("--vit-run", required=True)
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument("--out", default="实验结果/实验2/分析/E2_corruption_eval.json")
    args = parser.parse_args()

    config = load_yaml(resolve_project_path(args.config) if Path(args.config).is_absolute() else resolve_project_path(args.config))
    # config path may be relative to 实验程序
    if not Path(args.config).is_absolute():
        candidate = resolve_project_path(Path("实验程序") / args.config)
        if candidate.is_file():
            config = load_yaml(candidate)
        else:
            config = load_yaml(resolve_project_path(args.config))
    profile = load_yaml(resolve_project_path("实验程序") / "configs/profiles/P0de9b5.yaml")["profile"]
    corruptions = list(profile["lab2_corruptions"])
    severities = [0, 1, 2, 3]

    seed_everything(args.seed, deterministic=True, num_threads=int(config.get("experiment", {}).get("num_threads", 16)))
    device = torch.device("cpu")
    cnn_dir, cnn_summary, cnn_config, cnn = load_run(args.cnn_run)
    vit_dir, vit_summary, vit_config, vit = load_run(args.vit_run)
    if cnn_summary["seed"] != vit_summary["seed"] or cnn_summary["seed"] != 1:
        raise SystemExit("E2 must use the r=1, seed=1 E1 pair")
    if abs(cnn_summary["fraction"] - 1.0) > 1e-12 or abs(vit_summary["fraction"] - 1.0) > 1e-12:
        raise SystemExit("E2 must use r=1 checkpoints")
    mean = cnn_summary["data"]["train_stats"]["mean"]
    std = cnn_summary["data"]["train_stats"]["std"]

    root = resolve_data_path("实验数据/数据集")
    raw_test = datasets.CIFAR10(root=str(root), train=False, download=False, transform=None)
    indices = list(range(len(raw_test)))
    eval_transform = build_eval_transform(mean, std)
    from .data.augmentations import TransformSubset

    clean_ds = TransformSubset(raw_test, indices, eval_transform)
    clean_loader, _ = make_loader(clean_ds, 256, False, 0, args.seed + 1)
    cnn_clean, _ = evaluate(cnn, clean_loader, device)
    vit_clean, _ = evaluate(vit, clean_loader, device)
    if abs(cnn_clean - cnn_summary["final_test_accuracy"]) > 1e-12 or abs(vit_clean - vit_summary["final_test_accuracy"]) > 1e-12:
        raise SystemExit("clean test accuracy does not match saved summaries")

    table = {}
    previews = []
    for name in corruptions:
        table[name] = {}
        for severity in severities:
            ds = CorruptionSubset(raw_test, indices, name, severity, args.seed, mean, std)
            loader, _ = make_loader(ds, 256, False, 0, args.seed + 2)
            cnn_acc, cnn_checksum = evaluate(cnn, loader, device)
            vit_acc, vit_checksum = evaluate(vit, loader, device)
            if cnn_checksum != vit_checksum:
                raise SystemExit("corrupted datasets differ between models")
            if severity == 0:
                if abs(cnn_acc - cnn_clean) > 1e-12 or abs(vit_acc - vit_clean) > 1e-12:
                    raise SystemExit("severity 0 must match clean accuracy exactly")
            table[name][str(severity)] = {
                "cnn_accuracy": cnn_acc,
                "vit_accuracy": vit_acc,
                "delta_vit_minus_cnn": vit_acc - cnn_acc,
                "corrupted_checksum": cnn_checksum,
                "spec": corruption_spec(name, severity, args.seed),
            }
        levels = [table[name][str(s)] for s in (1, 2, 3)]
        cnn_mean = sum(x["cnn_accuracy"] for x in levels) / 3
        vit_mean = sum(x["vit_accuracy"] for x in levels) / 3
        cnn_delta = [(cnn_clean - x["cnn_accuracy"]) / (cnn_clean + 1e-12) for x in levels]
        vit_delta = [(vit_clean - x["vit_accuracy"]) / (vit_clean + 1e-12) for x in levels]
        clean_diff = vit_clean - cnn_clean
        mean_diff = vit_mean - cnn_mean
        leader_change = (
            clean_diff * mean_diff < 0
            and abs(clean_diff) >= 0.01
            and abs(mean_diff) >= 0.01
        )
        table[name]["summary"] = {
            "cnn_mean_accuracy": cnn_mean,
            "vit_mean_accuracy": vit_mean,
            "cnn_relative_drop": cnn_delta,
            "vit_relative_drop": vit_delta,
            "cnn_mean_relative_drop": sum(cnn_delta) / 3,
            "vit_mean_relative_drop": sum(vit_delta) / 3,
            "clean_difference_vit_minus_cnn": clean_diff,
            "mean_difference_vit_minus_cnn": mean_diff,
            "leader_change": bool(leader_change),
            "leader_change_threshold_pp": 1.0,
        }

    # preview grid: one test image, rows = corruptions, columns = severities
    tiles = []
    source = raw_test[0][0]
    for name in corruptions:
        row = []
        for severity in severities:
            tensor = torch.from_numpy(np.asarray(source, dtype=np.float32) / 255.0).permute(2, 0, 1)
            corrupted = apply_corruption(tensor, name, severity, seed=args.seed, index=0)
            row.append(corrupted)
        tiles.append(torch.stack(row))
    grid = torch.stack(tiles)
    image = (grid.permute(0, 1, 3, 4, 2).reshape(len(corruptions) * 32, len(severities) * 32, 3).numpy() * 255).astype("uint8")
    preview_path = resolve_project_path("实验结果/实验2/分析/E2_corruption_preview.png")
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(preview_path)

    record = {
        "stage": "Lab 2 E2 distribution shift",
        "cnn_run_id": args.cnn_run,
        "vit_run_id": args.vit_run,
        "seed": int(args.seed),
        "corruption_seed": int(args.seed),
        "severities": severities,
        "corruptions": corruptions,
        "clean_accuracy": {"cnn": cnn_clean, "vit": vit_clean},
        "table": table,
        "leader_change_rule": "sign(clean difference) != sign(mean difference) and both |difference| >= 0.01",
        "leader_changes": {
            name: table[name]["summary"]["leader_change"] for name in corruptions
        },
        "preview": relative_path(preview_path),
        "note": "test used only for final numbers; no tuning on test; cal untouched",
        "git": {"cnn_commit": cnn_summary["git"], "vit_commit": vit_summary["git"]},
        "config": {
            "batch_size": 256,
            "models": {"cnn": cnn_config["model"]["name"], "vit": vit_config["model"]["name"]},
            "train_stats": {"mean": mean, "std": std},
        },
    }
    out = resolve_project_path(args.out)
    save_json(out, record)
    for run_dir in (cnn_dir, vit_dir):
        save_json(run_dir / "e2_corruption_evaluation.json", record)
    print("clean:", cnn_clean, vit_clean)
    for name in corruptions:
        s = table[name]["summary"]
        print(name, "cnn_mean", s["cnn_mean_accuracy"], "vit_mean", s["vit_mean_accuracy"], "leader_change", s["leader_change"])
    print("written:", out)


if __name__ == "__main__":
    main()
