# -*- coding: utf-8 -*-
"""Train, validate and freeze the Lab 9 audio CNN on RAVDESS train actors."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data.ravdess import load_waveform_16k
from .engine.progress import ProgressTracker
from .lab9_common import (
    INDEX_PATH,
    PROJECT_ROOT,
    create_lab9_run,
    load_clips,
    load_lab9_config,
    metrics_only,
    save_metrics_jsonl,
    split_fingerprint,
    write_summary,
)
from .lab9_features import load_feature_bundle
from .lab9_progress import complete, tracker
from .models.audio_cnn import AudioCNN
from .utils import resolve_project_path, save_json, seed_everything, sha256_file, sha256_json


class WaveformDataset(Dataset):
    def __init__(self, records: list[dict]):
        self.records = list(records)
        self.cache = {}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        if index not in self.cache:
            record = self.records[index]
            waveform, sample_rate = load_waveform_16k(resolve_project_path(record["audio_16k"]))
            if sample_rate != 16000:
                raise ValueError(f"unexpected sample rate {sample_rate}")
            self.cache[index] = torch.from_numpy(waveform)
        return {
            "waveform": self.cache[index],
            "length": int(self.cache[index].numel()),
            "label": int(self.records[index]["label"]),
            "clip_id": self.records[index]["clip_id"],
        }


def collate_waveforms(items: list[dict]) -> dict:
    max_length = max(1, max(int(item["length"]) for item in items))
    waveform = torch.zeros(len(items), max_length)
    for index, item in enumerate(items):
        waveform[index, : item["length"]] = item["waveform"]
    return {
        "waveform": waveform,
        "lengths": torch.tensor([item["length"] for item in items], dtype=torch.long),
        "labels": torch.tensor([item["label"] for item in items], dtype=torch.long),
        "clip_ids": [item["clip_id"] for item in items],
    }


def compute_mel_stats(model: AudioCNN, loader: DataLoader, *, max_batches: int = 100) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    total = torch.zeros(model.mel_mean.numel(), dtype=torch.float64)
    total_sq = torch.zeros_like(total)
    count = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if batch_index >= max_batches:
                break
            mel = model.log_mel(batch["waveform"])
            # [B, 1, M, T] -> [M]
            values = mel.permute(0, 2, 1, 3).reshape(-1, mel.shape[2])
            total += values.double().sum(dim=0)
            total_sq += values.double().pow(2).sum(dim=0)
            count += values.shape[0]
    mean = total / max(1, count)
    variance = (total_sq / max(1, count) - mean.pow(2)).clamp_min(1e-8)
    return mean.float().numpy(), variance.sqrt().float().numpy()


def evaluate_audio(model: AudioCNN, loader: DataLoader, *, device: torch.device) -> dict:
    from .diagnostics.metrics import confusion_matrix, macro_f1, per_class_f1

    model.eval()
    probs = []
    labels = []
    clip_ids = []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["waveform"].to(device), batch["lengths"].to(device))
            probs.append(torch.softmax(logits, dim=-1).cpu())
            labels.append(batch["labels"].cpu())
            clip_ids.extend(batch["clip_ids"])
    probs_t = torch.cat(probs)
    labels_t = torch.cat(labels)
    prediction = probs_t.argmax(dim=-1).numpy()
    labels_np = labels_t.numpy()
    return {
        "macro_f1": macro_f1(prediction, labels_np, num_classes=8),
        "accuracy": float((prediction == labels_np).mean()),
        "confusion_matrix": confusion_matrix(prediction, labels_np, num_classes=8).tolist(),
        "per_class_f1": per_class_f1(prediction, labels_np, num_classes=8).tolist(),
        "mean_confidence": float(probs_t.max(dim=-1).values.mean()),
        "probs": probs_t,
        "labels": labels_t,
        "clip_ids": clip_ids,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Lab 9 audio CNN")
    parser.add_argument("--config", default="configs/lab9_audio.yaml")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    config = load_lab9_config(args.config, args.set)
    seed = int(config["experiment"]["seed"])
    device = torch.device(str(config["experiment"]["device"]))
    seed_everything(
        seed,
        deterministic=bool(config["experiment"]["deterministic"]),
        num_threads=int(config["experiment"]["num_threads"]),
    )
    train_records = load_clips(roles=("train",), require_complete=False)
    val_records = load_clips(roles=("val",), require_complete=False)
    if not train_records or not val_records:
        raise SystemExit("train/val records are empty; finish preprocessing first")
    batch_size = int(config["train"]["batch_size"])
    train_loader = DataLoader(
        WaveformDataset(train_records),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_waveforms,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        WaveformDataset(val_records),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_waveforms,
    )
    model_config = {
        "num_classes": int(config["model"]["num_classes"]),
        "visual_dim": int(config["model"]["visual_dim"]),
        "n_mels": int(config["model"]["n_mels"]),
        "n_fft": int(config["model"]["n_fft"]),
        "hop_length": int(config["model"]["hop_length"]),
        "sample_rate": int(config["model"]["sample_rate"]),
    }
    model = AudioCNN(**model_config).to(device)
    mean, std = compute_mel_stats(model, train_loader)
    model.set_mel_stats(mean, std)
    num_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    data_info = {
        "dataset": "RAVDESS",
        "subset": "Audio-Video speech, 01-01-*.mp4, audio track from the same MP4",
        "index": str(INDEX_PATH.relative_to(PROJECT_ROOT)),
        "index_sha256": sha256_file(INDEX_PATH),
        "split_fingerprint": split_fingerprint(),
        "train_clips": len(train_records),
        "val_clips": len(val_records),
        "cal_read": False,
        "data_fingerprint": sha256_json(
            {
                "index": sha256_file(INDEX_PATH),
                "train": [record["clip_id"] for record in train_records],
                "val": [record["clip_id"] for record in val_records],
            }
        ),
    }
    run_id, run_dir, manifest = create_lab9_run(
        config, data_info=data_info, num_parameters=num_parameters
    )
    print(json.dumps({"run_id": run_id, "run_dir": str(run_dir)}, ensure_ascii=False), flush=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["optimizer"]["lr"]),
        weight_decay=float(config["optimizer"].get("weight_decay", 0.0)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(config["train"]["epochs"])
    )
    criterion = nn.CrossEntropyLoss()
    progress = tracker("audio_cnn_train")
    best_state = None
    best_val = None
    best_epoch = None
    stale = 0
    history = []
    global_step = 0
    for epoch in range(1, int(config["train"]["epochs"]) + 1):
        model.train()
        total_loss = 0.0
        count = 0
        for batch in train_loader:
            waveform = batch["waveform"].to(device)
            lengths = batch["lengths"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(waveform, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            global_step += 1
            total_loss += float(loss.item()) * labels.numel()
            count += int(labels.numel())
            progress.update(global_step)
        scheduler.step()
        val = evaluate_audio(model, val_loader, device=device)
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": total_loss / max(1, count),
            "val_macro_f1": val["macro_f1"],
            "val_accuracy": val["accuracy"],
            "val_mean_confidence": val["mean_confidence"],
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        print(
            f"[audio] epoch {epoch} loss={record['train_loss']:.4f} "
            f"val_macro_f1={val['macro_f1']:.4f} val_acc={val['accuracy']:.4f}",
            flush=True,
        )
        improved = best_val is None or val["macro_f1"] > best_val["macro_f1"] + 1e-12
        if improved:
            best_epoch = epoch
            best_val = val
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= int(config["train"]["patience"]):
                print(f"[audio] early stop at epoch {epoch}", flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    progress.finish()
    complete("audio_cnn_train")
    checkpoint_dir = Path(run_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "config": model_config,
        "mel_mean": np.asarray(mean, dtype=np.float32),
        "mel_std": np.asarray(std, dtype=np.float32),
        "epoch": int(best_epoch),
        "val_macro_f1": float(best_val["macro_f1"]),
        "seed": int(seed),
        "run_id": run_id,
    }
    torch.save(payload, checkpoint_dir / "best.pt")
    torch.save(payload, checkpoint_dir / "last.pt")
    save_metrics_jsonl(Path(run_dir) / "metrics.jsonl", history)
    np.savez(
        Path(run_dir) / "predictions_val.npz",
        probs=best_val["probs"].numpy().astype(np.float32),
        labels=best_val["labels"].numpy().astype(np.int64),
        clip_ids=np.asarray(best_val["clip_ids"], dtype=str),
    )
    summary = {
        "run_id": run_id,
        "exp_id": manifest["exp_id"],
        "stage": "Lab 9 audio CNN",
        "model": model_config,
        "num_parameters": int(num_parameters),
        "best_epoch": int(best_epoch),
        "best_val": metrics_only(best_val),
        "history": history,
        "mel_mean": mean.tolist(),
        "mel_std": std.tolist(),
        "data": data_info,
        "profile": config["profile"],
        "git": manifest["git"],
        "checkpoint_best": str((checkpoint_dir / "best.pt").relative_to(PROJECT_ROOT)),
        "checkpoint_best_sha256": sha256_file(checkpoint_dir / "best.pt"),
        "cal_read": False,
    }
    write_summary(Path(run_dir), summary)
    save_json(Path(run_dir) / "audio_config.json", model_config)
    print(json.dumps({"run_id": run_id, "summary": summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
