# -*- coding: utf-8 -*-
"""Frozen visual/audio feature extraction and cache bundles for Lab 9."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch import nn

from .data.ravdess import load_clip_index, load_frames_npz, load_waveform_16k
from .lab9_progress import complete, tracker
from .models.audio_cnn import AudioCNN
from .ssl.simclr import build_simclr_model
from .train_lab2 import build_model
from .utils import load_yaml, resolve_project_path, save_json, sha256_file, sha256_json

PROGRAM_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PROGRAM_ROOT.parent
INDEX_PATH = PROJECT_ROOT / "实验数据/数据划分/ravdess_index.json"
ENCODER_REGISTRY = PROGRAM_ROOT / "configs/lab9_encoders.yaml"
FEATURE_ROOT = PROJECT_ROOT / "实验数据/缓存/lab9/features"
FEATURE_META_PATH = PROJECT_ROOT / "实验数据/数据划分/lab9_features.json"


class NormalizedEncoder(nn.Module):
    def __init__(self, model: nn.Module, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.model.forward_features((images - self.mean) / self.std)


def load_visual_encoder(
    encoder_name: str,
    *,
    device: str = "cpu",
    registry_path: str | Path = ENCODER_REGISTRY,
) -> tuple[NormalizedEncoder, dict]:
    registry = load_yaml(registry_path)
    if encoder_name not in registry["encoders"]:
        raise ValueError(f"unknown visual encoder: {encoder_name}")
    entry = dict(registry["encoders"][encoder_name])
    checkpoint_path = resolve_project_path(entry["checkpoint"])
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"encoder checkpoint not found: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = load_yaml(resolve_project_path(entry["config"]))
    if entry["arch"] == "ssl_resnet18":
        model = build_simclr_model(width=int(entry.get("width", 32)))
    else:
        model = build_model(config)
    model.load_state_dict(payload["model"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    normalizer = registry["normalization"]
    encoder = NormalizedEncoder(model, normalizer["mean"], normalizer["std"]).to(device).eval()
    with torch.no_grad():
        probe = encoder.forward_features(torch.zeros(1, 3, int(registry["input_size"]), int(registry["input_size"])))
    meta = {
        "name": encoder_name,
        "arch": str(entry["arch"]),
        "run_id": str(entry.get("run_id")),
        "checkpoint": str(checkpoint_path.relative_to(PROJECT_ROOT)),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "config": str(resolve_project_path(entry["config"]).relative_to(PROJECT_ROOT)),
        "feature_dim": int(probe.shape[1]),
        "input_size": int(registry["input_size"]),
        "normalization": normalizer,
        "frozen": True,
    }
    return encoder, meta


def select_5fps_indices(times: np.ndarray, *, fps: float = 5.0, tolerance: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Pick at most one valid frame per 5 fps slot; missing slots stay missing."""
    times = np.asarray(times, dtype=np.float64)
    if times.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    slots = np.floor(times * float(fps) + 0.5).astype(np.int64)
    indices = []
    chosen_times = []
    for slot in np.unique(slots):
        candidates = np.flatnonzero(slots == slot)
        target = slot / float(fps)
        differences = np.abs(times[candidates] - target)
        best = int(candidates[int(np.argmin(differences))])
        if differences.min() <= float(tolerance):
            indices.append(best)
            chosen_times.append(times[best])
    order = np.argsort(chosen_times)
    return np.asarray(indices, dtype=np.int64)[order], np.asarray(chosen_times, dtype=np.float64)[order]


def _feature_size(encoder: nn.Module, input_size: int) -> int:
    with torch.no_grad():
        probe = encoder.forward_features(torch.zeros(1, 3, input_size, input_size))
    return int(probe.shape[1])


def extract_visual_clip(
    record: dict,
    encoder: nn.Module,
    *,
    input_size: int,
    device: str = "cpu",
) -> dict | None:
    payload = load_frames_npz(resolve_project_path(record["frame_npz"]))
    indices, times = select_5fps_indices(payload["times"])
    if indices.size == 0:
        return None
    frames = torch.from_numpy(payload["frames"][indices]).permute(0, 3, 1, 2).float() / 255.0
    frames = TF.resize(frames, [int(input_size), int(input_size)], antialias=True)
    with torch.no_grad():
        features = encoder.forward_features(frames.to(device)).cpu().numpy().astype(np.float32)
    return {"features": features, "times": times.astype(np.float32)}


def extract_visual_features(
    encoder_name: str,
    *,
    overwrite: bool = False,
    device: str = "cpu",
) -> dict:
    encoder, meta = load_visual_encoder(encoder_name, device=device)
    input_size = int(meta["input_size"])
    output_root = FEATURE_ROOT / f"visual_{encoder_name}"
    output_root.mkdir(parents=True, exist_ok=True)
    clips = load_clip_index(INDEX_PATH)
    if not clips:
        raise RuntimeError("RAVDESS index is empty; run src.lab9_preprocess first")
    done_before = 0 if overwrite else sum(
        1 for record in clips if (output_root / f"{record['clip_id']}.npz").is_file()
    )
    progress = tracker("visual_features", start_step=done_before)
    done_count = int(done_before)
    processed = 0
    for position, record in enumerate(clips, start=1):
        output_path = output_root / f"{record['clip_id']}.npz"
        if output_path.is_file() and not overwrite:
            continue
        result = extract_visual_clip(record, encoder, input_size=input_size, device=device)
        if result is None:
            np.savez(output_path, features=np.zeros((0, int(meta["feature_dim"])), dtype=np.float32),
                     times=np.zeros((0,), dtype=np.float32), has_video=np.array(False))
        else:
            np.savez(output_path, features=result["features"], times=result["times"],
                     has_video=np.array(True))
        processed += 1
        done_count += 1
        progress.update(done_count)
        if position % 100 == 0:
            print(f"[visual] {position}/{len(clips)} clips", flush=True)
    progress.finish()
    complete("visual_features")
    bundle_path = FEATURE_ROOT / f"visual_{encoder_name}.npz"
    bundle_meta = pack_per_clip_features(
        output_root, clips, bundle_path,
        {
            **meta,
            "fps": 5.0,
            "frame_selection": "one valid 10fps frame nearest to each 5fps slot, tolerance 0.1 s",
            "preprocess_index": str(INDEX_PATH.relative_to(PROJECT_ROOT)),
            "preprocess_index_sha256": sha256_file(INDEX_PATH),
            "processed_now": int(processed),
        },
    )
    return bundle_meta


def extract_audio_clip(
    record: dict,
    model: AudioCNN,
    *,
    device: str = "cpu",
) -> dict | None:
    waveform, sample_rate = load_waveform_16k(resolve_project_path(record["audio_16k"]))
    if sample_rate != 16000:
        raise ValueError(f"expected 16 kHz audio, got {sample_rate}")
    tensor = torch.from_numpy(waveform).unsqueeze(0).to(device)
    with torch.no_grad():
        features, mask = model.forward_features(tensor)
    features = features[0][mask[0]].cpu().numpy().astype(np.float32)
    times = (
        np.arange(features.shape[0], dtype=np.float64)
        * model.feature_step_samples / float(model.sample_rate)
    )
    return {"features": features, "times": times.astype(np.float32)}


def extract_audio_features(
    audio_checkpoint: str | Path,
    *,
    overwrite: bool = False,
    device: str = "cpu",
) -> dict:
    checkpoint_path = resolve_project_path(audio_checkpoint)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = payload.get("config", {})
    model = AudioCNN(
        num_classes=int(cfg.get("num_classes", 8)),
        visual_dim=int(cfg.get("visual_dim", 128)),
        n_mels=int(cfg.get("n_mels", 64)),
        n_fft=int(cfg.get("n_fft", 400)),
        hop_length=int(cfg.get("hop_length", 160)),
        sample_rate=int(cfg.get("sample_rate", 16000)),
    )
    model.load_state_dict(payload["model"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    output_root = FEATURE_ROOT / "audio_cnn"
    output_root.mkdir(parents=True, exist_ok=True)
    clips = load_clip_index(INDEX_PATH)
    if not clips:
        raise RuntimeError("RAVDESS index is empty; run src.lab9_preprocess first")
    done_before = 0 if overwrite else sum(
        1 for record in clips if (output_root / f"{record['clip_id']}.npz").is_file()
    )
    progress = tracker("audio_features", start_step=done_before)
    done_count = int(done_before)
    processed = 0
    for position, record in enumerate(clips, start=1):
        output_path = output_root / f"{record['clip_id']}.npz"
        if output_path.is_file() and not overwrite:
            continue
        result = extract_audio_clip(record, model, device=device)
        np.savez(output_path, features=result["features"], times=result["times"])
        processed += 1
        done_count += 1
        progress.update(done_count)
        if position % 100 == 0:
            print(f"[audio] {position}/{len(clips)} clips", flush=True)
    progress.finish()
    complete("audio_features")
    bundle_path = FEATURE_ROOT / "audio_cnn.npz"
    meta = {
        "name": "audio_cnn",
        "arch": "audio_cnn",
        "checkpoint": str(checkpoint_path.relative_to(PROJECT_ROOT)),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "feature_dim": int(model.out_dim),
        "sample_rate": int(model.sample_rate),
        "nhop": int(model.hop_length),
        "time_reduction": int(model.time_reduction),
        "feature_step_samples": int(model.feature_step_samples),
        "frozen": True,
        "preprocess_index": str(INDEX_PATH.relative_to(PROJECT_ROOT)),
        "preprocess_index_sha256": sha256_file(INDEX_PATH),
        "processed_now": int(processed),
    }
    return pack_per_clip_features(output_root, clips, bundle_path, meta)


def pack_per_clip_features(per_clip_root: Path, clips: list[dict], bundle_path: Path, meta: dict) -> dict:
    features = []
    times = []
    offsets = [0]
    clip_ids = []
    has_video = []
    feature_dim = None
    for record in clips:
        path = Path(per_clip_root) / f"{record['clip_id']}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"missing feature file: {path}")
        with np.load(path, allow_pickle=False) as payload:
            array = payload["features"].astype(np.float32)
            time_array = payload["times"].astype(np.float32)
            present = bool(payload["has_video"]) if "has_video" in payload.files else True
        if feature_dim is None:
            feature_dim = int(array.shape[1]) if array.ndim == 2 else None
        if array.ndim != 2 or (feature_dim is not None and array.shape[1] != feature_dim):
            raise ValueError(f"inconsistent feature shape for {record['clip_id']}: {array.shape}")
        features.append(array)
        times.append(time_array)
        offsets.append(offsets[-1] + int(array.shape[0]))
        clip_ids.append(record["clip_id"])
        has_video.append(present)
    packed_features = np.concatenate(features, axis=0) if features else np.zeros((0, feature_dim or 0), dtype=np.float32)
    packed_times = np.concatenate(times, axis=0) if times else np.zeros((0,), dtype=np.float32)
    meta = dict(meta)
    meta.update(
        {
            "clips": len(clips),
            "frames": int(packed_features.shape[0]),
            "feature_dim": int(packed_features.shape[1]) if packed_features.size else int(feature_dim or 0),
            "clips_without_features": sum(1 for value in has_video if not value),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    meta["fingerprint"] = sha256_json(
        {
            "meta": meta,
            "features_sha256": hashlib.sha256(packed_features.tobytes()).hexdigest(),
            "offsets_sha256": hashlib.sha256(np.asarray(offsets, dtype=np.int64).tobytes()).hexdigest(),
        }
    )
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        bundle_path,
        features=packed_features,
        times=packed_times,
        offsets=np.asarray(offsets, dtype=np.int64),
        clip_ids=np.asarray(clip_ids, dtype=str),
        has_features=np.asarray(has_video, dtype=bool),
        meta=np.asarray(json.dumps(meta, ensure_ascii=False)),
    )
    return meta


def load_feature_bundle(path: str | Path) -> dict:
    with np.load(Path(path), allow_pickle=False) as payload:
        return {
            "features": payload["features"],
            "times": payload["times"],
            "offsets": payload["offsets"],
            "clip_ids": [str(value) for value in payload["clip_ids"]],
            "has_features": payload["has_features"].astype(bool),
            "meta": json.loads(str(payload["meta"])),
        }


def clip_feature(bundle: dict, clip_id: str) -> np.ndarray:
    try:
        index = bundle["clip_ids"].index(clip_id)
    except ValueError as error:
        raise KeyError(f"clip not in feature bundle: {clip_id}") from error
    start = int(bundle["offsets"][index])
    end = int(bundle["offsets"][index + 1])
    return bundle["features"][start:end]


def clip_has_features(bundle: dict, clip_id: str) -> bool:
    try:
        index = bundle["clip_ids"].index(clip_id)
    except ValueError as error:
        raise KeyError(f"clip not in feature bundle: {clip_id}") from error
    return bool(bundle["has_features"][index])


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Extract Lab 9 frozen features")
    sub = parser.add_subparsers(dest="mode", required=True)
    visual = sub.add_parser("visual")
    visual.add_argument("--encoder", default="ssl_lab4")
    visual.add_argument("--overwrite", action="store_true")
    audio = sub.add_parser("audio")
    audio.add_argument("--checkpoint", required=True)
    audio.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.mode == "visual":
        meta = extract_visual_features(args.encoder, overwrite=args.overwrite)
    else:
        meta = extract_audio_features(args.checkpoint, overwrite=args.overwrite)
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()


def write_feature_registry(
    visual_path: str | Path,
    audio_path: str | Path,
    output_path: str | Path = FEATURE_META_PATH,
) -> dict:
    visual = load_feature_bundle(visual_path)
    audio = load_feature_bundle(audio_path)
    payload = {
        "stage": "Lab 9 frozen feature registry",
        "visual": visual["meta"],
        "audio": audio["meta"],
        "visual_bundle": str(Path(visual_path).resolve().relative_to(PROJECT_ROOT)),
        "audio_bundle": str(Path(audio_path).resolve().relative_to(PROJECT_ROOT)),
        "clip_ids_match": visual["clip_ids"] == audio["clip_ids"],
        "cal_read": False,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if not payload["clip_ids_match"]:
        raise ValueError("visual and audio feature clip order differs")
    save_json(Path(output_path), payload)
    return payload
