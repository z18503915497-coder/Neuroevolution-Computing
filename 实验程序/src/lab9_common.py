# -*- coding: utf-8 -*-
"""Shared Lab 9 infrastructure: config, feature datasets, runs and metrics."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data.ravdess import load_clip_index, load_split_manifest, validate_clip_roles
from .diagnostics.metrics import confusion_matrix, macro_f1, per_class_f1
from .engine.manifest import (
    build_exp_id,
    build_manifest,
    create_run_dir,
    write_environment,
    write_git_artifacts,
    write_manifest,
    write_resolved_config,
)
from .lab9_features import clip_feature, clip_has_features, load_feature_bundle
from .lab9_progress import OUTPUT_ROOT, complete, tracker
from .multimodal.fusion import build_fusion_model, count_trainable_parameters
from .utils import (
    get_git_state,
    load_yaml,
    resolve_program_path,
    resolve_project_path,
    save_json,
    seed_everything,
    sha256_json,
)

PROGRAM_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PROGRAM_ROOT.parent
INDEX_PATH = PROJECT_ROOT / "实验数据/数据划分/ravdess_index.json"
SPLIT_PATH = PROJECT_ROOT / "实验数据/数据划分/ravdess_actor_split.json"
DEFAULT_PROFILE = "configs/profiles/P0de9b5.yaml"
ROLES = ("train", "val", "test")  # cal is intentionally never read


def load_lab9_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Lab 9-specific config loader.

    The profile is attached as provenance, but ``apply_profile`` is not called:
    it would force ``experiment.seed`` to the Lab 0 base seed and
    ``optimizer.name`` to the Lab 1 optimizer.  Those overwrites are desirable
    in Labs 0-8 but would silently change Lab 9.
    """
    config_path = Path(path) if Path(path).is_absolute() else resolve_program_path(path)
    config = copy.deepcopy(load_yaml(config_path))
    config.setdefault("experiment", {})
    config.setdefault("data", {})
    config.setdefault("train", {})
    config.setdefault("optimizer", {})
    config.setdefault("profile", {})
    profile_rel = str(config["profile"].get("path", DEFAULT_PROFILE))
    profile_doc = load_yaml(resolve_program_path(profile_rel))
    profile = profile_doc.get("profile", profile_doc)
    attached = {
        "path": profile_rel,
        "id": profile["id"],
        "student_id_hash": profile["student_id_hash"],
        "base_seed": int(profile["base_seed"]),
        "test_only": bool(profile.get("test_only", False)),
    }
    for key in ("lab9_visual_encoder", "lab9_encoder", "lab9_p_drop", "lab9_gate"):
        if key not in profile:
            raise ValueError(f"profile is missing {key}; run src.profile_gen --lab 9 first")
        attached[key] = profile[key]
    config["profile"] = attached
    config["experiment"].setdefault("seed", 1)
    config["experiment"].setdefault("device", "cpu")
    config["experiment"].setdefault("deterministic", True)
    config["experiment"].setdefault("num_threads", 8)
    config["data"].setdefault("num_workers", 0)
    config["train"].setdefault("amp", False)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set value must be key=value, got: {item}")
        key, value = item.split("=", 1)
        _set_dotted(config, key.strip(), _parse(value))
    validate_lab9_config(config)
    return config


def _parse(value: str):
    text = value.strip()
    if text.lower() in {"true", "false"}:
        return text.lower() == "true"
    if text.lower() in {"none", "null"}:
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _set_dotted(mapping: dict, key: str, value) -> None:
    parts = key.split(".")
    current = mapping
    for part in parts[:-1]:
        current = current.setdefault(part, {})
    current[parts[-1]] = value


def validate_lab9_config(config: dict) -> None:
    required = [
        ("experiment.name", config.get("experiment", {}).get("name")),
        ("experiment.output_root", config.get("experiment", {}).get("output_root")),
        ("data.index", config.get("data", {}).get("index")),
        ("data.split", config.get("data", {}).get("split")),
        ("train.epochs", config.get("train", {}).get("epochs")),
        ("train.batch_size", config.get("train", {}).get("batch_size")),
        ("optimizer.name", config.get("optimizer", {}).get("name")),
        ("optimizer.lr", config.get("optimizer", {}).get("lr")),
    ]
    missing = [name for name, value in required if value is None]
    if missing:
        raise ValueError(f"missing Lab 9 config keys: {', '.join(missing)}")
    if int(config["experiment"]["seed"]) < 0:
        raise ValueError("experiment.seed must be non-negative")
    if int(config["train"]["epochs"]) <= 0 or int(config["train"]["batch_size"]) <= 0:
        raise ValueError("train.epochs and train.batch_size must be positive")
    if "train" in config and "amp" not in config["train"]:
        raise ValueError("train.amp must be explicit in Lab 9 configs")
    for key in ("lab9_visual_encoder", "lab9_encoder", "lab9_p_drop", "lab9_gate"):
        if key not in config.get("profile", {}):
            raise ValueError(f"profile provenance is missing {key}")


def lab9_config_hash(config: dict) -> str:
    return sha256_json(config)


def lab9_condition_hash(config: dict) -> str:
    conditions = copy.deepcopy(config)
    conditions.get("experiment", {}).pop("seed", None)
    return sha256_json(conditions)


def load_clips(*, require_complete: bool = False, roles: tuple[str, ...] = ROLES) -> list[dict]:
    split = load_split_manifest(SPLIT_PATH)
    clips = load_clip_index(INDEX_PATH)
    if not clips:
        raise RuntimeError("RAVDESS index is empty; run src.lab9_preprocess first")
    clips = [clip for clip in clips if clip.get("role") in roles]
    validate_clip_roles(clips, split, roles=roles)
    if require_complete:
        clips = [clip for clip in clips if int(clip.get("valid_frames", 0)) > 0]
    return clips


def split_fingerprint() -> str:
    split = load_split_manifest(SPLIT_PATH)
    return str(split["fingerprint"])


def data_fingerprint(visual_meta: dict, audio_meta: dict) -> str:
    return sha256_json(
        {
            "split": split_fingerprint(),
            "index_sha256": visual_meta.get("preprocess_index_sha256"),
            "visual": visual_meta.get("fingerprint"),
            "audio": audio_meta.get("fingerprint"),
        }
    )


def create_lab9_run(
    config: dict,
    *,
    data_info: dict,
    num_parameters: int,
    resume_from: str | None = None,
):
    git_state = get_git_state(PROJECT_ROOT)
    condition_hash = lab9_condition_hash(config)
    config_hash = lab9_config_hash(config)
    exp_id = build_exp_id(
        condition_hash,
        data_info["data_fingerprint"],
        int(config["experiment"]["seed"]),
        git_state,
    )
    run_id, run_dir = create_run_dir(OUTPUT_ROOT, exp_id)
    manifest = build_manifest(
        run_id=run_id,
        exp_id=exp_id,
        config=config,
        config_hash=config_hash,
        git_state=git_state,
        data_info=data_info,
        seed=int(config["experiment"]["seed"]),
        device=torch.device(str(config["experiment"].get("device", "cpu"))),
        num_parameters=int(num_parameters),
        resume_from=resume_from,
        run_dir=run_dir,
        condition_hash=condition_hash,
    )
    write_manifest(run_dir, manifest)
    write_resolved_config(run_dir, config)
    write_environment(run_dir, torch.device(str(config["experiment"].get("device", "cpu"))))
    write_git_artifacts(run_dir, git_state)
    return run_id, run_dir, manifest


class FeatureDataset(Dataset):
    def __init__(self, records: list[dict], visual_bundle: dict, audio_bundle: dict):
        self.records = list(records)
        self.visual_bundle = visual_bundle
        self.audio_bundle = audio_bundle
        self.visual_dim = int(visual_bundle["features"].shape[1]) if visual_bundle["features"].size else 0
        self.audio_dim = int(audio_bundle["features"].shape[1]) if audio_bundle["features"].size else 0

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        visual_present = clip_has_features(self.visual_bundle, record["clip_id"])
        audio_present = clip_has_features(self.audio_bundle, record["clip_id"])
        visual = clip_feature(self.visual_bundle, record["clip_id"]).astype(np.float32)
        audio = clip_feature(self.audio_bundle, record["clip_id"]).astype(np.float32)
        if visual.size == 0:
            visual = np.zeros((1, self.visual_dim), dtype=np.float32)
        if audio.size == 0:
            audio = np.zeros((1, self.audio_dim), dtype=np.float32)
        return {
            "visual": torch.from_numpy(visual),
            "audio": torch.from_numpy(audio),
            "visual_mask": torch.full((visual.shape[0],), bool(visual_present), dtype=torch.bool),
            "audio_mask": torch.full((audio.shape[0],), bool(audio_present), dtype=torch.bool),
            "label": int(record["label"]),
            "clip_id": record["clip_id"],
            "index": int(index),
        }


def collate_feature_batch(items: list[dict]) -> dict:
    batch = len(items)
    visual_dim = int(items[0]["visual"].shape[1])
    audio_dim = int(items[0]["audio"].shape[1])
    max_visual = max(1, max(int(item["visual"].shape[0]) for item in items))
    max_audio = max(1, max(int(item["audio"].shape[0]) for item in items))
    visual = torch.zeros(batch, max_visual, visual_dim)
    audio = torch.zeros(batch, max_audio, audio_dim)
    visual_mask = torch.zeros(batch, max_visual, dtype=torch.bool)
    audio_mask = torch.zeros(batch, max_audio, dtype=torch.bool)
    for index, item in enumerate(items):
        v = int(item["visual"].shape[0])
        a = int(item["audio"].shape[0])
        visual[index, :v] = item["visual"]
        audio[index, :a] = item["audio"]
        visual_mask[index, :v] = item["visual_mask"]
        audio_mask[index, :a] = item["audio_mask"]
    return {
        "visual": visual,
        "audio": audio,
        "visual_mask": visual_mask,
        "audio_mask": audio_mask,
        "labels": torch.tensor([item["label"] for item in items], dtype=torch.long),
        "clip_ids": [item["clip_id"] for item in items],
        "indices": torch.tensor([item["index"] for item in items], dtype=torch.long),
    }


def make_feature_loader(
    records: list[dict],
    visual_bundle: dict,
    audio_bundle: dict,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int = 0,
) -> DataLoader:
    dataset = FeatureDataset(records, visual_bundle, audio_bundle)
    generator = torch.Generator().manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=0,
        collate_fn=collate_feature_batch,
        generator=generator if shuffle else None,
    )


def model_forward(model: nn.Module, batch: dict) -> dict:
    mask_v = batch["visual_mask"].any(dim=1)
    mask_a = batch["audio_mask"].any(dim=1)
    output = model(
        batch["visual"],
        batch["audio"],
        mask_v,
        mask_a,
        visual_mask=batch["visual_mask"],
        audio_mask=batch["audio_mask"],
    )
    return {
        "logits": output.logits,
        "probs": output.probs,
        "gate": output.gate,
    }


def evaluate_model(model: nn.Module, loader: DataLoader, *, num_classes: int = 8) -> dict:
    model.eval()
    probs = []
    labels = []
    gates = []
    clip_ids = []
    with torch.no_grad():
        for batch in loader:
            output = model_forward(model, batch)
            probs.append(output["probs"].cpu())
            labels.append(batch["labels"].cpu())
            if output["gate"] is not None:
                gates.append(output["gate"].cpu())
            clip_ids.extend(batch["clip_ids"])
    probs_t = torch.cat(probs)
    labels_t = torch.cat(labels)
    prediction = probs_t.argmax(dim=-1).numpy()
    labels_np = labels_t.numpy()
    gate_t = torch.cat(gates) if gates else None
    return {
        "macro_f1": macro_f1(prediction, labels_np, num_classes=num_classes),
        "accuracy": float((prediction == labels_np).mean()),
        "confusion_matrix": confusion_matrix(prediction, labels_np, num_classes=num_classes).tolist(),
        "per_class_f1": per_class_f1(prediction, labels_np, num_classes=num_classes).tolist(),
        "mean_confidence": float(probs_t.max(dim=-1).values.mean()),
        "probs": probs_t,
        "labels": labels_t,
        "gate": gate_t,
        "clip_ids": clip_ids,
    }


def train_feature_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    config: dict,
    device: torch.device,
    max_epochs: int,
    patience: int = 8,
    modality_dropout: float = 0.0,
    seed: int = 0,
    progress=None,
    num_classes: int = 8,
) -> dict:
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(config["optimizer"]["lr"]),
        weight_decay=float(config["optimizer"].get("weight_decay", 0.0)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    criterion = nn.CrossEntropyLoss()
    best_state = None
    best_val = None
    best_epoch = None
    stale = 0
    history = []
    global_step = 0
    rng = np.random.default_rng(int(seed))
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        count = 0
        for batch in train_loader:
            batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
            if modality_dropout > 0:
                from .multimodal.modality_mask import sample_dropout_batch

                mask_v, mask_a = sample_dropout_batch(rng, modality_dropout, batch["labels"].shape[0])
                batch["visual_mask"] = batch["visual_mask"] & mask_v[:, None]
                batch["audio_mask"] = batch["audio_mask"] & mask_a[:, None]
            optimizer.zero_grad(set_to_none=True)
            output = model_forward(model, batch)
            loss = criterion(output["logits"], batch["labels"])
            loss.backward()
            optimizer.step()
            global_step += 1
            total_loss += float(loss.item()) * batch["labels"].numel()
            count += int(batch["labels"].numel())
            if progress is not None:
                progress.update(global_step)
        scheduler.step()
        train_loss = total_loss / max(1, count)
        val = evaluate_model(model, val_loader, num_classes=num_classes)
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss,
            "val_macro_f1": val["macro_f1"],
            "val_accuracy": val["accuracy"],
            "val_mean_confidence": val["mean_confidence"],
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        print(
            f"[train] epoch {epoch} train_loss={train_loss:.4f} "
            f"val_macro_f1={val['macro_f1']:.4f} val_acc={val['accuracy']:.4f}",
            flush=True,
        )
        improved = best_val is None or val["macro_f1"] > best_val["macro_f1"] + 1e-12
        if improved:
            best_val = val
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= int(patience):
                print(f"[train] early stop at epoch {epoch}", flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_val": best_val,
        "best_state": best_state,
        "global_step": global_step,
    }


def save_predictions(run_dir: Path, result: dict) -> None:
    gate = result.get("gate")
    np.savez(
        Path(run_dir) / "predictions.npz",
        probs=result["probs"].numpy().astype(np.float32),
        labels=result["labels"].numpy().astype(np.int64),
        clip_ids=np.asarray(result["clip_ids"], dtype=str),
        gate=np.asarray([] if gate is None else gate.numpy(), dtype=np.float32),
    )


def metrics_only(result: dict) -> dict:
    return {
        key: value
        for key, value in result.items()
        if key not in {"probs", "labels", "gate", "clip_ids"}
    }


def save_metrics_jsonl(path: Path, history: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in history:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_summary(run_dir: Path, summary: dict) -> None:
    save_json(Path(run_dir) / "summary.json", summary)


def build_model_from_config(config: dict, visual_dim: int, audio_dim: int) -> nn.Module:
    model_config = config["model"]
    kind = str(model_config["fusion"])
    hidden_dim = int(model_config["hidden_dim"])
    num_classes = int(model_config.get("num_classes", 8))
    if kind == "late":
        raise ValueError("late fusion has no trainable torch model")
    if kind in {"ctrl_video", "ctrl_audio"}:
        modality = "visual" if kind == "ctrl_video" else "audio"
        from .multimodal.fusion import UnimodalModel

        input_dim = visual_dim if modality == "visual" else audio_dim
        return UnimodalModel(input_dim, hidden_dim, num_classes, modality)
    return build_fusion_model(
        kind,
        visual_dim=visual_dim,
        audio_dim=audio_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        fusion_dim=int(model_config.get("fusion_dim", 64)),
        gate_type=str(config["profile"]["lab9_gate"]),
    )


def run_feature_model(
    config: dict,
    *,
    visual_bundle: dict,
    audio_bundle: dict,
    train_records: list[dict],
    val_records: list[dict],
    test_records: list[dict],
    run_name: str,
    progress_name: str | None,
    seed: int | None = None,
) -> dict:
    """Train one feature-space model and save a complete RUN directory."""
    run_config = copy.deepcopy(config)
    if seed is not None:
        run_config["experiment"]["seed"] = int(seed)
    seed_value = int(run_config["experiment"]["seed"])
    seed_everything(
        seed_value,
        deterministic=bool(run_config["experiment"]["deterministic"]),
        num_threads=int(run_config["experiment"]["num_threads"]),
    )
    visual_dim = int(visual_bundle["meta"]["feature_dim"])
    audio_dim = int(audio_bundle["meta"]["feature_dim"])
    model = build_model_from_config(run_config, visual_dim, audio_dim)
    num_parameters = count_trainable_parameters(model)
    data_info = {
        "dataset": "RAVDESS",
        "subset": "Audio-Video speech; frozen feature bundles",
        "split_fingerprint": split_fingerprint(),
        "visual_features": visual_bundle["meta"],
        "audio_features": audio_bundle["meta"],
        "train_clips": len(train_records),
        "val_clips": len(val_records),
        "test_clips": len(test_records),
        "cal_read": False,
        "data_fingerprint": data_fingerprint(visual_bundle["meta"], audio_bundle["meta"]),
    }
    run_id, run_dir, manifest = create_lab9_run(
        run_config, data_info=data_info, num_parameters=num_parameters
    )
    batch_size = int(run_config["train"]["batch_size"])
    train_loader = make_feature_loader(
        train_records, visual_bundle, audio_bundle, batch_size=batch_size, shuffle=True, seed=seed_value
    )
    val_loader = make_feature_loader(
        val_records, visual_bundle, audio_bundle, batch_size=batch_size, shuffle=False
    )
    test_loader = make_feature_loader(
        test_records, visual_bundle, audio_bundle, batch_size=batch_size, shuffle=False
    )
    progress = tracker(progress_name) if progress_name else None
    training = train_feature_model(
        model,
        train_loader,
        val_loader,
        config=run_config,
        device=torch.device(str(run_config["experiment"]["device"])),
        max_epochs=int(run_config["train"]["epochs"]),
        patience=int(run_config["train"].get("patience", 8)),
        modality_dropout=float(run_config["train"].get("modality_dropout", 0.0)),
        seed=seed_value,
        progress=progress,
        num_classes=int(run_config["model"].get("num_classes", 8)),
    )
    if progress is not None:
        progress.finish()
        complete(progress_name)
    val_result = evaluate_model(model, val_loader, num_classes=int(run_config["model"].get("num_classes", 8)))
    test_result = evaluate_model(model, test_loader, num_classes=int(run_config["model"].get("num_classes", 8)))
    checkpoint_dir = Path(run_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "model_config": run_config["model"],
        "seed": seed_value,
        "run_id": run_id,
        "epoch": training["best_epoch"],
    }
    torch.save(payload, checkpoint_dir / "best.pt")
    torch.save(payload, checkpoint_dir / "last.pt")
    save_metrics_jsonl(Path(run_dir) / "metrics.jsonl", training["history"])
    save_predictions(Path(run_dir), {**val_result, "clip_ids": val_result["clip_ids"]})
    (Path(run_dir) / "predictions_test.npz").unlink(missing_ok=True)
    np.savez(
        Path(run_dir) / "predictions_test.npz",
        probs=test_result["probs"].numpy().astype(np.float32),
        labels=test_result["labels"].numpy().astype(np.int64),
        clip_ids=np.asarray(test_result["clip_ids"], dtype=str),
        gate=np.asarray([] if test_result["gate"] is None else test_result["gate"].numpy(), dtype=np.float32),
    )
    summary = {
        "run_id": run_id,
        "exp_id": manifest["exp_id"],
        "stage": "Lab 9 fusion model",
        "run_name": run_name,
        "model": run_config["model"],
        "profile": run_config["profile"],
        "num_parameters": int(num_parameters),
        "seed": seed_value,
        "best_epoch": int(training["best_epoch"]),
        "history": training["history"],
        "val": metrics_only(val_result),
        "test": metrics_only(test_result),
        "data": data_info,
        "git": manifest["git"],
        "checkpoints": {
            "best": str((checkpoint_dir / "best.pt").relative_to(PROJECT_ROOT)),
            "last": str((checkpoint_dir / "last.pt").relative_to(PROJECT_ROOT)),
        },
        "cal_read": False,
    }
    write_summary(Path(run_dir), summary)
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "summary": summary,
        "model": model,
        "val_result": val_result,
        "test_result": test_result,
    }


def variant_config(config: dict, name: str, **model_updates) -> dict:
    variant = copy.deepcopy(config)
    variant["experiment"]["name"] = name
    variant["model"].update(model_updates)
    return variant


def load_bundles(config: dict) -> tuple[dict, dict]:
    from .lab9_features import FEATURE_ROOT

    encoder_name = str(config["profile"]["lab9_visual_encoder"])
    visual_path = FEATURE_ROOT / f"visual_{encoder_name}.npz"
    audio_path = FEATURE_ROOT / "audio_cnn.npz"
    if not visual_path.is_file() or not audio_path.is_file():
        raise FileNotFoundError(
            f"feature bundles missing: {visual_path} / {audio_path}; run feature extraction first"
        )
    visual = load_feature_bundle(visual_path)
    audio = load_feature_bundle(audio_path)
    if visual["clip_ids"] != audio["clip_ids"]:
        raise ValueError("visual and audio feature bundles have different clip order")
    return visual, audio


def load_experiment_records() -> tuple[list[dict], list[dict], list[dict]]:
    train = load_clips(roles=("train",), require_complete=True)
    val = load_clips(roles=("val",), require_complete=True)
    test = load_clips(roles=("test",), require_complete=True)
    if not train or not val or not test:
        raise RuntimeError("train/val/test records are empty; finish preprocessing and feature extraction")
    return train, val, test


def metrics_from_probs(probs: torch.Tensor, labels: torch.Tensor, num_classes: int = 8) -> dict:
    prediction = probs.argmax(dim=-1).numpy()
    labels_np = labels.numpy()
    return {
        "macro_f1": macro_f1(prediction, labels_np, num_classes=num_classes),
        "accuracy": float((prediction == labels_np).mean()),
        "confusion_matrix": confusion_matrix(prediction, labels_np, num_classes=num_classes).tolist(),
        "per_class_f1": per_class_f1(prediction, labels_np, num_classes=num_classes).tolist(),
        "mean_confidence": float(probs.max(dim=-1).values.mean()),
    }


def load_run_model(run_id: str, base_config: dict, visual_dim: int, audio_dim: int):
    run_dir = OUTPUT_ROOT / run_id
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    config = copy.deepcopy(base_config)
    config["model"] = summary["model"]
    config["profile"] = summary["profile"]
    model = build_model_from_config(config, visual_dim, audio_dim)
    payload = torch.load(run_dir / "checkpoints/best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, summary, run_dir


def collect_probs(
    model,
    records: list[dict],
    visual_bundle: dict,
    audio_bundle: dict,
    *,
    batch_size: int = 64,
    force_mask_v: bool | None = None,
    force_mask_a: bool | None = None,
) -> dict:
    loader = make_feature_loader(records, visual_bundle, audio_bundle, batch_size=batch_size, shuffle=False)
    model.eval()
    probs = []
    labels = []
    gates = []
    clip_ids = []
    with torch.no_grad():
        for batch in loader:
            if force_mask_v is not None:
                batch["visual_mask"][:] = bool(force_mask_v)
            if force_mask_a is not None:
                batch["audio_mask"][:] = bool(force_mask_a)
            output = model_forward(model, batch)
            probs.append(output["probs"])
            labels.append(batch["labels"])
            if output["gate"] is not None:
                gates.append(output["gate"])
            clip_ids.extend(batch["clip_ids"])
    return {
        "probs": torch.cat(probs),
        "labels": torch.cat(labels),
        "gate": torch.cat(gates) if gates else None,
        "clip_ids": clip_ids,
    }


def collect_mixed_probs(
    model,
    visual_records: list[dict],
    audio_records: list[dict],
    visual_bundle: dict,
    audio_bundle: dict,
) -> dict:
    items = []
    for visual_record, audio_record in zip(visual_records, audio_records):
        visual = clip_feature(visual_bundle, visual_record["clip_id"]).astype(np.float32)
        audio = clip_feature(audio_bundle, audio_record["clip_id"]).astype(np.float32)
        if visual.size == 0:
            visual = np.zeros((1, int(visual_bundle["meta"]["feature_dim"])), dtype=np.float32)
        if audio.size == 0:
            audio = np.zeros((1, int(audio_bundle["meta"]["feature_dim"])), dtype=np.float32)
        items.append(
            {
                "visual": torch.from_numpy(visual),
                "audio": torch.from_numpy(audio),
                "visual_mask": torch.ones(visual.shape[0], dtype=torch.bool),
                "audio_mask": torch.ones(audio.shape[0], dtype=torch.bool),
                "label": int(visual_record["label"]),
                "clip_id": f"{visual_record['clip_id']}|{audio_record['clip_id']}",
                "index": len(items),
            }
        )
    batch = collate_feature_batch(items)
    model.eval()
    with torch.no_grad():
        output = model_forward(model, batch)
    return {
        "probs": output["probs"],
        "labels": batch["labels"],
        "gate": output["gate"],
        "clip_ids": batch["clip_ids"],
    }


def late_probs(video_probs: torch.Tensor, audio_probs: torch.Tensor, lam: float) -> torch.Tensor:
    return float(lam) * video_probs + (1.0 - float(lam)) * audio_probs


def metrics_from_collected(collected: dict) -> dict:
    return metrics_from_probs(collected["probs"], collected["labels"])


def find_audio_checkpoint() -> tuple[Path, dict]:
    candidates = []
    for run_dir in OUTPUT_ROOT.glob("*"):
        summary_path = run_dir / "summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("stage") == "Lab 9 audio CNN":
                candidates.append((summary_path.stat().st_mtime, run_dir, summary))
    if not candidates:
        raise FileNotFoundError("no Lab 9 audio CNN run found")
    _, run_dir, summary = max(candidates)
    return run_dir / "checkpoints/best.pt", summary


def load_audio_model():
    from .models.audio_cnn import AudioCNN

    checkpoint_path, summary = find_audio_checkpoint()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = payload["config"]
    model = AudioCNN(
        num_classes=int(config["num_classes"]),
        visual_dim=int(config["visual_dim"]),
        n_mels=int(config["n_mels"]),
        n_fft=int(config["n_fft"]),
        hop_length=int(config["hop_length"]),
        sample_rate=int(config["sample_rate"]),
    )
    model.load_state_dict(payload["model"])
    model.set_mel_stats(payload["mel_mean"], payload["mel_std"])
    model.eval()
    return model, summary


def pack_bundle(features, times, clip_ids, meta) -> dict:
    import hashlib

    offsets = [0]
    for array in features:
        offsets.append(offsets[-1] + int(array.shape[0]))
    packed = np.concatenate(features, axis=0) if features else np.zeros((0, int(meta["feature_dim"])), dtype=np.float32)
    packed_times = np.concatenate(times, axis=0) if times else np.zeros((0,), dtype=np.float32)
    meta = dict(meta)
    meta.update({"clips": len(clip_ids), "frames": int(packed.shape[0])})
    meta["fingerprint"] = sha256_json(
        {
            "meta": meta,
            "features_sha256": hashlib.sha256(packed.tobytes()).hexdigest(),
            "offsets_sha256": hashlib.sha256(np.asarray(offsets, dtype=np.int64).tobytes()).hexdigest(),
        }
    )
    return {
        "features": packed.astype(np.float32),
        "times": packed_times.astype(np.float32),
        "offsets": np.asarray(offsets, dtype=np.int64),
        "clip_ids": list(clip_ids),
        "has_features": np.asarray([array.shape[0] > 0 for array in features], dtype=bool),
        "meta": meta,
    }


def noisy_audio_bundle(records: list[dict], audio_model, snr_db: float, seed: int) -> dict:
    from .data.ravdess import load_waveform_16k
    from .multimodal.corruptions import add_audio_noise

    features = []
    times = []
    measured = []
    for index, record in enumerate(records):
        waveform, rate = load_waveform_16k(resolve_project_path(record["audio_16k"]))
        if rate != 16000:
            raise ValueError(f"unexpected sample rate {rate}")
        noisy = add_audio_noise(torch.from_numpy(waveform), float(snr_db), seed=int(seed) + index)
        with torch.no_grad():
            frame_features, mask = audio_model.forward_features(noisy["waveform"].unsqueeze(0))
        frame_features = frame_features[0][mask[0]].numpy().astype(np.float32)
        frame_times = np.arange(frame_features.shape[0], dtype=np.float64) * audio_model.feature_step_samples / audio_model.sample_rate
        features.append(frame_features)
        times.append(frame_times.astype(np.float32))
        measured.append(float(noisy["measured_snr_db"]))
    meta = {
        "name": "audio_cnn_noisy",
        "feature_dim": int(audio_model.out_dim),
        "snr_db": float(snr_db),
        "measured_snr_db_mean": float(np.mean(measured)),
        "seed": int(seed),
    }
    bundle = pack_bundle(features, times, [record["clip_id"] for record in records], meta)
    bundle["measured_snr_db_mean"] = float(np.mean(measured))
    return bundle


def blurred_visual_bundle(records: list[dict], config: dict, severity: int, seed: int = 0) -> dict:
    import torchvision.transforms.functional as TF

    from .data.ravdess import load_frames_npz
    from .lab9_features import load_visual_encoder, select_5fps_indices
    from .multimodal.corruptions import blur_video_frames

    encoder_name = str(config["profile"]["lab9_visual_encoder"])
    encoder, encoder_meta = load_visual_encoder(encoder_name)
    input_size = int(encoder_meta["input_size"])
    features = []
    times = []
    for record in records:
        payload = load_frames_npz(resolve_project_path(record["frame_npz"]))
        indices, selected_times = select_5fps_indices(payload["times"])
        frames = torch.from_numpy(payload["frames"][indices]).permute(0, 3, 1, 2).float() / 255.0
        frames = blur_video_frames(frames, severity=int(severity), seed=int(seed))
        frames = TF.resize(frames, [input_size, input_size], antialias=True)
        with torch.no_grad():
            array = encoder.forward_features(frames).numpy().astype(np.float32)
        features.append(array)
        times.append(selected_times.astype(np.float32))
    meta = {
        "name": f"visual_{encoder_name}_blur{severity}",
        "feature_dim": int(encoder_meta["feature_dim"]),
        "encoder": encoder_meta,
        "severity": int(severity),
        "seed": int(seed),
    }
    return pack_bundle(features, times, [record["clip_id"] for record in records], meta)
