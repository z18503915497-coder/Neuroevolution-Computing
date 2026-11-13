# -*- coding: utf-8 -*-
"""Decode RAVDESS Audio-Video MP4s into 224x224 face frames and 16 kHz audio.

Run with the system Python that has OpenCV installed.  The training
environment (.venv) never needs cv2: it reads the cached NPZ/WAV files.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .data.ravdess import (
    EMOTIONS,
    build_actor_split,
    parse_clip_id,
    save_split_manifest,
)
from .lab9_progress import complete, tracker
from .utils import save_json

PROGRAM_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PROGRAM_ROOT.parent
RAW_ROOT = PROJECT_ROOT / "实验数据/数据集/RAVDESS/raw"
CACHE_ROOT = PROJECT_ROOT / "实验数据/缓存/lab9"
FRAME_ROOT = CACHE_ROOT / "frames"
AUDIO_ROOT = CACHE_ROOT / "audio16k"
INDEX_PATH = PROJECT_ROOT / "实验数据/数据划分/ravdess_index.json"
SPLIT_PATH = PROJECT_ROOT / "实验数据/数据划分/ravdess_actor_split.json"
QUALITY_PATH = PROJECT_ROOT / "实验数据/数据划分/ravdess_quality_report.json"
LOG_PATH = PROJECT_ROOT / "实验结果/实验9/预处理日志.txt"
FACE_SIZE = 224
PREPROCESS_FPS = 10.0
FACE_MARGIN = 0.20


def _log(message: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _ffmpeg_version() -> str:
    result = subprocess.run(
        ["ffmpeg", "-version"], capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    return result.stdout.splitlines()[0] if result.stdout else "unknown"


def _ffmpeg_audio(video_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".wav.tmp")
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", "-f", "wav", str(temporary),
    ]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {video_path.name}: {result.stderr.strip()}")
    if not temporary.is_file() or temporary.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg produced no audio for {video_path.name}")
    temporary.replace(output_path)


def _read_wav_info(path: Path) -> dict:
    import wave

    with wave.open(str(path), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate()
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        raw = handle.readframes(frames)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return {
        "frames": int(frames),
        "sample_rate": int(rate),
        "channels": int(channels),
        "sample_width": int(width),
        "duration_sec": float(frames / rate) if rate else 0.0,
        "rms": float(np.sqrt(np.mean(samples ** 2))) if samples.size else 0.0,
        "peak": float(np.max(np.abs(samples))) if samples.size else 0.0,
    }


def _square_face_crop(frame: np.ndarray, face: tuple[int, int, int, int]) -> tuple[np.ndarray, list[int]]:
    height, width = frame.shape[:2]
    x, y, w, h = [int(value) for value in face]
    side = int(round(max(w, h) * (1.0 + 2.0 * FACE_MARGIN)))
    side = max(side, 16)
    centre_x = x + w / 2.0
    centre_y = y + h / 2.0
    left = int(round(centre_x - side / 2.0))
    top = int(round(centre_y - side / 2.0))
    right = left + side
    bottom = top + side
    pad_left = max(0, -left)
    pad_top = max(0, -top)
    pad_right = max(0, right - width)
    pad_bottom = max(0, bottom - height)
    if any((pad_left, pad_top, pad_right, pad_bottom)):
        frame = cv2.copyMakeBorder(frame, pad_top, pad_bottom, pad_left, pad_right,
                                   cv2.BORDER_CONSTANT, value=(0, 0, 0))
        left += pad_left
        right += pad_left
        top += pad_top
        bottom += pad_top
    crop = frame[top:bottom, left:right]
    crop = cv2.resize(crop, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), [x, y, w, h]


def preprocess_clip(
    video_path: Path,
    *,
    split: dict,
    cascade: cv2.CascadeClassifier,
    overwrite: bool,
) -> dict:
    record = parse_clip_id(video_path.name)
    if record["modality"] != 1 or record["vocal_channel"] != 1:
        raise ValueError(f"not an Audio-Video speech clip: {video_path.name}")
    clip_id = record["clip_id"]
    frame_path = FRAME_ROOT / f"{clip_id}.npz"
    audio_path = AUDIO_ROOT / f"{clip_id}.wav"
    actor_role = {int(a): r for r in ("train", "val", "cal", "test") for a in split["assignment"][r]}
    role = actor_role[record["actor"]]
    record["role"] = role

    audio_info = _read_wav_info(audio_path) if audio_path.is_file() and not overwrite else None
    if audio_info is None or overwrite:
        _ffmpeg_audio(video_path, audio_path)
        audio_info = _read_wav_info(audio_path)

    if frame_path.is_file() and not overwrite:
        with np.load(frame_path, allow_pickle=False) as payload:
            frames = int(payload["frames"].shape[0])
            face_found = payload["face_found"].astype(bool)
            kept_frames = int(payload["kept_times"].shape[0])
        video_info = _probe_video(video_path)
        video_info["kept_frames"] = kept_frames
    else:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV cannot open {video_path.name}")
        source_fps = float(capture.get(cv2.CAP_PROP_FPS)) or 29.97
        source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        video_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        step = max(1, int(round(source_fps / PREPROCESS_FPS)))
        kept_times = []
        kept_indices = []
        bboxes = []
        valid_frames = []
        source_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if source_index % step == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
                )
                kept_times.append(source_index / source_fps)
                kept_indices.append(source_index)
                if len(faces):
                    largest = max(faces, key=lambda box: int(box[2]) * int(box[3]))
                    crop, bbox = _square_face_crop(frame, tuple(int(v) for v in largest))
                    valid_frames.append(crop)
                    bboxes.append(bbox)
                else:
                    bboxes.append([-1, -1, -1, -1])
            source_index += 1
        capture.release()
        if not kept_times:
            raise RuntimeError(f"no frames decoded from {video_path.name}")
        frames_array = np.stack(valid_frames, axis=0) if valid_frames else np.zeros((0, FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
        face_found = np.asarray([bbox[0] >= 0 for bbox in bboxes], dtype=bool)
        np.savez(
            frame_path,
            frames=frames_array.astype(np.uint8),
            times=np.asarray([kept_times[i] for i, found in enumerate(face_found) if found], dtype=np.float32),
            source_indices=np.asarray([kept_indices[i] for i, found in enumerate(face_found) if found], dtype=np.int32),
            face_found=face_found,
            kept_times=np.asarray(kept_times, dtype=np.float32),
            kept_source_indices=np.asarray(kept_indices, dtype=np.int32),
            bboxes=np.asarray(bboxes, dtype=np.int32),
        )
        frames = int(frames_array.shape[0])
        video_info = {
            "source_fps": source_fps,
            "source_frames": source_frames,
            "width": video_width,
            "height": video_height,
            "duration_sec": source_frames / source_fps if source_fps else 0.0,
            "kept_frames": len(kept_times),
        }

    independent_wav = (
        RAW_ROOT / "Audio_Speech_Actors_01-24" / f"Actor_{record['actor']:02d}"
        / f"03-01-{record['emotion_code']:02d}-{record['intensity']:02d}-"
          f"{record['statement']:02d}-{record['repetition']:02d}-{record['actor']:02d}.wav"
    )
    record.update(
        {
            "frame_npz": _relative(frame_path),
            "audio_16k": _relative(audio_path),
            "audio_wav_independent": _relative(independent_wav) if independent_wav.is_file() else None,
            "audio_source": "same_AV_MP4",
            "av_offset_ms": 0.0,
            "preprocess_fps": PREPROCESS_FPS,
            "face_size": FACE_SIZE,
            "face_detector": "haarcascade_frontalface_default.xml",
            "face_detector_params": {"scaleFactor": 1.1, "minNeighbors": 5, "minSize": [60, 60]},
            "valid_frames": int(frames),
            "kept_frames": int(video_info.get("kept_frames", frames)),
            "source_fps": float(video_info.get("source_fps", 0.0)),
            "source_frames": int(video_info.get("source_frames", 0)),
            "video_width": int(video_info.get("width", 0)),
            "video_height": int(video_info.get("height", 0)),
            "video_duration_sec": float(video_info.get("duration_sec", 0.0)),
            "audio_duration_sec": float(audio_info["duration_sec"]),
            "audio_rms": float(audio_info["rms"]),
            "audio_peak": float(audio_info["peak"]),
            "audio_sample_rate": int(audio_info["sample_rate"]),
            "audio_channels": int(audio_info["channels"]),
            "face_detection_rate": float(frames / max(1, int(video_info.get("kept_frames", frames)))),
            "duration_mismatch_sec": abs(float(video_info.get("duration_sec", 0.0)) - float(audio_info["duration_sec"])),
        }
    )
    return record


def _probe_video(video_path: Path) -> dict:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV cannot open {video_path.name}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS)) or 29.97
    source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    return {
        "source_fps": source_fps,
        "source_frames": source_frames,
        "width": width,
        "height": height,
        "duration_sec": source_frames / source_fps if source_fps else 0.0,
    }


def _quality(records: list[dict]) -> dict:
    if not records:
        return {"available": False}
    kept = sum(int(record["kept_frames"]) for record in records)
    valid = sum(int(record["valid_frames"]) for record in records)
    by_actor = defaultdict(lambda: {"clips": 0, "kept": 0, "valid": 0, "zero": 0})
    by_emotion = defaultdict(lambda: {"clips": 0, "kept": 0, "valid": 0, "zero": 0})
    for record in records:
        for bucket in (by_actor[int(record["actor"])], by_emotion[int(record["emotion_code"])]):
            bucket["clips"] += 1
            bucket["kept"] += int(record["kept_frames"])
            bucket["valid"] += int(record["valid_frames"])
            bucket["zero"] += int(record["valid_frames"] == 0)
    def pack(bucket):
        return {
            "clips": bucket["clips"],
            "kept_frames": bucket["kept"],
            "valid_frames": bucket["valid"],
            "face_detection_rate": bucket["valid"] / max(1, bucket["kept"]),
            "zero_detection_clips": bucket["zero"],
        }
    mismatch = [record for record in records if float(record["duration_mismatch_sec"]) > 0.1]
    return {
        "available": True,
        "clips": len(records),
        "kept_frames": kept,
        "valid_frames": valid,
        "face_detection_rate": valid / max(1, kept),
        "zero_detection_clips": sum(1 for record in records if int(record["valid_frames"]) == 0),
        "duration_mismatch_clips": len(mismatch),
        "max_duration_mismatch_sec": max((float(r["duration_mismatch_sec"]) for r in records), default=0.0),
        "by_actor": {str(key): pack(value) for key, value in sorted(by_actor.items())},
        "by_emotion": {EMOTIONS[key]: pack(value) for key, value in sorted(by_emotion.items())},
        "quality_gate_passed": (
            valid / max(1, kept) >= 0.95
            and all(int(record["valid_frames"]) > 0 for record in records)
        ),
    }


def _load_index() -> dict:
    if INDEX_PATH.is_file():
        return json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    return {"clips": []}


def _save_index(payload: dict) -> None:
    payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(INDEX_PATH, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess RAVDESS Audio-Video speech clips")
    parser.add_argument("--actors", default="1", help="comma-separated actor ids or 'all'")
    parser.add_argument("--limit-clips", type=int, default=0, help="limit clips per actor for smoke tests")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-quality-gate", action="store_true")
    args = parser.parse_args()
    FRAME_ROOT.mkdir(parents=True, exist_ok=True)
    AUDIO_ROOT.mkdir(parents=True, exist_ok=True)

    if not SPLIT_PATH.is_file():
        split = build_actor_split()
        save_split_manifest(SPLIT_PATH, split)
    else:
        split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))

    actors = None if args.actors.strip().lower() == "all" else [
        int(item) for item in args.actors.split(",") if item.strip()
    ]
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if cascade.empty():
        raise SystemExit("OpenCV Haar cascade could not be loaded")

    index = _load_index()
    records = {record["clip_id"]: record for record in index.get("clips", [])}
    ffmpeg_version = _ffmpeg_version()
    selected_actors = actors if actors is not None else list(range(1, 25))
    cal_actors = {int(a) for a in split["assignment"]["cal"]}
    for actor in selected_actors:
        if actor in cal_actors:
            _log(f"actor {actor:02d}: cal role, not read (Lab 9 policy)")
            continue
        video_paths = sorted(
            (RAW_ROOT / f"Video_Speech_Actor_{actor:02d}" / f"Actor_{actor:02d}").glob("01-01-*.mp4")
        )
        if not video_paths:
            raise SystemExit(f"no Audio-Video clips found for actor {actor}")
        if args.limit_clips:
            video_paths = video_paths[: int(args.limit_clips)]
        run_name = f"preprocess_actor_{actor:02d}"
        done_before = sum(
            1 for path in video_paths
            if parse_clip_id(path.name)["clip_id"] in records
            and (FRAME_ROOT / f"{parse_clip_id(path.name)['clip_id']}.npz").is_file()
            and (AUDIO_ROOT / f"{parse_clip_id(path.name)['clip_id']}.wav").is_file()
        )
        progress = tracker(run_name, start_step=done_before)
        done_count = int(done_before)
        _log(f"actor {actor:02d}: {len(video_paths)} clips, already done {done_before}")
        for position, video_path in enumerate(video_paths, start=1):
            clip = parse_clip_id(video_path.name)
            already = (
                clip["clip_id"] in records
                and (FRAME_ROOT / f"{clip['clip_id']}.npz").is_file()
                and (AUDIO_ROOT / f"{clip['clip_id']}.wav").is_file()
                and not args.overwrite
            )
            if not already:
                record = preprocess_clip(
                    video_path, split=split, cascade=cascade, overwrite=args.overwrite
                )
                records[record["clip_id"]] = record
                done_count += 1
                if position % 10 == 0 or position == len(video_paths):
                    quality = _quality(list(records.values()))
                    _save_index(
                        {
                            "stage": "Lab 9 preprocess",
                            "version": "lab9_preprocess_v1",
                            "ffmpeg_version": ffmpeg_version,
                            "face_detector": "haarcascade_frontalface_default.xml",
                            "face_detector_params": {
                                "scaleFactor": 1.1, "minNeighbors": 5,
                                "minSize": [60, 60], "margin": FACE_MARGIN,
                            },
                            "preprocess_fps": PREPROCESS_FPS,
                            "face_size": FACE_SIZE,
                            "audio_sample_rate": 16000,
                            "clips": sorted(records.values(), key=lambda item: item["clip_id"]),
                            "quality": quality,
                        }
                    )
            progress.update(done_count)
        progress.finish()
        complete(run_name)
        actor_records = [record for record in records.values() if int(record["actor"]) == actor]
        quality = _quality(actor_records)
        _log(
            f"actor {actor:02d}: clips={quality['clips']} valid={quality['valid_frames']} "
            f"kept={quality['kept_frames']} rate={quality['face_detection_rate']:.4f} "
            f"zero={quality['zero_detection_clips']}"
        )
        if not args.no_quality_gate and not quality["quality_gate_passed"]:
            _save_index(
                {
                    "stage": "Lab 9 preprocess",
                    "version": "lab9_preprocess_v1",
                    "ffmpeg_version": ffmpeg_version,
                    "face_detector": "haarcascade_frontalface_default.xml",
                    "face_detector_params": {
                        "scaleFactor": 1.1, "minNeighbors": 5,
                        "minSize": [60, 60], "margin": FACE_MARGIN,
                    },
                    "preprocess_fps": PREPROCESS_FPS,
                    "face_size": FACE_SIZE,
                    "audio_sample_rate": 16000,
                    "clips": sorted(records.values(), key=lambda item: item["clip_id"]),
                    "quality": _quality(list(records.values())),
                }
            )
            raise SystemExit(
                f"quality gate failed for actor {actor}: rate={quality['face_detection_rate']:.4f}, "
                f"zero={quality['zero_detection_clips']}"
            )

    all_records = sorted(records.values(), key=lambda item: item["clip_id"])
    quality = _quality(all_records)
    payload = {
        "stage": "Lab 9 preprocess",
        "version": "lab9_preprocess_v1",
        "ffmpeg_version": ffmpeg_version,
        "face_detector": "haarcascade_frontalface_default.xml",
        "face_detector_params": {
            "scaleFactor": 1.1, "minNeighbors": 5, "minSize": [60, 60], "margin": FACE_MARGIN,
        },
        "preprocess_fps": PREPROCESS_FPS,
        "face_size": FACE_SIZE,
        "audio_sample_rate": 16000,
        "clips": all_records,
        "quality": quality,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    _save_index(payload)
    save_json(QUALITY_PATH, quality)
    _log(
        f"all processed: clips={quality['clips']} rate={quality['face_detection_rate']:.4f} "
        f"zero={quality['zero_detection_clips']} gate={quality['quality_gate_passed']}"
    )


if __name__ == "__main__":
    main()
