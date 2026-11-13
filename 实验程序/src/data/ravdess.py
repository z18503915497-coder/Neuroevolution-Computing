# -*- coding: utf-8 -*-
"""RAVDESS filename parsing, project actor split and clip index helpers."""
from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path

import numpy as np

from ..utils import save_json, sha256_json

EMOTIONS = {
    1: "neutral",
    2: "calm",
    3: "happy",
    4: "sad",
    5: "angry",
    6: "fearful",
    7: "disgust",
    8: "surprised",
}
EMOTION_NAMES = [EMOTIONS[index] for index in range(1, 9)]
ROLES = ("train", "val", "cal", "test")
CLIPS_PER_ACTOR = 60
EXPECTED_ROLE_CLIPS = {"train": 840, "val": 180, "cal": 120, "test": 300}


def parse_clip_id(filename: str | Path) -> dict:
    stem = Path(filename).stem
    parts = stem.split("-")
    if len(parts) != 7 or not all(part.isdigit() for part in parts):
        raise ValueError(f"not a RAVDESS filename: {filename}")
    modality, vocal, emotion, intensity, statement, repetition, actor = [int(part) for part in parts]
    if emotion not in EMOTIONS:
        raise ValueError(f"unknown emotion code in {filename}: {emotion}")
    return {
        "clip_id": stem,
        "modality": modality,
        "vocal_channel": vocal,
        "emotion_code": emotion,
        "label": emotion - 1,
        "emotion": EMOTIONS[emotion],
        "intensity": intensity,
        "statement": statement,
        "repetition": repetition,
        "actor": actor,
    }


def _key_without_modality(record: dict) -> tuple:
    return (
        record["vocal_channel"],
        record["emotion_code"],
        record["intensity"],
        record["statement"],
        record["repetition"],
        record["actor"],
    )


def scan_ravdess(raw_root: str | Path) -> dict:
    """Scan the extracted official archives and enforce the Lab 9 subset."""
    raw_root = Path(raw_root)
    video_paths = sorted(raw_root.glob("Video_Speech_Actor_*/Actor_*/*.mp4"))
    audio_paths = sorted(raw_root.glob("Audio_Speech_Actors_01-24/Actor_*/*.wav"))
    audio_lookup = {}
    for path in audio_paths:
        record = parse_clip_id(path.name)
        if record["modality"] != 3 or record["vocal_channel"] != 1:
            continue
        audio_lookup[_key_without_modality(record)] = path

    clips = []
    seen = set()
    for path in video_paths:
        record = parse_clip_id(path.name)
        if record["modality"] != 1 or record["vocal_channel"] != 1:
            # 02-01-... is video-only and must never become a Lab 9 sample.
            continue
        if record["clip_id"] in seen:
            raise ValueError(f"duplicate clip_id: {record['clip_id']}")
        seen.add(record["clip_id"])
        record["video_path"] = str(path)
        audio_path = audio_lookup.get(_key_without_modality(record))
        record["audio_wav_path"] = None if audio_path is None else str(audio_path)
        clips.append(record)

    if len(clips) != 1440:
        raise ValueError(f"expected 1440 Audio-Video speech clips, found {len(clips)}")
    actors = sorted({clip["actor"] for clip in clips})
    if actors != list(range(1, 25)):
        raise ValueError(f"expected actors 1..24, found {actors}")
    counts_by_actor = {}
    for actor in actors:
        actor_clips = [clip for clip in clips if clip["actor"] == actor]
        if len(actor_clips) != CLIPS_PER_ACTOR:
            raise ValueError(f"actor {actor}: expected 60 clips, found {len(actor_clips)}")
        emotion_counts = {}
        for clip in actor_clips:
            emotion_counts[clip["emotion_code"]] = emotion_counts.get(clip["emotion_code"], 0) + 1
        expected = {1: 4, 2: 8, 3: 8, 4: 8, 5: 8, 6: 8, 7: 8, 8: 8}
        if emotion_counts != expected:
            raise ValueError(f"actor {actor}: unexpected emotion counts {emotion_counts}")
        counts_by_actor[actor] = {
            "clips": len(actor_clips),
            "emotions": {str(key): value for key, value in sorted(emotion_counts.items())},
        }
    return {
        "clips": sorted(clips, key=lambda item: item["clip_id"]),
        "actors": actors,
        "counts_by_actor": counts_by_actor,
        "audio_wav_matches": sum(1 for clip in clips if clip["audio_wav_path"]),
        "video_only_ignored": sum(
            1 for path in video_paths if parse_clip_id(path.name)["modality"] == 2
        ),
        "source": "official RAVDESS Zenodo record 1188976, Audio-Video speech subset (01-01-*.mp4)",
    }


def _sha_order(actors: list[int]) -> list[int]:
    return sorted(
        actors,
        key=lambda actor: hashlib.sha256(f"lab9_actor_split:{int(actor)}".encode("utf-8")).hexdigest(),
    )


def build_actor_split() -> dict:
    """Fixed project split; the exact SHA256 ordering is saved for recomputation."""
    male_order = _sha_order(list(range(1, 24, 2)))
    female_order = _sha_order(list(range(2, 25, 2)))
    assignment = {
        "test": sorted(female_order[:3] + male_order[:2]),
        "cal": sorted([female_order[3], male_order[2]]),
        "val": sorted([female_order[4], *male_order[3:5]]),
        "train": sorted(female_order[5:] + male_order[5:]),
    }
    verify_actor_split(assignment)
    payload = {
        "name": "lab9_project_actor_split_v1",
        "status": "project_defined_not_official_course_protocol",
        "reason": "the course data protocol and its actor list are not available",
        "algorithm": (
            "odd actors are male, even actors are female; sort each gender by "
            "SHA256('lab9_actor_split:'+actor) ascending; female: first 3 test, "
            "next 1 cal, next 1 val, remaining 7 train; male: first 2 test, "
            "next 1 cal, next 2 val, remaining 7 train"
        ),
        "sha256_male_order": male_order,
        "sha256_female_order": female_order,
        "assignment": assignment,
        "clips_per_actor": CLIPS_PER_ACTOR,
        "expected_clip_counts": EXPECTED_ROLE_CLIPS,
        "cal_policy": "cal is never read in Lab 9",
    }
    payload["fingerprint"] = sha256_json(payload)
    return payload


def verify_actor_split(assignment: dict) -> dict:
    all_actors = [int(actor) for role in ROLES for actor in assignment[role]]
    if sorted(all_actors) != list(range(1, 25)):
        raise ValueError("actor split must cover actors 1..24 exactly once")
    for role in ROLES:
        if len(assignment[role]) != len(set(assignment[role])):
            raise ValueError(f"duplicate actor in role {role}")
    role_sets = {role: set(assignment[role]) for role in ROLES}
    for left in ROLES:
        for right in ROLES:
            if left < right and role_sets[left] & role_sets[right]:
                raise ValueError(f"actor overlap between {left} and {right}")
    gender = {}
    for role in ROLES:
        male = sum(1 for actor in assignment[role] if actor % 2 == 1)
        female = len(assignment[role]) - male
        gender[role] = {"male": male, "female": female}
    expected_actors = {"train": 14, "val": 3, "cal": 2, "test": 5}
    for role in ROLES:
        if len(assignment[role]) != expected_actors[role]:
            raise ValueError(f"role {role}: expected {expected_actors[role]} actors")
    return {
        "actors_total": 24,
        "actors_disjoint": True,
        "actor_counts": {role: len(assignment[role]) for role in ROLES},
        "gender": gender,
        "expected_clip_counts": EXPECTED_ROLE_CLIPS,
    }


def assign_roles(clips: list[dict], split: dict) -> list[dict]:
    actor_role = {
        int(actor): role for role in ROLES for actor in split["assignment"][role]
    }
    output = []
    for clip in clips:
        record = dict(clip)
        record["role"] = actor_role[int(record["actor"])]
        output.append(record)
    counts = {role: sum(1 for clip in output if clip["role"] == role) for role in ROLES}
    if counts != EXPECTED_ROLE_CLIPS:
        raise ValueError(f"role clip counts mismatch: {counts}")
    return output


def validate_clip_roles(clips: list[dict], split: dict, roles: tuple[str, ...] = ROLES) -> dict:
    info = verify_actor_split(split["assignment"])
    role_by_actor = {}
    for clip in clips:
        actor = int(clip["actor"])
        role = str(clip["role"])
        previous = role_by_actor.setdefault(actor, role)
        if previous != role:
            raise ValueError(f"actor {actor} appears in two roles")
    for role in roles:
        expected_actors = set(int(actor) for actor in split["assignment"][role])
        actual_actors = {int(clip["actor"]) for clip in clips if clip["role"] == role}
        if actual_actors != expected_actors:
            raise ValueError(f"role {role}: actor set mismatch")
    info["clip_counts"] = {role: sum(1 for clip in clips if clip["role"] == role) for role in roles}
    info["same_actor_same_role"] = True
    info["cal_read"] = "cal" in roles
    return info


def save_split_manifest(path: str | Path, split: dict) -> None:
    save_json(Path(path), split)


def load_split_manifest(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_clip_index(path: str | Path) -> list[dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload["clips"] if isinstance(payload, dict) else payload


def load_frames_npz(path: str | Path) -> dict:
    with np.load(Path(path), allow_pickle=False) as payload:
        return {
            "frames": payload["frames"],
            "times": payload["times"],
            "source_indices": payload["source_indices"],
            "face_found": payload["face_found"],
            "bboxes": payload["bboxes"],
        }


def load_waveform_16k(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise ValueError(f"expected mono 16-bit WAV: {path}")
        sample_rate = handle.getframerate()
        samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
    return samples.astype(np.float32) / 32768.0, int(sample_rate)
