# -*- coding: utf-8 -*-
"""Synthetic sequence tasks from Lab 3: copy, retrieval, needle."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch

CONTENT_SIZE = 64
EMPTY = 64
KEY = 65
VALUE = 66
QUERY = 67
NEEDLE = 68
INPUT_VOCAB_SIZE = 69
OUTPUT_SIZE = 64
IGNORE_INDEX = -100
TASKS = ("copy", "retrieval", "needle")
ROLE_OFFSETS = {"train": 0, "val": 100_000, "cal": 200_000, "test": 300_000}


@dataclass
class SequenceBatch:
    tokens: torch.LongTensor
    targets: torch.LongTensor
    answer_positions: torch.LongTensor
    source_positions: torch.LongTensor
    task: str
    length: int


def role_seed(base_seed: int, role: str, length: int) -> int:
    if role not in ROLE_OFFSETS:
        raise ValueError(f"unknown role: {role}")
    return int(base_seed) + ROLE_OFFSETS[role] + int(length) * 17


def _content(generator: torch.Generator, count: int) -> torch.LongTensor:
    return torch.randint(0, CONTENT_SIZE, (count,), generator=generator, dtype=torch.long)


def _content_excluding(generator: torch.Generator, count: int, excluded: int) -> torch.LongTensor:
    values = torch.randint(0, CONTENT_SIZE - 1, (count,), generator=generator, dtype=torch.long)
    return values + (values >= excluded).long()


def _copy_batch(batch_size: int, length: int, generator: torch.Generator) -> SequenceBatch:
    effective = length - (length % 2)
    if effective < 4:
        raise ValueError("copy requires an even length of at least 4")
    half = effective // 2
    content = torch.randint(0, CONTENT_SIZE, (batch_size, half), generator=generator, dtype=torch.long)
    tokens = torch.full((batch_size, effective), EMPTY, dtype=torch.long)
    tokens[:, :half] = content
    targets = torch.full((batch_size, effective), IGNORE_INDEX, dtype=torch.long)
    targets[:, half:] = content
    answer_positions = torch.full((batch_size,), half, dtype=torch.long)
    source_positions = torch.full((batch_size,), -1, dtype=torch.long)
    return SequenceBatch(tokens, targets, answer_positions, source_positions, "copy", effective)


def _retrieval_batch(batch_size: int, length: int, generator: torch.Generator) -> SequenceBatch:
    pairs = min(32, max(2, length // 8))
    if 4 * pairs + 2 > length:
        raise ValueError(f"retrieval length {length} is too small for {pairs} pairs")
    tokens = torch.empty((batch_size, length), dtype=torch.long)
    targets = torch.full((batch_size, length), IGNORE_INDEX, dtype=torch.long)
    answer_positions = torch.full((batch_size,), length - 1, dtype=torch.long)
    source_positions = torch.full((batch_size,), -1, dtype=torch.long)
    starts = torch.arange(0, length - 2 - 3, dtype=torch.long)
    for row in range(batch_size):
        keys = torch.randperm(CONTENT_SIZE, generator=generator)[:pairs]
        query_index = int(torch.randint(0, pairs, (1,), generator=generator).item())
        query_key = int(keys[query_index].item())
        values = _content_excluding(generator, pairs, query_key)
        background = _content_excluding(generator, length - 2, query_key)
        tokens[row, : length - 2] = background
        tokens[row, length - 2] = QUERY
        tokens[row, length - 1] = query_key
        selected: list[int] = []
        order = torch.randperm(len(starts), generator=generator).tolist()
        for position in order:
            start = int(starts[position].item())
            if any(not (start + 4 <= other or other + 4 <= start) for other in selected):
                continue
            selected.append(start)
            pair_index = len(selected) - 1
            tokens[row, start] = KEY
            tokens[row, start + 1] = keys[pair_index]
            tokens[row, start + 2] = VALUE
            tokens[row, start + 3] = values[pair_index]
            if pair_index == query_index:
                source_positions[row] = start + 3
            if len(selected) == pairs:
                break
        if len(selected) != pairs:
            raise RuntimeError(f"could not place {pairs} retrieval pairs in length {length}")
        targets[row, length - 1] = values[query_index]
    return SequenceBatch(tokens, targets, answer_positions, source_positions, "retrieval", length)


def _needle_batch(batch_size: int, length: int, generator: torch.Generator) -> SequenceBatch:
    if length < 4:
        raise ValueError("needle requires length at least 4")
    tokens = torch.randint(0, CONTENT_SIZE, (batch_size, length), generator=generator, dtype=torch.long)
    targets = torch.full((batch_size, length), IGNORE_INDEX, dtype=torch.long)
    answer_positions = torch.full((batch_size,), length - 1, dtype=torch.long)
    source_positions = torch.full((batch_size,), -1, dtype=torch.long)
    for row in range(batch_size):
        marker = int(torch.randint(0, length - 2, (1,), generator=generator).item())
        answer = int(torch.randint(0, CONTENT_SIZE, (1,), generator=generator).item())
        tokens[row, marker] = NEEDLE
        tokens[row, marker + 1] = answer
        tokens[row, length - 1] = QUERY
        targets[row, length - 1] = answer
        source_positions[row] = marker + 1
    return SequenceBatch(tokens, targets, answer_positions, source_positions, "needle", length)


def generate_batch(task: str, batch_size: int, length: int, generator: torch.Generator) -> SequenceBatch:
    task = str(task)
    if task == "copy":
        return _copy_batch(batch_size, length, generator)
    if task == "retrieval":
        return _retrieval_batch(batch_size, length, generator)
    if task == "needle":
        return _needle_batch(batch_size, length, generator)
    raise ValueError(f"unknown task: {task}")


def generate_sequences(
    task: str,
    length: int,
    count: int,
    seed: int,
    *,
    batch_size: int = 256,
) -> dict:
    generator = torch.Generator().manual_seed(int(seed))
    token_parts = []
    target_parts = []
    answer_parts = []
    source_parts = []
    actual_length = None
    for start in range(0, int(count), int(batch_size)):
        size = min(int(batch_size), int(count) - start)
        batch = generate_batch(task, size, int(length), generator)
        actual_length = batch.length
        token_parts.append(batch.tokens)
        target_parts.append(batch.targets)
        answer_parts.append(batch.answer_positions)
        source_parts.append(batch.source_positions)
    return {
        "tokens": torch.cat(token_parts, dim=0),
        "targets": torch.cat(target_parts, dim=0),
        "answer_positions": torch.cat(answer_parts, dim=0),
        "source_positions": torch.cat(source_parts, dim=0),
        "task": str(task),
        "length": int(actual_length),
        "count": int(count),
        "seed": int(seed),
    }


def dataset_fingerprint(record: dict) -> str:
    digest = hashlib.sha256()
    for key in ("tokens", "targets", "answer_positions", "source_positions"):
        tensor = record[key].contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def save_sequence_dataset(path: str | Path, record: dict) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(record, path)
    meta = {
        "path": str(path),
        "task": record["task"],
        "length": int(record["length"]),
        "count": int(record["count"]),
        "seed": int(record["seed"]),
        "tokens_shape": list(record["tokens"].shape),
        "targets_shape": list(record["targets"].shape),
        "source_shape": list(record["source_positions"].shape),
        "fingerprint": dataset_fingerprint(record),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return meta


def load_sequence_dataset(path: str | Path) -> dict:
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def dataset_manifest(
    *,
    task: str,
    train_max: int,
    base_seed: int,
    train_seeds: list[int],
    train_generation: str,
    train_per_length: int,
    val_count: int,
    cal_count: int,
    test_count: int,
    test_lengths: list[int],
    files: dict[str, dict],
) -> dict:
    return {
        "task": str(task),
        "train_max": int(train_max),
        "base_seed": int(base_seed),
        "train_seeds": [int(x) for x in train_seeds],
        "train_generation": str(train_generation),
        "content_size": CONTENT_SIZE,
        "special_tokens": {
            "empty": EMPTY,
            "key": KEY,
            "value": VALUE,
            "query": QUERY,
            "needle": NEEDLE,
        },
        "input_vocab_size": INPUT_VOCAB_SIZE,
        "output_size": OUTPUT_SIZE,
        "train_lengths": [int(train_max // 2), int(train_max)],
        "train_per_length": int(train_per_length),
        "val_count": int(val_count),
        "cal_count": int(cal_count),
        "test_count": int(test_count),
        "test_lengths": [int(x) for x in test_lengths],
        "role_seeds": {
            "train": "base_seed + 0 + 17*L",
            "val": "base_seed + 100000 + 17*L",
            "cal": "base_seed + 200000 + 17*L",
            "test": "base_seed + 300000 + 17*L",
        },
        "files": files,
        "note": "generator parameters are the dataset manifest; cal is not read until Lab 8",
    }


def prepare_dataset(
    data_root: str | Path,
    *,
    task: str,
    train_max: int,
    base_seed: int,
    train_seeds: list[int] | None = None,
    save_train: bool = True,
    train_per_length: int = 64,
    val_count: int = 512,
    cal_count: int = 256,
    test_count: int = 512,
    test_lengths: list[int] | None = None,
) -> dict:
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    if test_lengths is None:
        test_lengths = [train_max, 2 * train_max, 4 * train_max, 8 * train_max]
    if train_seeds is None:
        train_seeds = [1, 2, 3]
    train_seeds = [int(seed) for seed in train_seeds]
    files: dict[str, dict] = {}

    max_len = int(train_max)
    for seed in train_seeds:
        token_parts = []
        target_parts = []
        answer_parts = []
        source_parts = []
        length_parts = []
        for length in range(train_max // 2, train_max + 1):
            record = generate_sequences(task, length, train_per_length, role_seed(seed, "train", length))
            count = int(record["tokens"].shape[0])
            actual = int(record["length"])
            tokens_padded = torch.full((count, max_len), EMPTY, dtype=torch.long)
            tokens_padded[:, :actual] = record["tokens"]
            targets_padded = torch.full((count, max_len), IGNORE_INDEX, dtype=torch.long)
            targets_padded[:, :actual] = record["targets"]
            token_parts.append(tokens_padded)
            target_parts.append(targets_padded)
            answer_parts.append(record["answer_positions"])
            source_parts.append(record["source_positions"])
            length_parts.append(torch.full((count,), actual, dtype=torch.long))
        train_tokens = torch.cat(token_parts, dim=0)
        train_targets = torch.cat(target_parts, dim=0)
        train_answers = torch.cat(answer_parts, dim=0)
        train_sources = torch.cat(source_parts, dim=0)
        train_lengths = torch.cat(length_parts, dim=0)
        train_record = {
            "tokens": train_tokens,
            "targets": train_targets,
            "answer_positions": train_answers,
            "source_positions": train_sources,
            "lengths": train_lengths,
            "task": str(task),
            "length": -1,
            "count": int(train_tokens.shape[0]),
            "seed": seed,
        }
        if save_train:
            files[f"train_s{seed}"] = save_sequence_dataset(data_root / f"train_s{seed}.pt", train_record)

    val = generate_sequences(task, train_max, val_count, role_seed(base_seed, "val", train_max))
    files["val"] = save_sequence_dataset(data_root / "val.pt", val)

    cal = generate_sequences(task, train_max, cal_count, role_seed(base_seed, "cal", train_max))
    files["cal"] = save_sequence_dataset(data_root / "cal.pt", cal)

    for length in test_lengths:
        test = generate_sequences(task, length, test_count, role_seed(base_seed, "test", length))
        files[f"test_{length}"] = save_sequence_dataset(data_root / f"test_{length}.pt", test)

    manifest = dataset_manifest(
        task=task,
        train_max=train_max,
        base_seed=base_seed,
        train_seeds=train_seeds,
        train_generation="saved" if save_train else "on_the_fly",
        train_per_length=train_per_length,
        val_count=val_count,
        cal_count=cal_count,
        test_count=test_count,
        test_lengths=test_lengths,
        files=files,
    )
    manifest_path = data_root / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
