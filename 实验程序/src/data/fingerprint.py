from __future__ import annotations

from pathlib import Path
from typing import Iterable

from ..utils import sha256_file, sha256_json


CIFAR10_FILES = (
    "cifar-10-batches-py/batches.meta",
    "cifar-10-batches-py/data_batch_1",
    "cifar-10-batches-py/data_batch_2",
    "cifar-10-batches-py/data_batch_3",
    "cifar-10-batches-py/data_batch_4",
    "cifar-10-batches-py/data_batch_5",
    "cifar-10-batches-py/test_batch",
)


def file_content_fingerprint(root: str | Path, relative_files: Iterable[str]) -> str:
    root = Path(root)
    records = []
    for relative in relative_files:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"data file not found: {path}")
        records.append(
            {
                "path": Path(relative).as_posix(),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return sha256_json({"files": records})


def cifar10_raw_data_fingerprint(root: str | Path) -> str:
    return file_content_fingerprint(root, CIFAR10_FILES)


def compose_data_fingerprint(
    *,
    dataset: str,
    dataset_version: str,
    raw_data_fingerprint: str,
    split_fingerprint: str,
    train_subset_indices: Iterable[int],
    train_fraction: float,
    subset_seed: int,
) -> str:
    return sha256_json(
        {
            "dataset": dataset,
            "dataset_version": dataset_version,
            "raw_data_fingerprint": raw_data_fingerprint,
            "split_fingerprint": split_fingerprint,
            "train_subset_fingerprint": sha256_json(list(train_subset_indices)),
            "train_fraction": float(train_fraction),
            "subset_seed": int(subset_seed),
        }
    )
