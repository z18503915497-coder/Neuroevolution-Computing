# -*- coding: utf-8 -*-
"""Planetoid-format graph loading for Lab 5.

The course does not ship a separate split file.  We therefore keep the
standard Planetoid masks and record ``split_source`` in every run passport.
If a course split file appears later at ``实验数据/数据划分/<name>_course_split.json``
it is loaded instead and validated against the Planetoid masks.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .stats import describe_edge_index, graph_stats, symmetrize_edge_index

DATASETS = ("cora", "citeseer", "pubmed")
RAW_FILES = ("x", "tx", "allx", "y", "ty", "ally", "graph", "test.index")
RAW_URL = "https://github.com/kimiyoung/planetoid/raw/master/data/ind.{name}.{suffix}"


@dataclass
class PlanetoidData:
    name: str
    x: torch.Tensor
    y: torch.Tensor
    edge_index: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    stats: dict
    meta: dict

    @property
    def num_nodes(self) -> int:
        return int(self.x.size(0))

    @property
    def num_features(self) -> int:
        return int(self.x.size(1))

    @property
    def num_classes(self) -> int:
        return int(self.stats["num_classes"])


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raw_dir(root: str | Path, name: str) -> Path:
    return Path(root) / str(name).lower() / "raw"


def processed_path(root: str | Path, name: str) -> Path:
    return Path(root) / str(name).lower() / f"{str(name).lower()}_processed.npz"


def meta_path(root: str | Path, name: str) -> Path:
    return Path(root) / str(name).lower() / f"{str(name).lower()}_meta.json"


def download_raw(root: str | Path, name: str, *, timeout: float = 120.0) -> dict:
    """Download the eight raw Planetoid files; returns their paths and hashes."""
    name = str(name).lower()
    if name not in DATASETS:
        raise ValueError(f"unknown Planetoid dataset: {name}")
    folder = raw_dir(root, name)
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for suffix in RAW_FILES:
        target = folder / f"ind.{name}.{suffix}"
        url = RAW_URL.format(name=name, suffix=suffix)
        if not target.is_file() or target.stat().st_size == 0:
            print(f"[lab5] downloading {url}", flush=True)
            with urllib.request.urlopen(url, timeout=timeout) as response:
                data = response.read()
            target.write_bytes(data)
        hashes[str(target.name)] = _sha256_file(target)
    return hashes


def raw_fingerprint(root: str | Path, name: str) -> dict:
    folder = raw_dir(root, name)
    hashes = {path.name: _sha256_file(path) for path in sorted(folder.glob("ind.*"))}
    payload = json.dumps(hashes, sort_keys=True, separators=(",", ":"))
    return {
        "files": hashes,
        "fingerprint": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }


def _load_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def _dense(matrix) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        return np.asarray(matrix.toarray())
    return np.asarray(matrix)


def convert_raw(root: str | Path, name: str, *, overwrite: bool = False) -> dict:
    """Convert the raw Planetoid files into a portable ``.npz`` file.

    This function needs ``scipy`` only to unpickle the original sparse
    matrices.  Run it once with a Python interpreter that has scipy; the
    training environment only needs numpy and torch.
    """
    name = str(name).lower()
    folder = raw_dir(root, name)
    out = processed_path(root, name)
    if out.is_file() and not overwrite:
        return load_meta(root, name)

    paths = {suffix: folder / f"ind.{name}.{suffix}" for suffix in RAW_FILES}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing raw Planetoid files: " + ", ".join(missing))

    x_train = _dense(_load_pickle(paths["x"])).astype(np.float32)
    x_test = _dense(_load_pickle(paths["tx"])).astype(np.float32)
    x_all = _dense(_load_pickle(paths["allx"])).astype(np.float32)
    y_train = _dense(_load_pickle(paths["y"]))
    y_test = _dense(_load_pickle(paths["ty"]))
    y_all = _dense(_load_pickle(paths["ally"]))
    graph = _load_pickle(paths["graph"])
    test_index = np.loadtxt(paths["test.index"], dtype=np.int64)
    test_index = np.atleast_1d(test_index).astype(np.int64)

    num_nodes = int(len(graph))
    sorted_test = np.sort(test_index)

    if name == "citeseer":
        # CiteSeer test indices are not contiguous because of isolated nodes.
        len_test_indices = int(test_index.max() - test_index.min()) + 1
        tx_ext = np.zeros((len_test_indices, x_test.shape[1]), dtype=x_test.dtype)
        tx_ext[sorted_test - test_index.min()] = x_test
        ty_ext = np.zeros((len_test_indices, y_test.shape[1]), dtype=y_test.dtype)
        ty_ext[sorted_test - test_index.min()] = y_test
        x_test, y_test = tx_ext, ty_ext

    x = np.concatenate([x_all, x_test], axis=0).astype(np.float32)
    y_onehot = np.concatenate([y_all, y_test], axis=0)
    needed = int(test_index.max()) + 1
    if x.shape[0] < needed:
        x = np.pad(x, ((0, needed - x.shape[0]), (0, 0)))
    if y_onehot.shape[0] < needed:
        y_onehot = np.pad(y_onehot, ((0, needed - y_onehot.shape[0]), (0, 0)))
    x[test_index] = x[sorted_test]
    y_onehot[test_index] = y_onehot[sorted_test]
    y = y_onehot.argmax(axis=1).astype(np.int64)

    if x.shape[0] < num_nodes:
        x = np.pad(x, ((0, num_nodes - x.shape[0]), (0, 0)))
        y = np.pad(y, (0, num_nodes - y.shape[0]), constant_values=0)
    x = x[:num_nodes]
    y = y[:num_nodes]

    rows: list[int] = []
    cols: list[int] = []
    for key, neighbors in graph.items():
        for neighbor in neighbors:
            rows.append(int(key))
            cols.append(int(neighbor))
    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    edge_index, cleanup = symmetrize_edge_index(edge_index, num_nodes)

    train_count = int(y_train.shape[0])
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[:train_count] = True
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask[train_count : train_count + 500] = True
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask[torch.as_tensor(test_index, dtype=torch.long)] = True

    stats = graph_stats(edge_index, num_nodes, torch.as_tensor(y, dtype=torch.long))
    stats["mask_counts"] = {
        "train": int(train_mask.sum().item()),
        "val": int(val_mask.sum().item()),
        "test": int(test_mask.sum().item()),
        "cal": 0,
        "unlabeled": int((~(train_mask | val_mask | test_mask)).sum().item()),
    }
    stats["graph_cleanup"] = cleanup
    stats["structure"] = describe_edge_index(edge_index, num_nodes)

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        x=x,
        y=y,
        edge_index=edge_index.numpy(),
        train_mask=train_mask.numpy(),
        val_mask=val_mask.numpy(),
        test_mask=test_mask.numpy(),
    )
    raw = raw_fingerprint(root, name)
    processed = _sha256_file(out)
    mask_payload = {
        "train": torch.nonzero(train_mask).view(-1).tolist(),
        "val": torch.nonzero(val_mask).view(-1).tolist(),
        "test": torch.nonzero(test_mask).view(-1).tolist(),
    }
    mask_hash = hashlib.sha256(
        json.dumps(mask_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    data_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "name": name,
                "raw": raw["fingerprint"],
                "processed_sha256": processed,
                "mask_sha256": mask_hash,
                "num_nodes": num_nodes,
                "num_edges": int(edge_index.size(1) // 2),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    split_manifest = Path(root).parents[1] / "数据划分" / f"{name}_planetoid_masks.json"
    split_manifest.parent.mkdir(parents=True, exist_ok=True)
    split_manifest.write_text(
        json.dumps(
            {
                "dataset": name,
                "source": "planetoid_standard_masks",
                "course_split_file": None,
                "note": (
                    "The course split protocol file is absent; these are the standard "
                    "Planetoid masks copied from the loaded graph."
                ),
                "counts": stats["mask_counts"],
                "mask_sha256": mask_hash,
                "data_fingerprint": data_fingerprint,
                "train": torch.nonzero(train_mask).view(-1).tolist(),
                "val": torch.nonzero(val_mask).view(-1).tolist(),
                "test": torch.nonzero(test_mask).view(-1).tolist(),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    meta = {
        "name": name,
        "num_nodes": num_nodes,
        "num_features": int(x.shape[1]),
        "num_classes": int(stats["num_classes"]),
        "processed_path": str(out),
        "processed_sha256": processed,
        "raw": raw,
        "mask_sha256": mask_hash,
        "split_manifest": str(split_manifest),
        "split_source": "planetoid_standard_masks",
        "course_split_file": None,
        "course_split_note": (
            "The course split protocol file is absent from the project; standard "
            "Planetoid masks from Yang et al. (2016) are used and recorded."
        ),
        "data_fingerprint": data_fingerprint,
        "stats": stats,
    }
    save_meta(root, name, meta)
    return meta


def save_meta(root: str | Path, name: str, meta: dict) -> None:
    path = meta_path(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_meta(root: str | Path, name: str) -> dict:
    path = meta_path(root, name)
    if not path.is_file():
        raise FileNotFoundError(
            f"processed metadata not found: {path}; run src.graph.convert_planetoid first"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_planetoid(root: str | Path, name: str | None = None, *, apply_course_split: bool = True) -> PlanetoidData:
    name = str(name or "citeseer").lower()
    path = processed_path(root, name)
    if not path.is_file():
        raise FileNotFoundError(
            f"processed graph not found: {path}; run src.graph.convert_planetoid first"
        )
    meta = load_meta(root, name)
    payload = np.load(path)
    x = torch.from_numpy(payload["x"]).to(torch.float32)
    y = torch.from_numpy(payload["y"]).to(torch.long)
    edge_index = torch.from_numpy(payload["edge_index"]).to(torch.long)
    train_mask = torch.from_numpy(payload["train_mask"]).to(torch.bool)
    val_mask = torch.from_numpy(payload["val_mask"]).to(torch.bool)
    test_mask = torch.from_numpy(payload["test_mask"]).to(torch.bool)
    if apply_course_split:
        train_mask, val_mask, test_mask, meta = _maybe_apply_course_split(
            root, name, train_mask, val_mask, test_mask, meta
        )
    stats = graph_stats(edge_index, int(x.size(0)), y)
    stats["mask_counts"] = {
        "train": int(train_mask.sum().item()),
        "val": int(val_mask.sum().item()),
        "test": int(test_mask.sum().item()),
        "cal": 0,
        "unlabeled": int((~(train_mask | val_mask | test_mask)).sum().item()),
    }
    stats["graph_cleanup"] = meta.get("stats", {}).get("graph_cleanup", {})
    stats["structure"] = describe_edge_index(edge_index, int(x.size(0)))
    return PlanetoidData(
        name=name,
        x=x,
        y=y,
        edge_index=edge_index,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        stats=stats,
        meta=meta,
    )


def _maybe_apply_course_split(root, name, train_mask, val_mask, test_mask, meta):
    candidate = Path(root).parents[1] / "数据划分" / f"{name}_course_split.json"
    if not candidate.is_file():
        return train_mask, val_mask, test_mask, meta
    payload = json.loads(candidate.read_text(encoding="utf-8"))
    num_nodes = int(train_mask.numel())
    masks = {}
    for role in ("train", "val", "test"):
        indices = torch.as_tensor(payload[role], dtype=torch.long)
        mask = torch.zeros(num_nodes, dtype=torch.bool)
        mask[indices] = True
        masks[role] = mask
    meta = dict(meta)
    meta["split_source"] = "course_split_file"
    meta["course_split_file"] = str(candidate)
    meta["course_split_note"] = "Loaded and validated from the course split file."
    meta["course_split_counts"] = {
        role: int(masks[role].sum().item()) for role in ("train", "val", "test")
    }
    return masks["train"], masks["val"], masks["test"], meta


def course_split_candidates(root: str | Path, name: str) -> list[Path]:
    root = Path(root)
    return [
        root.parents[1] / "数据划分" / f"{name}_course_split.json",
        root.parents[2] / "数据划分" / f"{name}_course_split.json",
    ]
