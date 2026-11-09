from __future__ import annotations

from pathlib import Path

from src.data.fingerprint import compose_data_fingerprint, file_content_fingerprint


def test_file_content_fingerprint_detects_one_byte_change(tmp_path: Path):
    root = tmp_path / "raw"
    root.mkdir()
    (root / "a.bin").write_bytes(b"abc")
    (root / "b.bin").write_bytes(b"def")
    first = file_content_fingerprint(root, ["a.bin", "b.bin"])
    same = file_content_fingerprint(root, ["a.bin", "b.bin"])
    assert first == same

    other_root = tmp_path / "moved"
    other_root.mkdir()
    (other_root / "a.bin").write_bytes(b"abc")
    (other_root / "b.bin").write_bytes(b"def")
    assert file_content_fingerprint(other_root, ["a.bin", "b.bin"]) == first

    (root / "a.bin").write_bytes(b"abd")
    changed = file_content_fingerprint(root, ["a.bin", "b.bin"])
    assert changed != first
    print(f"DATA_FINGERPRINT before={first[:16]} after={changed[:16]}")


def test_composed_fingerprint_includes_raw_and_subset():
    base = dict(
        dataset="cifar10",
        dataset_version="cifar10-python",
        raw_data_fingerprint="raw-a",
        split_fingerprint="split-a",
        train_subset_indices=[1, 2, 3],
        train_fraction=0.5,
        subset_seed=17,
    )
    first = compose_data_fingerprint(**base)
    changed_raw = compose_data_fingerprint(**{**base, "raw_data_fingerprint": "raw-b"})
    changed_subset = compose_data_fingerprint(
        **{**base, "train_subset_indices": [1, 2, 4]}
    )
    assert first != changed_raw
    assert first != changed_subset
