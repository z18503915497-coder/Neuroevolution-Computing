from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from .utils import PROJECT_ROOT, save_yaml


TRAIN_FRACTIONS = [0.20, 0.25, 0.30, 0.35]
WIDTHS = [48, 64, 96, 128]
DEPTHS = [3, 4, 5]
BATCH_SIZES = [64, 128, 256]
OPTIMIZERS = ["adamw", "sgd"]
SCHEDULERS = ["cosine", "step"]
PROFILE_BATCH_SIZES = [
    [1, 8, 32, 64],
    [1, 8, 32, 128],
    [1, 16, 64, 256],
]


def generate_profile(student_id: str) -> dict:
    student_id = student_id.strip()
    if not student_id:
        raise ValueError("student_id must not be empty")
    h = hashlib.sha256(student_id.encode("utf-8")).hexdigest()
    profile = {
        "profile": {
            "id": "P" + h[0:6],
            "student_id_hash": h,
            "base_seed": int(h[0:8], 16) % (2**31),
            "test_only": student_id.upper().startswith("TEST"),
            "data": {
                "train_fraction": TRAIN_FRACTIONS[int(h[8:10], 16) % len(TRAIN_FRACTIONS)],
                "num_workers": 0,
            },
            "model": {
                "width": WIDTHS[int(h[10:12], 16) % len(WIDTHS)],
                "depth": DEPTHS[int(h[12:14], 16) % len(DEPTHS)],
            },
            "train": {
                "batch_size": BATCH_SIZES[int(h[14:16], 16) % len(BATCH_SIZES)],
            },
            "optimizer": {
                "name": OPTIMIZERS[int(h[16:18], 16) % len(OPTIMIZERS)],
            },
            "scheduler": {
                "name": SCHEDULERS[int(h[18:20], 16) % len(SCHEDULERS)],
            },
            "profiling": {
                "batch_sizes": PROFILE_BATCH_SIZES[int(h[20:22], 16) % len(PROFILE_BATCH_SIZES)],
            },
        }
    }
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a Lab 0 profile from student_id")
    parser.add_argument("--student-id", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    profile = generate_profile(args.student_id)
    meta = profile["profile"]
    out = Path(args.out) if args.out else PROJECT_ROOT / "configs" / "profiles" / f"{meta['id']}.yaml"
    save_yaml(out, profile)
    print(f"profile.id={meta['id']}")
    print(f"test_only={str(meta['test_only']).lower()}")
    print(f"written={out}")


if __name__ == "__main__":
    main()
