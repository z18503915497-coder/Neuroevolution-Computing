from __future__ import annotations

import argparse
import getpass
import hashlib
import sys
from pathlib import Path

from .utils import PROGRAM_ROOT, load_yaml, save_yaml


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

LAB1_DEPTHS = [[4, 16, 32, 64], [8, 24, 48, 96]]
LAB1_BAD_SIGMAS = [0.02, 0.05, 0.10]
LAB1_OPTIMIZERS = ["sgd_momentum", "adamw"]

LAB3_TASKS = ["copy", "retrieval", "needle"]
LAB3_TRAIN_MAX = [64, 128, 256]
LAB3_DEPTHS = [2, 4]

LAB4_TAUS = [0.1, 0.2, 0.5]
LAB4_THIRD_AUGS = ["grayscale", "flip", "blur"]
LAB4_LABEL_FRACTIONS = [
    [0.01, 0.05, 0.25, 1.0],
    [0.01, 0.10, 0.25, 1.0],
    [0.02, 0.05, 0.25, 1.0],
]

LAB5_DATASETS = ["cora", "citeseer", "pubmed"]
LAB5_SECOND_GNNS = ["sage", "gat"]
LAB5_DEPTHS = [[2, 4, 8, 16], [2, 3, 6, 12, 24]]

LAB6_TARGETS = ["eight_gaussians", "four_corners", "three_blobs"]
LAB6_ETAS = [[0.01, 0.05, 0.1, 0.4], [0.005, 0.02, 0.08, 0.5]]
LAB6_SCALES = [1.0, 2.0, 4.0]

LAB7_T_BETAS = [[500, 1e-4, 0.04], [1000, 1e-4, 0.02]]
LAB7_MODES = [[6, 0.10], [8, 0.08], [10, 0.06]]
LAB7_RARE_WEIGHTS = [0.01, 0.02, 0.04]

LAB8_ARCHS = ["cnn", "vit"]
LAB8_CORRUPTIONS = ["gaussian_noise", "gaussian_blur", "contrast", "occlusion"]
LAB8_PGD_EPS = [2, 4, 8]

LAB9_VISUAL_ENCODERS = ["cnn_lab2", "vit_lab2", "ssl_lab4"]
LAB9_ENCODERS = ["resnet18", "vit_small"]
LAB9_P_DROPS = [0.1, 0.3, 0.5]
LAB9_GATES = ["vector", "scalar"]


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


def lab_pick(student_id: str, lab: int, a: int, b: int, options: list):
    """Exact implementation of the lab_pick rule from the Lab 1 PDF (p. 6)."""
    hk = hashlib.sha256(f"{student_id}:lab{lab}".encode("utf-8")).hexdigest()
    return options[int(hk[a:b], 16) % len(options)]


def generate_lab1_profile(student_id: str) -> dict:
    student_id = student_id.strip()
    if not student_id:
        raise ValueError("student_id must not be empty")
    lab_hash = hashlib.sha256(f"{student_id}:lab1".encode("utf-8")).hexdigest()
    student_hash = hashlib.sha256(student_id.encode("utf-8")).hexdigest()
    profile = {
        "profile": {
            "id": "P" + lab_hash[0:6],
            "student_id_hash": student_hash,
            "base_seed": int(lab_hash[6:14], 16) % (2**31),
            "test_only": student_id.upper().startswith("TEST"),
            "lab": 1,
            "lab1_depths": lab_pick(student_id, 1, 0, 2, LAB1_DEPTHS),
            "lab1_bad_sigma": lab_pick(student_id, 1, 2, 4, LAB1_BAD_SIGMAS),
            "lab1_optimizer": lab_pick(student_id, 1, 4, 6, LAB1_OPTIMIZERS),
        }
    }
    return profile


def generate_lab3_fields(student_id: str) -> dict:
    """Lab 3 profile fields from the PDF section 7 (no student_id is stored)."""
    student_id = student_id.strip()
    if not student_id:
        raise ValueError("student_id must not be empty")
    return {
        "lab3_task": lab_pick(student_id, 3, 0, 2, LAB3_TASKS),
        "lab3_train_max": lab_pick(student_id, 3, 2, 4, LAB3_TRAIN_MAX),
        "lab3_depth": lab_pick(student_id, 3, 4, 6, LAB3_DEPTHS),
    }


def generate_lab4_fields(student_id: str) -> dict:
    """Lab 4 profile fields from the PDF section 7 (no student_id is stored)."""
    student_id = student_id.strip()
    if not student_id:
        raise ValueError("student_id must not be empty")
    return {
        "lab4_tau": lab_pick(student_id, 4, 0, 2, LAB4_TAUS),
        "lab4_third_aug": lab_pick(student_id, 4, 2, 4, LAB4_THIRD_AUGS),
        "lab4_label_fractions": lab_pick(student_id, 4, 4, 6, LAB4_LABEL_FRACTIONS),
    }


def generate_lab5_fields(student_id: str) -> dict:
    """Lab 5 profile fields from the PDF section 7 (no student_id is stored)."""
    student_id = student_id.strip()
    if not student_id:
        raise ValueError("student_id must not be empty")
    return {
        "lab5_dataset": lab_pick(student_id, 5, 0, 2, LAB5_DATASETS),
        "lab5_second_gnn": lab_pick(student_id, 5, 2, 4, LAB5_SECOND_GNNS),
        "lab5_depths": lab_pick(student_id, 5, 4, 6, LAB5_DEPTHS),
    }


def generate_lab6_fields(student_id: str) -> dict:
    """Lab 6 profile fields from the PDF section 8 (no student_id is stored)."""
    student_id = student_id.strip()
    if not student_id:
        raise ValueError("student_id must not be empty")
    return {
        "lab6_target": lab_pick(student_id, 6, 0, 2, LAB6_TARGETS),
        "lab6_eta": lab_pick(student_id, 6, 2, 4, LAB6_ETAS),
        "lab6_scale": lab_pick(student_id, 6, 4, 6, LAB6_SCALES),
    }


def generate_lab7_fields(student_id: str) -> dict:
    """Lab 7 profile fields from the PDF section 7 (no student_id is stored)."""
    student_id = student_id.strip()
    if not student_id:
        raise ValueError("student_id must not be empty")
    return {
        "lab7_T_beta": lab_pick(student_id, 7, 0, 2, LAB7_T_BETAS),
        "lab7_modes": lab_pick(student_id, 7, 2, 4, LAB7_MODES),
        "lab7_rare_weight": lab_pick(student_id, 7, 4, 6, LAB7_RARE_WEIGHTS),
    }


def generate_lab8_fields(student_id: str) -> dict:
    """Lab 8 profile fields from the PDF section 7 (no student_id is stored)."""
    student_id = student_id.strip()
    if not student_id:
        raise ValueError("student_id must not be empty")
    return {
        "lab8_arch": lab_pick(student_id, 8, 0, 2, LAB8_ARCHS),
        "lab8_corruption": lab_pick(student_id, 8, 2, 4, LAB8_CORRUPTIONS),
        "lab8_pgd_eps_255": lab_pick(student_id, 8, 4, 6, LAB8_PGD_EPS),
    }


def generate_lab9_fields(student_id: str) -> dict:
    """Lab 9 profile fields from the PDF section 7 (no student_id is stored).

    The PDF code block lists four fields but its explanatory sentence names
    only three roles: the frame encoder, ``p_drop`` for E2 and the gate type.
    ``lab9_visual_encoder`` is the field with the Lab 2/Lab 4 option names and
    is the one used by the model; ``lab9_encoder`` is kept because the PDF
    still prescribes its formula, but it has no consumer in the PDF.
    """
    student_id = student_id.strip()
    if not student_id:
        raise ValueError("student_id must not be empty")
    return {
        "lab9_visual_encoder": lab_pick(student_id, 9, 0, 2, LAB9_VISUAL_ENCODERS),
        "lab9_encoder": lab_pick(student_id, 9, 0, 2, LAB9_ENCODERS),
        "lab9_p_drop": lab_pick(student_id, 9, 2, 4, LAB9_P_DROPS),
        "lab9_gate": lab_pick(student_id, 9, 4, 6, LAB9_GATES),
    }


def _read_student_id_interactive() -> str:
    if not sys.stdin.isatty():
        raise SystemExit(
            "Error: no interactive terminal detected; refusing to read student_id "
            "without hidden input. Run this command in a local Windows terminal."
        )
    value = getpass.getpass("student_id (hidden input, not echoed): ")
    value = value.strip()
    if not value:
        raise SystemExit("Error: empty student_id")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a profile from student_id")
    parser.add_argument("--lab", type=int, default=0, choices=[0, 1, 4, 5, 6, 7, 8, 9])
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--student-id", default=None)
    parser.add_argument("--profile", default=None, help="existing profile YAML for Lab 4 fields")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.lab == 1:
        if args.student_id is not None:
            raise SystemExit(
                "Error: Lab 1 profile requires hidden interactive input; "
                "do not pass student_id on the command line."
            )
        if not args.interactive:
            raise SystemExit(
                "Error: Lab 1 profile must be generated with --interactive "
                "in a local terminal."
            )
        profile = generate_lab1_profile(_read_student_id_interactive())
        meta = profile["profile"]
        out = (
            Path(args.out)
            if args.out
            else PROGRAM_ROOT / "configs" / "profiles" / f"{meta['id']}.yaml"
        )
        if out.exists():
            raise SystemExit(f"Error: profile already exists, not overwritten: {out}")
        save_yaml(out, profile)
        print(f"profile.id={meta['id']}")
        print(f"lab=1")
        print(f"lab1_depths={meta['lab1_depths']}")
        print(f"lab1_bad_sigma={meta['lab1_bad_sigma']}")
        print(f"lab1_optimizer={meta['lab1_optimizer']}")
        print(f"written={out}")
        return

    if args.lab == 4:
        if args.student_id is not None:
            raise SystemExit(
                "Error: Lab 4 profile requires hidden interactive input; "
                "do not pass student_id on the command line."
            )
        if not args.interactive:
            raise SystemExit(
                "Error: Lab 4 profile must be generated with --interactive "
                "in a local terminal."
            )
        if not args.profile:
            raise SystemExit("Error: Lab 4 requires --profile <existing profile YAML>")
        profile_path = Path(args.profile)
        profile = load_yaml(profile_path)
        fields = generate_lab4_fields(_read_student_id_interactive())
        profile.setdefault("profile", {}).update(fields)
        out = Path(args.out) if args.out else profile_path
        save_yaml(out, profile)
        print(f"lab4_tau={fields['lab4_tau']}")
        print(f"lab4_third_aug={fields['lab4_third_aug']}")
        print(f"lab4_label_fractions={fields['lab4_label_fractions']}")
        print(f"written={out}")
        return

    if args.lab == 5:
        if args.student_id is not None:
            raise SystemExit(
                "Error: Lab 5 profile requires hidden interactive input; "
                "do not pass student_id on the command line."
            )
        if not args.interactive:
            raise SystemExit(
                "Error: Lab 5 profile must be generated with --interactive "
                "in a local terminal."
            )
        if not args.profile:
            raise SystemExit("Error: Lab 5 requires --profile <existing profile YAML>")
        profile_path = Path(args.profile)
        profile = load_yaml(profile_path)
        fields = generate_lab5_fields(_read_student_id_interactive())
        profile.setdefault("profile", {}).update(fields)
        out = Path(args.out) if args.out else profile_path
        save_yaml(out, profile)
        print(f"lab5_dataset={fields['lab5_dataset']}")
        print(f"lab5_second_gnn={fields['lab5_second_gnn']}")
        print(f"lab5_depths={fields['lab5_depths']}")
        print(f"written={out}")
        return

    if args.lab == 6:
        if args.student_id is not None:
            raise SystemExit(
                "Error: Lab 6 profile requires hidden interactive input; "
                "do not pass student_id on the command line."
            )
        if not args.interactive:
            raise SystemExit(
                "Error: Lab 6 profile must be generated with --interactive "
                "in a local terminal."
            )
        if not args.profile:
            raise SystemExit("Error: Lab 6 requires --profile <existing profile YAML>")
        profile_path = Path(args.profile)
        profile = load_yaml(profile_path)
        fields = generate_lab6_fields(_read_student_id_interactive())
        profile.setdefault("profile", {}).update(fields)
        out = Path(args.out) if args.out else profile_path
        save_yaml(out, profile)
        print(f"lab6_target={fields['lab6_target']}")
        print(f"lab6_eta={fields['lab6_eta']}")
        print(f"lab6_scale={fields['lab6_scale']}")
        print(f"written={out}")
        return

    if args.lab == 7:
        if args.student_id is not None:
            raise SystemExit(
                "Error: Lab 7 profile requires hidden interactive input; "
                "do not pass student_id on the command line."
            )
        if not args.interactive:
            raise SystemExit(
                "Error: Lab 7 profile must be generated with --interactive "
                "in a local terminal."
            )
        if not args.profile:
            raise SystemExit("Error: Lab 7 requires --profile <existing profile YAML>")
        profile_path = Path(args.profile)
        profile = load_yaml(profile_path)
        fields = generate_lab7_fields(_read_student_id_interactive())
        profile.setdefault("profile", {}).update(fields)
        out = Path(args.out) if args.out else profile_path
        save_yaml(out, profile)
        print(f"lab7_T_beta={fields['lab7_T_beta']}")
        print(f"lab7_modes={fields['lab7_modes']}")
        print(f"lab7_rare_weight={fields['lab7_rare_weight']}")
        print(f"written={out}")
        return

    if args.lab == 8:
        if args.student_id is not None:
            raise SystemExit(
                "Error: Lab 8 profile requires hidden interactive input; "
                "do not pass student_id on the command line."
            )
        if not args.interactive:
            raise SystemExit(
                "Error: Lab 8 profile must be generated with --interactive "
                "in a local terminal."
            )
        if not args.profile:
            raise SystemExit("Error: Lab 8 requires --profile <existing profile YAML>")
        profile_path = Path(args.profile)
        profile = load_yaml(profile_path)
        fields = generate_lab8_fields(_read_student_id_interactive())
        profile.setdefault("profile", {}).update(fields)
        out = Path(args.out) if args.out else profile_path
        save_yaml(out, profile)
        print(f"lab8_arch={fields['lab8_arch']}")
        print(f"lab8_corruption={fields['lab8_corruption']}")
        print(f"lab8_pgd_eps_255={fields['lab8_pgd_eps_255']}")
        print(f"written={out}")
        return

    if args.lab == 9:
        if args.student_id is not None:
            raise SystemExit(
                "Error: Lab 9 profile requires hidden interactive input; "
                "do not pass student_id on the command line."
            )
        if not args.interactive:
            raise SystemExit(
                "Error: Lab 9 profile must be generated with --interactive "
                "in a local terminal."
            )
        if not args.profile:
            raise SystemExit("Error: Lab 9 requires --profile <existing profile YAML>")
        profile_path = Path(args.profile)
        profile = load_yaml(profile_path)
        fields = generate_lab9_fields(_read_student_id_interactive())
        profile.setdefault("profile", {}).update(fields)
        out = Path(args.out) if args.out else profile_path
        save_yaml(out, profile)
        print(f"lab9_visual_encoder={fields['lab9_visual_encoder']}")
        print(f"lab9_encoder={fields['lab9_encoder']}")
        print(f"lab9_p_drop={fields['lab9_p_drop']}")
        print(f"lab9_gate={fields['lab9_gate']}")
        print(f"written={out}")
        return

    if args.student_id is None:
        raise SystemExit("Error: Lab 0 profile requires --student-id")
    profile = generate_profile(args.student_id)
    meta = profile["profile"]
    out = Path(args.out) if args.out else PROGRAM_ROOT / "configs" / "profiles" / f"{meta['id']}.yaml"
    save_yaml(out, profile)
    print(f"profile.id={meta['id']}")
    print(f"test_only={str(meta['test_only']).lower()}")
    print(f"written={out}")


if __name__ == "__main__":
    main()
