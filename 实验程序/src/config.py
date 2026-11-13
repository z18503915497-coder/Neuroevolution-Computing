from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from .utils import get_dotted, load_yaml, parse_scalar, resolve_program_path, set_dotted, sha256_json


REQUIRED_PATHS = [
    "experiment.name",
    "experiment.seed",
    "data.name",
    "data.root",
    "data.train_fraction",
    "data.num_workers",
    "data.split_seed",
    "model.name",
    "model.width",
    "model.depth",
    "optimizer.name",
    "optimizer.lr",
    "scheduler.name",
    "train.epochs",
    "train.batch_size",
    "train.amp",
]


def _profile_root(profile: dict) -> dict:
    nested = profile.get("profile")
    if isinstance(nested, dict):
        return nested
    return profile


def apply_profile(config: dict, profile: dict) -> dict:
    profile = _profile_root(profile)
    if "id" not in profile or "student_id_hash" not in profile:
        raise ValueError("profile must contain id and student_id_hash")
    if "base_seed" not in profile:
        raise ValueError("profile must contain base_seed")

    config.setdefault("profile", {})
    config["profile"].update(
        {
            "id": profile["id"],
            "student_id_hash": profile["student_id_hash"],
            "base_seed": int(profile["base_seed"]),
            "test_only": bool(profile.get("test_only", False)),
        }
    )
    for key in (
        "lab",
        "lab1_depths",
        "lab1_bad_sigma",
        "lab1_optimizer",
        "lab2_fractions",
        "lab2_corruptions",
        "lab2_strong_aug",
        "lab3_task",
        "lab3_train_max",
        "lab3_depth",
        "lab4_tau",
        "lab4_third_aug",
        "lab4_label_fractions",
        "lab5_dataset",
        "lab5_second_gnn",
        "lab5_depths",
        "lab6_target",
        "lab6_eta",
        "lab6_scale",
        "lab7_T_beta",
        "lab7_modes",
        "lab7_rare_weight",
        "lab9_visual_encoder",
        "lab9_encoder",
        "lab9_p_drop",
        "lab9_gate",
    ):
        if key in profile:
            config["profile"][key] = profile[key]
    config["experiment"]["seed"] = int(profile["base_seed"])

    pdata = profile.get("data", {})
    if "train_fraction" in pdata:
        config["data"]["train_fraction"] = float(pdata["train_fraction"])
    if "num_workers" in pdata:
        config["data"]["num_workers"] = int(pdata["num_workers"])

    pmodel = profile.get("model", {})
    if "width" in pmodel:
        config["model"]["width"] = int(pmodel["width"])
    if "depth" in pmodel:
        config["model"]["depth"] = int(pmodel["depth"])

    ptrain = profile.get("train", {})
    if "batch_size" in ptrain:
        config["train"]["batch_size"] = int(ptrain["batch_size"])

    popt = profile.get("optimizer", {})
    if "name" in popt:
        config["optimizer"]["name"] = str(popt["name"])
    if "lab1_optimizer" in profile:
        config.setdefault("optimizer", {})["name"] = str(profile["lab1_optimizer"])

    psched = profile.get("scheduler", {})
    if "name" in psched:
        config["scheduler"]["name"] = str(psched["name"])

    pprof = profile.get("profiling", {})
    batch_sizes = pprof.get("batch_sizes", profile.get("profile_batch_sizes"))
    if batch_sizes is not None:
        config.setdefault("profiling", {})["batch_sizes"] = [int(x) for x in batch_sizes]

    return config


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    config_path = resolve_program_path(path)
    config = load_yaml(config_path)
    config = deepcopy(config)
    config.setdefault("profile", {})

    # profile.path must be resolvable before profiles are merged; the remaining
    # overrides are applied after the profile, as before.
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set value must be key=value, got: {item}")
        key, value = item.split("=", 1)
        if key.strip() == "profile.path":
            set_dotted(config, "profile.path", parse_scalar(value))

    raw_profile_path = get_dotted(config, "profile.path")
    config["profile"]["path"] = str(raw_profile_path) if raw_profile_path else ""

    profile_rel = get_dotted(config, "profile.path")
    if profile_rel:
        profile_path = resolve_program_path(profile_rel)
        profile = load_yaml(profile_path)
        apply_profile(config, profile)
        config["profile"]["path"] = profile_rel

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set value must be key=value, got: {item}")
        key, value = item.split("=", 1)
        if not key.strip():
            raise ValueError(f"empty override key: {item}")
        set_dotted(config, key.strip(), parse_scalar(value))

    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    missing = [path for path in REQUIRED_PATHS if get_dotted(config, path) is None]
    if missing:
        raise ValueError(f"missing required config keys: {', '.join(missing)}")
    if int(get_dotted(config, "experiment.seed")) < 0:
        raise ValueError("experiment.seed must be non-negative")
    fraction = float(get_dotted(config, "data.train_fraction"))
    if not 0.0 < fraction <= 1.0:
        raise ValueError("data.train_fraction must be in (0, 1]")
    if int(get_dotted(config, "model.width")) <= 0 or int(get_dotted(config, "model.depth")) <= 0:
        raise ValueError("model.width and model.depth must be positive")
    if int(get_dotted(config, "train.epochs")) <= 0:
        raise ValueError("train.epochs must be positive")
    if int(get_dotted(config, "train.batch_size")) <= 0:
        raise ValueError("train.batch_size must be positive")


def materialize_runtime_conditions(config: dict, conditions: dict) -> dict:
    """Embed every runtime condition that changes training into the identity."""
    config.setdefault("runtime_conditions", {})
    config["runtime_conditions"].update(deepcopy(conditions))
    return config


def config_hash(config: dict) -> str:
    return sha256_json(config)


def experiment_conditions(config: dict) -> dict:
    conditions = deepcopy(config)
    conditions.setdefault("experiment", {}).pop("seed", None)
    return conditions


def experiment_conditions_hash(config: dict) -> str:
    return sha256_json(experiment_conditions(config))


def apply_overrides(config: dict, overrides: list[str] | None) -> dict:
    for item in overrides or []:
        key, value = item.split("=", 1)
        set_dotted(config, key.strip(), parse_scalar(value))
    validate_config(config)
    return config


def resolved_config_for_save(config: dict) -> dict:
    return deepcopy(config)
