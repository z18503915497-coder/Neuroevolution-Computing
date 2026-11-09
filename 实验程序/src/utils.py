from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

PROGRAM_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PROGRAM_ROOT.parent
RESULTS_ROOT = PROJECT_ROOT / "实验结果"
DATA_ROOT = PROJECT_ROOT / "实验数据"


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def sha256_file(path: Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def iso_now() -> str:
    return now_utc().isoformat(timespec="seconds")


def resolve_path(path: str | os.PathLike, root: Path = PROJECT_ROOT) -> Path:
    p = Path(path)
    return p if p.is_absolute() else root / p


def resolve_program_path(path: str | os.PathLike) -> Path:
    return resolve_path(path, root=PROGRAM_ROOT)


def resolve_project_path(path: str | os.PathLike) -> Path:
    return resolve_path(path, root=PROJECT_ROOT)


def normalize_data_path(path: str | os.PathLike) -> str:
    normalized = str(path).replace("\\", "/")
    mapping = {
        "data/raw": "实验数据/数据集",
        "./data/raw": "实验数据/数据集",
        "data/splits": "实验数据/数据划分",
        "./data/splits": "实验数据/数据划分",
        "data/cache": "实验数据/缓存",
        "./data/cache": "实验数据/缓存",
    }
    return mapping.get(normalized, str(path))


def resolve_data_path(path: str | os.PathLike) -> Path:
    return resolve_project_path(normalize_data_path(path))


def normalize_output_root(path: str | os.PathLike) -> str:
    normalized = str(path).replace("\\", "/")
    if normalized in {"runs", "runs/", "./runs", "./runs/"}:
        return "实验结果/实验0"
    return str(path)


def normalize_run_path(path: str | os.PathLike) -> str:
    normalized = str(path).replace("\\", "/")
    if normalized.startswith("runs/"):
        return "实验结果/实验0/" + normalized[len("runs/") :]
    if normalized.startswith("./runs/"):
        return "实验结果/实验0/" + normalized[len("./runs/") :]
    return str(path)


def resolve_run_path(path: str | os.PathLike) -> Path:
    return resolve_project_path(normalize_run_path(path))


def resolve_results_root(config: dict | None = None) -> Path:
    output_root = "实验结果/实验0"
    if config is not None:
        output_root = config.get("experiment", {}).get("output_root", output_root)
    return resolve_project_path(normalize_output_root(output_root))


def relative_path(path: str | os.PathLike) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


def deep_merge(base: dict, override: dict) -> dict:
    result = json.loads(json.dumps(base))
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def get_dotted(mapping: dict, key: str, default: Any = None) -> Any:
    current: Any = mapping
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def set_dotted(mapping: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    current = mapping
    for part in parts[:-1]:
        current = current.setdefault(part, {})
        if not isinstance(current, dict):
            raise TypeError(f"cannot set nested key through non-dict: {key}")
    current[parts[-1]] = value


def parse_scalar(text: str) -> Any:
    return yaml.safe_load(text)


def load_yaml(path: str | os.PathLike) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def save_yaml(path: str | os.PathLike, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def load_json(path: str | os.PathLike) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | os.PathLike, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=False)
        f.write("\n")
    tmp.replace(path)


def append_jsonl(path: str | os.PathLike, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=False) + "\n")


def flatten_dict(data: dict, prefix: str = "") -> dict:
    result: dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            result.update(flatten_dict(value, name))
        else:
            result[name] = value
    return result


def _run_git(
    args: list[str],
    root: str | os.PathLike = PROJECT_ROOT,
) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=Path(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def get_git_state(root: str | os.PathLike | None = None) -> dict:
    root = Path(root).resolve() if root is not None else PROJECT_ROOT
    inside = _run_git(["rev-parse", "--is-inside-work-tree"], root)
    if inside is None or inside.returncode != 0:
        return {
            "commit": None,
            "dirty": True,
            "status": "not-a-git-repository",
            "diff": "",
            "code_fingerprint": sha256_json({"commit": None, "dirty": True, "diff": ""}),
            "dirty_scope": "experiment code/config",
        }

    commit_result = _run_git(["rev-parse", "HEAD"], root)
    commit = commit_result.stdout.strip() if commit_result and commit_result.returncode == 0 else None

    code_paths = ["--", "实验程序/src", "实验程序/configs"]
    status_result = _run_git(
        ["status", "--porcelain", "-z", "--untracked-files=all", *code_paths],
        root,
    )
    entries = (
        [entry for entry in status_result.stdout.split("\0") if entry]
        if status_result and status_result.returncode == 0
        else []
    )
    dirty = bool(entries)

    diff = ""
    if commit:
        diff_result = _run_git(["diff", "HEAD", *code_paths], root)
        if diff_result and diff_result.returncode == 0:
            diff = diff_result.stdout

    untracked: dict[str, str | None] = {}
    for entry in entries:
        if not entry.startswith("?? "):
            continue
        relative = entry[3:]
        path = root / relative
        if path.is_file():
            untracked[relative] = sha256_file(path)

    code_fingerprint = sha256_json(
        {
            "commit": commit,
            "dirty": dirty,
            "diff": diff,
            "untracked": untracked,
        }
    )
    return {
        "commit": commit,
        "dirty": dirty,
        "status": "\n".join(entries),
        "diff": diff,
        "code_fingerprint": code_fingerprint,
        "dirty_scope": "实验程序/src, 实验程序/configs",
    }


def resolve_device(name: str | None) -> torch.device:
    if name is None or str(name).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is not available")
    return device


def seed_everything(
    seed: int,
    deterministic: bool = True,
    strict: bool = False,
    num_threads: int | None = None,
) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if num_threads is not None:
        torch.set_num_threads(int(num_threads))
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=not strict)
        except TypeError:
            torch.use_deterministic_algorithms(True)


def get_env_info(device: torch.device) -> dict:
    import torchvision

    cuda_available = torch.cuda.is_available()
    device_name = platform.processor() or platform.machine()
    if device.type == "cuda" and cuda_available:
        device_name = torch.cuda.get_device_name(0)
    return {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda_available else None,
        "os": platform.platform(),
        "device_type": device.type,
        "device_name": device_name,
        "num_threads": torch.get_num_threads(),
    }


def get_lock_hash() -> str | None:
    return sha256_file(PROGRAM_ROOT / "requirements.lock")


def get_lock_text() -> str:
    path = PROGRAM_ROOT / "requirements.lock"
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8")


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
