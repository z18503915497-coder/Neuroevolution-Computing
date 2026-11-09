from __future__ import annotations

import secrets
from datetime import datetime, timezone
from pathlib import Path

from ..utils import (
    PROJECT_ROOT,
    get_env_info,
    get_lock_hash,
    get_lock_text,
    iso_now,
    relative_path,
    save_json,
    save_yaml,
    sha256_json,
)


def build_exp_id(
    condition_hash: str,
    data_fingerprint: str,
    seed: int,
    git_state: dict,
) -> str:
    code_fingerprint = git_state.get("code_fingerprint")
    if not code_fingerprint:
        code_fingerprint = sha256_json(
            {
                "commit": git_state.get("commit"),
                "dirty": bool(git_state.get("dirty")),
            }
        )
    payload = {
        "code": {
            "commit": git_state.get("commit"),
            "dirty": bool(git_state.get("dirty")),
            "fingerprint": code_fingerprint,
        },
        "condition_hash": condition_hash,
        "data_fingerprint": data_fingerprint,
        "seed": int(seed),
    }
    return sha256_json(payload)


def new_run_id(exp_id: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    nonce = secrets.token_hex(4)
    return f"{exp_id}_{stamp}_{nonce}"


def create_run_dir(runs_root: str | Path, exp_id: str) -> tuple[str, Path]:
    runs_root = Path(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)
    for _ in range(8):
        run_id = new_run_id(exp_id)
        path = runs_root / run_id
        try:
            path.mkdir(parents=True, exist_ok=False)
            return run_id, path
        except FileExistsError:
            continue
    raise RuntimeError("could not create a unique run directory")


def build_manifest(
    *,
    run_id: str,
    exp_id: str,
    config: dict,
    config_hash: str,
    git_state: dict,
    data_info: dict,
    seed: int,
    device,
    num_parameters: int,
    resume_from: str | None = None,
    run_dir: str | Path | None = None,
    condition_hash: str | None = None,
) -> dict:
    env = get_env_info(device)
    return {
        "run_id": run_id,
        "exp_id": exp_id,
        "created_at": iso_now(),
        "profile": {
            "id": config.get("profile", {}).get("id"),
            "student_id_hash": config.get("profile", {}).get("student_id_hash"),
            "base_seed": config.get("profile", {}).get("base_seed"),
            "test_only": bool(config.get("profile", {}).get("test_only", False)),
            "path": config.get("profile", {}).get("path"),
        },
        "git": {
            "commit": git_state.get("commit"),
            "dirty": bool(git_state.get("dirty")),
            "code_fingerprint": git_state.get("code_fingerprint"),
            "dirty_scope": git_state.get("dirty_scope"),
        },
        "config_hash": config_hash,
        "condition_hash": condition_hash,
        "data": data_info,
        "data_fingerprint": data_info.get("data_fingerprint"),
        "seed": int(seed),
        "determinism": {
            "deterministic": bool(config["experiment"].get("deterministic", True)),
            "deterministic_strict": bool(config["experiment"].get("deterministic_strict", False)),
            "amp": bool(config["train"].get("amp", False)),
            "num_workers": int(config["data"].get("num_workers", 0)),
            "num_threads": env.get("num_threads"),
        },
        "environment": env,
        "lock_hash": get_lock_hash(),
        "num_parameters": int(num_parameters),
        "resolved_config_path": "config.resolved.yaml",
        "resume_from": resume_from,
        "run_dir": relative_path(run_dir) if run_dir is not None else None,
    }


def write_environment(run_dir: str | Path, device) -> None:
    run_dir = Path(run_dir)
    env = get_env_info(device)
    lines = [
        f"Python: {env['python']}",
        f"Python executable: {env['python_executable']}",
        f"PyTorch: {env['torch']}",
        f"Torchvision: {env['torchvision']}",
        f"NumPy: {env['numpy']}",
        f"CUDA: {env['cuda']}",
        f"cuDNN: {env['cudnn']}",
        f"OS: {env['os']}",
        f"Device: {env['device_type']} / {env['device_name']}",
        f"Torch threads: {env['num_threads']}",
        f"Dependency lock hash: {get_lock_hash()}",
        "",
        "Installed packages (requirements.lock):",
        get_lock_text().rstrip(),
    ]
    (run_dir / "environment.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_git_artifacts(run_dir: str | Path, git_state: dict) -> None:
    run_dir = Path(run_dir)
    if not git_state.get("dirty"):
        return
    parts = []
    if git_state.get("status"):
        parts.append("git status --porcelain:\n" + git_state["status"])
    if git_state.get("diff"):
        parts.append("git diff HEAD:\n" + git_state["diff"])
    (run_dir / "git.diff").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def write_resolved_config(run_dir: str | Path, config: dict) -> None:
    save_yaml(Path(run_dir) / "config.resolved.yaml", config)


def write_manifest(run_dir: str | Path, manifest: dict) -> None:
    save_json(Path(run_dir) / "manifest.json", manifest)


def find_run_dir(runs_root: str | Path, run_id: str) -> Path:
    runs_root = Path(runs_root).resolve()
    path = (runs_root / run_id).resolve()
    if runs_root not in path.parents:
        raise ValueError(f"invalid run id: {run_id}")
    if not path.is_dir():
        raise FileNotFoundError(f"run directory not found: {path}")
    return path


def load_manifest(run_dir: str | Path) -> dict:
    import json

    with (Path(run_dir) / "manifest.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def find_run_dir_any(run_id: str) -> Path:
    results_root = PROJECT_ROOT / "实验结果"
    candidates = [results_root / "实验0", *sorted(results_root.glob("实验*"))]
    seen: set[Path] = set()
    for lab_dir in candidates:
        lab_dir = lab_dir.resolve()
        if lab_dir in seen:
            continue
        seen.add(lab_dir)
        path = (lab_dir / run_id).resolve()
        if path.is_dir() and lab_dir in path.parents:
            return path
    raise FileNotFoundError(f"run directory not found under {results_root}: {run_id}")
