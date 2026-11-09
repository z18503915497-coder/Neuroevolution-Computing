from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from src.utils import PROJECT_ROOT, get_git_state


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def test_chinese_untracked_file_content_changes_code_fingerprint():
    temp_root = PROJECT_ROOT / "实验数据" / "缓存" / "tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    repo = Path(tempfile.mkdtemp(prefix="git-fingerprint-", dir=temp_root))
    try:
        (repo / "实验程序" / "src").mkdir(parents=True)
        (repo / "实验程序" / "configs").mkdir(parents=True)
        (repo / "实验程序" / "src" / "base.py").write_text("BASE = 1\n", encoding="utf-8")
        _git(repo, "init")
        _git(repo, "config", "user.name", "Fingerprint Test")
        _git(repo, "config", "user.email", "fingerprint@example.invalid")
        _git(repo, "add", "实验程序/src/base.py")
        _git(repo, "commit", "-m", "base")

        chinese_file = repo / "实验程序" / "src" / "中文模块.py"
        chinese_file.write_text("VALUE = 'a'\n", encoding="utf-8")

        first = get_git_state(repo)
        second = get_git_state(repo)
        assert first["dirty"] is True
        assert first["code_fingerprint"] == second["code_fingerprint"]

        chinese_file.write_text("VALUE = 'b'\n", encoding="utf-8")
        changed = get_git_state(repo)
        assert changed["code_fingerprint"] != first["code_fingerprint"]

        (repo / "项目记录").mkdir()
        (repo / "项目记录" / "note.md").write_text("unrelated\n", encoding="utf-8")
        after_doc = get_git_state(repo)
        assert after_doc["code_fingerprint"] == changed["code_fingerprint"]
        print(
            "GIT_CODE_FINGERPRINT "
            f"first={first['code_fingerprint'][:16]} "
            f"changed={changed['code_fingerprint'][:16]} "
            f"doc_same={after_doc['code_fingerprint'] == changed['code_fingerprint']}"
        )
    finally:
        shutil.rmtree(repo, ignore_errors=True)
