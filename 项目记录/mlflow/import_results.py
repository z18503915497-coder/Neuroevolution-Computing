# -*- coding: utf-8 -*-
"""把 实验结果/实验0..9 下所有 RUN 目录导入 MLflow（批量写库版）。

用法（在 项目记录/mlflow/.venv 里跑）：
    python import_results.py            # 增量导入：只导入还没导入过的 RUN
    python import_results.py --rebuild  # 清空重建（需要先关掉 MLflow 服务）

数据只读：本脚本不会修改 实验结果/ 下的任何文件。
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import yaml
from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient

ROOT = Path(r"W:\研二\神经进化计算")
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "实验结果"
DB = HERE / "mlflow.db"
ART = HERE / "mlruns"
TRACKING_URI = "sqlite:///" + DB.as_posix()

RUN_PAT = re.compile(r"^[0-9a-f]{64}_\d{8}T\d{6}Z_[0-9a-f]{8}$")
TEXT_SUFFIXES = {".json", ".jsonl", ".yaml", ".yml", ".txt", ".csv", ".md"}
MAX_TEXT_BYTES = 2 * 1024 * 1024
MAX_PLOTS = 6
BATCH = 1000
LIMIT_TIME_MS = 300_000


def clean(name: str) -> str:
    out = re.sub(r"[^0-9A-Za-z_.\-/ ]+", "_", str(name)).strip(" .")
    return out[:200] or "value"


def flatten(obj, prefix="", depth=0, out=None):
    if out is None:
        out = {}
    if depth > 3:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(v, f"{prefix}.{k}" if prefix else str(k), depth + 1, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if obj == obj and obj not in (float("inf"), float("-inf")):
            out[clean(prefix)] = float(obj)
    return out


def read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_yaml(p: Path):
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def short_label(summary: dict, manifest: dict) -> str:
    for key in ("tag", "kind", "stage", "run_name"):
        v = (summary or {}).get(key) or (manifest or {}).get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()[:40]
    return "run"


def collect_metrics(path: Path, prefix: str, max_points: int = 150):
    """读取 jsonl 曲线；超过 max_points 行则等距下采样，避免写库爆炸。"""
    rows = []
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
    except Exception:
        return []
    if len(rows) > max_points:
        step = len(rows) / float(max_points)
        rows = [rows[min(int(i * step), len(rows) - 1)] for i in range(max_points)]
    out = []
    for i, row in enumerate(rows):
        s = row.get("global_step") or row.get("step") or row.get("epoch") or i
        try:
            s = int(s)
        except Exception:
            s = i
        for k, v in row.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            if v != v:
                continue
            out.append((clean(f"{prefix}.{k}"), float(v), s))
    return out


def flush(client, run_id, metrics, params, tags):
    if params:
        client.log_batch(run_id, params=params, tags=tags)
        params.clear()
        tags.clear()
    for i in range(0, len(metrics), BATCH):
        chunk = metrics[i:i + BATCH]
        client.log_batch(run_id, metrics=[
            Metric(k, v, timestamp=int(__import__("time").time() * 1000), step=s) for k, v, s in chunk
        ])
    metrics.clear()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--labs", default="", help="只导入指定实验，如 8 或 0,1,2")
    args = parser.parse_args()

    if args.rebuild:
        for p in (DB, Path(str(DB) + "-wal"), Path(str(DB) + "-shm")):
            if p.exists():
                try:
                    p.unlink()
                except Exception as exc:
                    print(f"无法删除 {p}：{exc}\n请先关闭正在运行的 MLflow 再重试。")
                    return 2
        if ART.exists():
            shutil.rmtree(ART, ignore_errors=True)

    client = MlflowClient(tracking_uri=TRACKING_URI)

    exp_ids = {}
    existing = {e.name: e.experiment_id for e in client.search_experiments()}
    for lab in range(10):
        name = f"Lab{lab}"
        if name in existing:
            exp_ids[lab] = existing[name]
        else:
            exp_ids[lab] = client.create_experiment(name, artifact_location=(ART / name).as_uri())

    imported = set()
    for lab in range(10):
        try:
            found = client.search_runs([exp_ids[lab]], max_results=5000)
        except Exception:
            found = []
        for r in found:
            src = r.data.tags.get("source_dir")
            if src:
                imported.add(src)

    labs = [int(x) for x in args.labs.split(",")] if args.labs else list(range(10))
    total = skipped = failed = 0
    for lab in labs:
        lab_dir = RESULTS / f"实验{lab}"
        if not lab_dir.exists():
            continue
        run_dirs = sorted(d for d in lab_dir.rglob("*") if d.is_dir() and RUN_PAT.match(d.name))
        for run_dir in run_dirs:
            rel = run_dir.relative_to(ROOT).as_posix()
            if rel in imported:
                skipped += 1
                continue
            manifest = read_json(run_dir / "manifest.json") or {}
            summary = read_json(run_dir / "summary.json") or {}
            config = read_yaml(run_dir / "config.resolved.yaml") or {}
            label = short_label(summary, manifest)

            try:
                tags = {
                    "lab": f"Lab{lab}",
                    "source_dir": rel,
                    "course_run_id": run_dir.name,
                    "exp_id": str(manifest.get("exp_id") or summary.get("exp_id") or ""),
                    "status": str(summary.get("status") or manifest.get("status") or ""),
                    "label": label,
                }
                profile = manifest.get("profile") or summary.get("profile") or {}
                if isinstance(profile, dict) and profile.get("id"):
                    tags["profile_id"] = str(profile["id"])
                git = manifest.get("git") or summary.get("git") or {}
                if isinstance(git, dict):
                    if git.get("commit"):
                        tags["git_commit"] = str(git["commit"])[:40]
                    if "dirty" in git:
                        tags["git_dirty"] = str(git["dirty"])

                run = client.create_run(
                    exp_ids[lab], run_name=f"{label} · {run_dir.name[-8:]}",
                    tags={k: v for k, v in tags.items() if v},
                )
                run_id = run.info.run_id

                params = []
                for key in ("seed", "base_seed", "num_parameters", "tag", "kind", "stage",
                            "model", "dataset", "target", "schedule", "train_steps", "epochs",
                            "batch_size", "tau", "depth", "width", "mode", "protocol", "fraction"):
                    if key in summary and isinstance(summary[key], (str, int, float, bool)):
                        params.append(Param(clean(f"summary.{key}"), str(summary[key])[:250]))
                for k, v in list(flatten(config).items())[:120]:
                    params.append(Param(clean(f"cfg.{k}"), str(v)[:250]))

                metrics = [(clean(f"summary.{k}"), v, 0) for k, v in list(flatten(summary).items())[:80]]
                if (run_dir / "metrics.jsonl").exists():
                    metrics += collect_metrics(run_dir / "metrics.jsonl", "curve")
                if (run_dir / "train_steps.jsonl").exists():
                    metrics += collect_metrics(run_dir / "train_steps.jsonl", "step")
                ev = read_json(run_dir / "evaluation.json")
                if isinstance(ev, dict):
                    metrics += [(clean(f"eval.{k}"), v, 0) for k, v in flatten(ev).items()]

                flush(client, run_id, metrics, params, [])

                for f in sorted(run_dir.iterdir()):
                    if f.is_file() and f.suffix.lower() in TEXT_SUFFIXES and f.stat().st_size <= MAX_TEXT_BYTES:
                        try:
                            client.log_artifact(run_id, str(f))
                        except Exception:
                            pass
                plots = run_dir / "plots"
                if plots.is_dir():
                    for f in sorted(plots.glob("*.png"))[:MAX_PLOTS]:
                        try:
                            client.log_artifact(run_id, str(f), artifact_path="plots")
                        except Exception:
                            pass

                client.set_terminated(run_id, "FINISHED")
                total += 1
                if args.verbose:
                    print(f"  + {rel}")
                if total % 20 == 0:
                    print(f"  … 已导入 {total} 个", flush=True)
            except Exception as exc:
                failed += 1
                print(f"  ! 失败 {rel}: {exc}")

    print(f"导入完成：新增 {total} 个 run，跳过已导入 {skipped} 个，失败 {failed} 个")
    print(f"跟踪库：{DB}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
