# -*- coding: utf-8 -*-
"""Download and verify the official RAVDESS speech files from Zenodo.

Only the 24 Audio-Video speech archives and the speech-only WAV archive are
used by Lab 9.  Song archives are deliberately excluded.  The script keeps
the original ZIPs under ``实验数据/数据集/RAVDESS/raw`` and records every
URL, size and MD5 checksum in a small project manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "实验数据/数据集/RAVDESS/raw"
MANIFEST_PATH = PROJECT_ROOT / "实验数据/数据划分/ravdess_raw_manifest.json"
PROGRESS_PATH = PROJECT_ROOT / "实验数据/缓存/lab9_download_progress.json"
API_URL = "https://zenodo.org/api/records/1188976"
RECORD_URL = "https://zenodo.org/record/1188976"
LICENSE = "CC BY-NC-SA 4.0"
USER_AGENT = "Lab9-RAVDESS-downloader/1.0 (project-local academic use)"


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest() -> dict:
    if MANIFEST_PATH.is_file():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {
        "source": RECORD_URL,
        "api": API_URL,
        "doi": "10.5281/zenodo.1188976",
        "license": LICENSE,
        "files": {},
    }


def _save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = MANIFEST_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, MANIFEST_PATH)


def _save_progress(payload: dict) -> None:
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = PROGRESS_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, PROGRESS_PATH)


def fetch_file_list() -> list[dict]:
    request = urllib.request.Request(API_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        record = json.load(response)
    files = []
    for entry in record["files"]:
        checksum = str(entry.get("checksum", ""))
        algorithm, _, digest = checksum.partition(":")
        files.append(
            {
                "key": entry["key"],
                "size": int(entry["size"]),
                "checksum_algorithm": algorithm,
                "checksum": digest,
                "url": entry["links"]["self"],
            }
        )
    return files


def select_files(files: list[dict], actors: list[int] | None, include_audio: bool) -> list[dict]:
    selected = []
    for entry in files:
        key = entry["key"]
        if key.startswith("Video_Speech_Actor_"):
            actor = int(key.removeprefix("Video_Speech_Actor_").removesuffix(".zip"))
            if actors is None or actor in actors:
                selected.append(entry)
        elif include_audio and key == "Audio_Speech_Actors_01-24.zip":
            selected.append(entry)
    selected.sort(key=lambda item: item["key"])
    return selected


def download_with_resume(entry: dict, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = int(entry["size"])
    for attempt in range(1, 6):
        existing = destination.stat().st_size if destination.is_file() else 0
        if existing > expected:
            destination.unlink()
            existing = 0
        if existing == expected:
            return destination
        headers = {"User-Agent": USER_AGENT}
        if existing:
            headers["Range"] = f"bytes={existing}-"
        request = urllib.request.Request(entry["url"], headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                status = getattr(response, "status", 200)
                mode = "ab" if existing and status == 206 else "wb"
                if mode == "wb":
                    existing = 0
                started = time.time()
                downloaded = existing
                last_report = started
                with destination.open(mode) as handle:
                    while True:
                        chunk = response.read(1 << 20)
                        if not chunk:
                            break
                        handle.write(chunk)
                        downloaded += len(chunk)
                        now = time.time()
                        if now - last_report >= 2.0:
                            elapsed = max(now - started, 1e-9)
                            speed = (downloaded - existing) / elapsed
                            eta = (expected - downloaded) / speed if speed > 1 else None
                            _save_progress(
                                {
                                    "current_file": entry["key"],
                                    "downloaded_bytes": downloaded,
                                    "expected_bytes": expected,
                                    "percent": round(100.0 * downloaded / expected, 2),
                                    "speed_bytes_per_sec": round(speed, 1),
                                    "eta_sec": None if eta is None else round(eta, 1),
                                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                }
                            )
                            last_report = now
            if destination.stat().st_size == expected:
                return destination
            raise RuntimeError(
                f"size mismatch for {entry['key']}: {destination.stat().st_size} != {expected}"
            )
        except Exception as error:  # noqa: BLE001 - retry network errors, then report
            print(f"[download] attempt {attempt} failed for {entry['key']}: {error}", flush=True)
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"could not download {entry['key']} after 5 attempts")


def verify(entry: dict, path: Path) -> dict:
    size = path.stat().st_size
    if size != int(entry["size"]):
        raise RuntimeError(f"size mismatch for {entry['key']}: {size} != {entry['size']}")
    algorithm = entry.get("checksum_algorithm", "md5").lower()
    if algorithm != "md5":
        raise RuntimeError(f"unsupported checksum algorithm: {algorithm}")
    digest = _md5(path)
    if digest != entry["checksum"]:
        raise RuntimeError(
            f"checksum mismatch for {entry['key']}: {digest} != {entry['checksum']}"
        )
    return {"size": size, "md5": digest, "verified": True}


def extract_zip(path: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / ".extracted.json"
    digest = _md5(path)
    if marker.is_file():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if previous.get("zip_md5") == digest:
            return destination
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC failure in {path.name}: {bad}")
        archive.extractall(destination)
    marker.write_text(json.dumps({"zip_md5": digest}, indent=2) + "\n", encoding="utf-8")
    return destination


def run(actors: list[int] | None, include_audio: bool) -> dict:
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    files = select_files(fetch_file_list(), actors, include_audio)
    if not files:
        raise SystemExit("no RAVDESS files selected")
    manifest = _load_manifest()
    for index, entry in enumerate(files, start=1):
        print(
            f"[download] {index}/{len(files)} {entry['key']} "
            f"({entry['size'] / 2**20:.1f} MiB)",
            flush=True,
        )
        destination = RAW_ROOT / entry["key"]
        download_with_resume(entry, destination)
        info = verify(entry, destination)
        extracted = extract_zip(destination, RAW_ROOT / entry["key"].removesuffix(".zip"))
        record = dict(entry)
        record.update(info)
        record.update(
            {
                "local_path": str(destination.relative_to(PROJECT_ROOT)),
                "extracted_path": str(extracted.relative_to(PROJECT_ROOT)),
                "downloaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        manifest["files"][entry["key"]] = record
        _save_manifest(manifest)
    _save_progress(
        {
            "current_file": None,
            "status": "completed",
            "files_completed": len(files),
            "files_total": len(files),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official RAVDESS speech archives")
    parser.add_argument("--actors", default="1", help="comma-separated actor ids, or 'all'")
    parser.add_argument("--audio", action="store_true", help="also fetch the speech-only WAV archive")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    actors = None if args.actors.strip().lower() == "all" else [
        int(item) for item in args.actors.split(",") if item.strip()
    ]
    if args.verify_only:
        manifest = _load_manifest()
        for key, record in manifest.get("files", {}).items():
            path = PROJECT_ROOT / record["local_path"]
            verify(record, path)
            print(f"[verify] {key} ok")
        return
    run(actors, args.audio)


if __name__ == "__main__":
    main()
