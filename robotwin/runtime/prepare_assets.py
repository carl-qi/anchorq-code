#!/usr/bin/env python3
"""Download and verify the exact RoboTwin assets recorded in runtime.lock.yaml."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract(archive: Path, destination: Path) -> None:
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            target = (root / member.filename).resolve()
            if not target.is_relative_to(root):
                raise RuntimeError(f"Unsafe path in {archive.name}: {member.filename}")
        zipped.extractall(root)


def load_lock(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError(f"Unsupported runtime lock: {path}")
    return raw


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args()

    lock = load_lock(args.lock)
    assets_lock = lock["assets"]
    requested = dict(assets_lock["easy"])
    if args.hard:
        requested.update(assets_lock["hard"])

    root = args.robotwin_root.resolve()
    destination = root / "assets"
    destination.mkdir(parents=True, exist_ok=True)
    cache = root / ".asset_downloads"
    cache.mkdir(parents=True, exist_ok=True)
    marker = destination / ".runtime_assets.json"
    expected_marker = {
        "repository": assets_lock["repository"],
        "revision": assets_lock["revision"],
        "hard": args.hard,
        "files": {
            name: {"sha256": metadata["sha256"], "size": metadata["size"]} for name, metadata in requested.items()
        },
    }
    if marker.exists():
        existing = json.loads(marker.read_text(encoding="utf-8"))
        required_dirs = [destination / "embodiments", destination / "objects"]
        if args.hard:
            required_dirs.append(destination / "background_texture")
        if existing == expected_marker and all(path.is_dir() for path in required_dirs):
            print("RoboTwin assets already match runtime lock")
            return 0

    for filename, metadata in requested.items():
        downloaded = Path(
            hf_hub_download(
                repo_id=assets_lock["repository"],
                repo_type="dataset",
                revision=assets_lock["revision"],
                filename=filename,
                local_dir=cache,
            )
        )
        actual_size = downloaded.stat().st_size
        if actual_size != int(metadata["size"]):
            raise RuntimeError(f"{filename} size mismatch: {actual_size} != {metadata['size']}")
        actual_hash = sha256_file(downloaded)
        if actual_hash != metadata["sha256"]:
            raise RuntimeError(f"{filename} sha256 mismatch: {actual_hash} != {metadata['sha256']}")
        print(f"Verified {filename}; extracting")
        safe_extract(downloaded, destination)
        if not args.keep_archives:
            downloaded.unlink()

    temporary = marker.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(expected_marker, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, marker)
    if not args.keep_archives:
        shutil.rmtree(cache, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
