#!/usr/bin/env python3
"""Download and verify OpenPI's public PaliGemma tokenizer artifact."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

import yaml


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path, metadata: dict) -> None:
    actual_size = path.stat().st_size
    if actual_size != int(metadata["size"]):
        raise RuntimeError(f"Tokenizer size mismatch: {actual_size} != {metadata['size']}")
    actual_hash = sha256_file(path)
    if actual_hash != metadata["sha256"]:
        raise RuntimeError(f"Tokenizer sha256 mismatch: {actual_hash} != {metadata['sha256']}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    lock = yaml.safe_load(args.lock.read_text(encoding="utf-8"))
    tokenizer = lock["tokenizer"]
    metadata = tokenizer["file"]
    if args.output.name != metadata["name"]:
        raise RuntimeError(f"Tokenizer output must be named {metadata['name']}")

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file():
        verify(output, metadata)
        print(f"Tokenizer already matches runtime lock: {output}")
        return 0

    temporary = output.with_suffix(output.suffix + ".tmp")
    request = Request(tokenizer["source_url"], headers={"User-Agent": "robotwin-benchmark/0.1"})
    try:
        with urlopen(request) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
            stream.flush()
            os.fsync(stream.fileno())
        verify(temporary, metadata)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Verified PaliGemma tokenizer: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
