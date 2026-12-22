from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from robotwin_benchmark.metadata import CHECKPOINT_FILES, checkpoint_files_from_lock
from robotwin_benchmark.policy_adapter import PolicyContractError, verify_checkpoint_files


def _write_checkpoint(path: Path) -> dict[str, dict[str, int | str]]:
    files: dict[str, dict[str, int | str]] = {}
    for index, name in enumerate(CHECKPOINT_FILES):
        content = f"artifact-{index}".encode()
        (path / name).write_bytes(content)
        files[name] = {
            "size": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    return files


def test_checkpoint_artifact_verification(tmp_path: Path) -> None:
    files = _write_checkpoint(tmp_path)
    verify_checkpoint_files(tmp_path, files)

    (tmp_path / "config.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(PolicyContractError, match="size mismatch"):
        verify_checkpoint_files(tmp_path, files)


def test_checkpoint_lock_requires_exact_artifact_set(tmp_path: Path) -> None:
    files = _write_checkpoint(tmp_path)
    files.pop("policy_postprocessor.json")

    with pytest.raises(ValueError, match=r"missing=.*policy_postprocessor.json"):
        checkpoint_files_from_lock({"checkpoint": {"files": files}})
