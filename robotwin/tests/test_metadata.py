from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

import robotwin_benchmark
from robotwin_benchmark import metadata as metadata_module
from robotwin_benchmark.config import ConfigurationError
from robotwin_benchmark.metadata import (
    benchmark_source_sha256,
    benchmark_version,
    ensure_run_metadata,
    load_runtime_lock,
    vision_encoder_from_lock,
)


def _metadata(source_sha256: str = "source-a") -> dict:
    return {
        "benchmark": {
            "version": "0.1.0",
            "source_sha256": source_sha256,
            "image_id": "sha256:image-a",
        },
        "packages": {"numpy": "2.0.0"},
        "protocol": {"name": "test", "sha256": "protocol-a"},
        "task_registry": {"sha256": "registry-a"},
        "runtime_lock": {"sha256": "lock-a"},
        "evaluation": {"task": "handover_mic", "split": "reproduction"},
        "sources": {
            "robotwin_git_revision": "robotwin-a",
            "checkpoint_git_revision": "checkpoint-a",
            "checkpoint_model_size": 123,
        },
    }


def test_run_metadata_rejects_benchmark_source_drift(tmp_path: Path) -> None:
    path = tmp_path / "run_metadata.json"
    metadata = _metadata()

    ensure_run_metadata(path, metadata)
    ensure_run_metadata(path, deepcopy(metadata))

    changed = _metadata(source_sha256="source-b")
    with pytest.raises(ConfigurationError, match="metadata mismatch"):
        ensure_run_metadata(path, changed)


def test_benchmark_version_falls_back_to_the_package_version(monkeypatch) -> None:
    def missing(_name):
        raise metadata_module.importlib.metadata.PackageNotFoundError(_name)

    monkeypatch.setattr(metadata_module.importlib.metadata, "version", missing)

    assert benchmark_version() == robotwin_benchmark.__version__


def test_source_hash_tolerates_missing_runtime_files(tmp_path: Path, monkeypatch) -> None:
    package = tmp_path / "robotwin_benchmark"
    package.mkdir()
    (package / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    monkeypatch.setattr(metadata_module, "BENCHMARK_ROOT", tmp_path)

    first = benchmark_source_sha256()
    assert first == benchmark_source_sha256()

    (package / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert benchmark_source_sha256() != first


def test_runtime_lock_pins_exact_dinov2_artifacts() -> None:
    root = Path(__file__).resolve().parents[1]
    vision = vision_encoder_from_lock(
        load_runtime_lock(root / "runtime/runtime.lock.yaml")
    )

    assert vision["repository"] == "facebook/dinov2-small"
    assert vision["revision"] == "ed25f3a31f01632728cabb09d1542f84ab7b0056"
    assert vision["files"]["model.safetensors"] == {
        "sha256": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
        "size": 88249960,
    }
