"""Configuration validation and immutable run provenance."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import socket
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from .config import ConfigurationError, ProtocolConfig
from .task_registry import TaskRegistry

CHECKPOINT_FILES = (
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_preprocessor_step_3_normalizer_processor.safetensors",
    "policy_postprocessor.json",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
)
TOKENIZER_FILE = "paligemma_tokenizer.model"
VISION_ENCODER_FILES = (
    "config.json",
    "model.safetensors",
    "preprocessor_config.json",
)
BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
DISTRIBUTION_NAME = "robotwin-benchmark"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def benchmark_source_sha256() -> str:
    """Hash the benchmark sources and the runtime files that shape the simulator.

    A runtime file that is absent (for example in an install without the
    ``runtime/`` directory) is hashed as missing instead of raising.
    """
    paths = sorted((BENCHMARK_ROOT / "robotwin_benchmark").glob("*.py"))
    paths.extend(
        [
            BENCHMARK_ROOT / "pyproject.toml",
            BENCHMARK_ROOT / "runtime" / "Dockerfile",
            BENCHMARK_ROOT / "runtime" / "apply_upstream_patches.py",
            BENCHMARK_ROOT / "runtime" / "run.sh",
        ]
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(BENCHMARK_ROOT).as_posix().encode())
        digest.update(b"\0")
        digest.update(sha256_file(path).encode() if path.is_file() else b"missing")
        digest.update(b"\0")
    return digest.hexdigest()


def benchmark_version() -> str:
    """Installed distribution version, or the package version when run from source."""
    try:
        return importlib.metadata.version(DISTRIBUTION_NAME)
    except importlib.metadata.PackageNotFoundError:
        from . import __version__

        return __version__


def load_runtime_lock(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    with source.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ConfigurationError(f"Unsupported runtime lock schema in {source}")
    return raw


def checkpoint_files_from_lock(runtime_lock: dict[str, Any]) -> dict[str, dict[str, Any]]:
    checkpoint = runtime_lock.get("checkpoint")
    files = checkpoint.get("files") if isinstance(checkpoint, dict) else None
    if not isinstance(files, dict):
        raise ConfigurationError("runtime lock checkpoint.files must be a mapping")
    if set(files) != set(CHECKPOINT_FILES):
        missing = sorted(set(CHECKPOINT_FILES) - set(files))
        extra = sorted(set(files) - set(CHECKPOINT_FILES))
        raise ConfigurationError(
            f"runtime lock checkpoint files do not match the policy contract; missing={missing}, extra={extra}"
        )
    for name, value in files.items():
        if not isinstance(value, dict):
            raise ConfigurationError(f"runtime lock checkpoint.files.{name} must be a mapping")
        digest = value.get("sha256")
        size = value.get("size")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ConfigurationError(f"runtime lock checkpoint.files.{name}.sha256 must be lowercase SHA-256")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ConfigurationError(f"runtime lock checkpoint.files.{name}.size must be a positive integer")
    return files


def vision_encoder_from_lock(runtime_lock: dict[str, Any]) -> dict[str, Any]:
    vision_encoder = runtime_lock.get("vision_encoder")
    if not isinstance(vision_encoder, dict):
        raise ConfigurationError("runtime lock vision_encoder must be a mapping")
    if vision_encoder.get("repository") != "facebook/dinov2-small":
        raise ConfigurationError(
            "runtime lock vision_encoder.repository must be facebook/dinov2-small"
        )
    revision = vision_encoder.get("revision")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ConfigurationError(
            "runtime lock vision_encoder.revision must be a full git revision"
        )
    files = vision_encoder.get("files")
    if not isinstance(files, dict) or set(files) != set(VISION_ENCODER_FILES):
        raise ConfigurationError(
            "runtime lock vision_encoder.files does not match the DINO artifact contract"
        )
    for name, value in files.items():
        if not isinstance(value, dict):
            raise ConfigurationError(
                f"runtime lock vision_encoder.files.{name} must be a mapping"
            )
        digest = value.get("sha256")
        size = value.get("size")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ConfigurationError(
                f"runtime lock vision_encoder.files.{name}.sha256 must be lowercase SHA-256"
            )
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ConfigurationError(
                f"runtime lock vision_encoder.files.{name}.size must be positive"
            )
    return vision_encoder


def tokenizer_from_lock(runtime_lock: dict[str, Any]) -> dict[str, Any]:
    tokenizer = runtime_lock.get("tokenizer")
    if not isinstance(tokenizer, dict):
        raise ConfigurationError("runtime lock tokenizer must be a mapping")
    source_url = tokenizer.get("source_url")
    if not isinstance(source_url, str) or not source_url.startswith("https://"):
        raise ConfigurationError("runtime lock tokenizer.source_url must be an HTTPS URL")
    metadata = tokenizer.get("file")
    if not isinstance(metadata, dict) or set(metadata) != {"name", "sha256", "size"}:
        raise ConfigurationError("runtime lock tokenizer.file must contain exactly name, sha256, and size")
    if metadata["name"] != TOKENIZER_FILE:
        raise ConfigurationError(f"runtime lock tokenizer file must be named {TOKENIZER_FILE}")
    digest = metadata["sha256"]
    size = metadata["size"]
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ConfigurationError("runtime lock tokenizer.file.sha256 must be lowercase SHA-256")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ConfigurationError("runtime lock tokenizer.file.size must be a positive integer")
    return tokenizer


def validate_static_configuration(
    protocol: ProtocolConfig,
    registry: TaskRegistry,
    runtime_lock: dict[str, Any],
) -> None:
    if registry.robotwin_revision != protocol.revisions.robotwin:
        raise ConfigurationError(
            "Task registry and protocol pin different RoboTwin revisions: "
            f"{registry.robotwin_revision} != {protocol.revisions.robotwin}"
        )
    expected = {
        "robotwin": protocol.revisions.robotwin,
        "lerobot": protocol.revisions.lerobot,
    }
    sources = runtime_lock.get("sources")
    if not isinstance(sources, dict):
        raise ConfigurationError("runtime lock is missing sources")
    for name, revision in expected.items():
        locked = sources.get(name, {}).get("revision")
        if locked != revision:
            raise ConfigurationError(f"runtime lock {name} revision {locked!r} != protocol {revision!r}")
    locked_checkpoint = runtime_lock.get("checkpoint", {}).get("revision")
    if locked_checkpoint != protocol.revisions.checkpoint:
        raise ConfigurationError(
            f"runtime lock checkpoint revision {locked_checkpoint!r} != protocol {protocol.revisions.checkpoint!r}"
        )
    locked_repository = runtime_lock.get("checkpoint", {}).get("repository")
    if locked_repository != protocol.policy.model_id:
        raise ConfigurationError(
            f"runtime lock checkpoint repository {locked_repository!r} != protocol {protocol.policy.model_id!r}"
        )
    checkpoint_files_from_lock(runtime_lock)
    vision_encoder_from_lock(runtime_lock)
    tokenizer_from_lock(runtime_lock)


def git_revision(path: str | Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(Path(path).resolve()), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


def verify_git_revision(path: str | Path, expected: str, label: str) -> None:
    actual = git_revision(path)
    if actual != expected:
        raise ConfigurationError(f"{label} checkout must be {expected}, found {actual or 'no git checkout'} at {path}")


def _package_versions() -> dict[str, str | None]:
    names = (
        "huggingface-hub",
        "imageio",
        "lerobot",
        "mplib",
        "numpy",
        "Pillow",
        "pytorch3d",
        "PyYAML",
        "sapien",
        "sentencepiece",
        "safetensors",
        "torch",
        "transformers",
        "warp-lang",
    )
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _torch_metadata() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"available": False}
    devices = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_memory_bytes": properties.total_memory,
                    "compute_capability": f"{properties.major}.{properties.minor}",
                }
            )
    return {
        "available": True,
        "version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cuda_available": torch.cuda.is_available(),
        "devices": devices,
    }


def collect_run_metadata(
    *,
    protocol: ProtocolConfig,
    registry: TaskRegistry,
    runtime_lock_path: str | Path,
    robotwin_root: str | Path,
    checkpoint_path: str | Path,
    task: str,
    split: str,
    num_episodes: int,
    runtime_seed: int,
    run_seed: int,
    step_limit: int,
    native_task_step_limit: int,
    execution_backend: str = "direct_serial",
    num_envs: int = 1,
) -> dict[str, Any]:
    checkpoint = Path(checkpoint_path).resolve()
    robotwin = Path(robotwin_root).resolve()
    return {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "command": sys.argv,
        "benchmark": {
            "version": benchmark_version(),
            "source_sha256": benchmark_source_sha256(),
            "image_id": os.environ.get("ROBOTWIN_BENCHMARK_IMAGE_ID"),
        },
        "protocol": {
            "name": protocol.name,
            "path": str(protocol.source_path),
            "sha256": sha256_file(protocol.source_path),
            "revisions": {
                "robotwin": protocol.revisions.robotwin,
                "lerobot": protocol.revisions.lerobot,
                "checkpoint": protocol.revisions.checkpoint,
            },
        },
        "task_registry": {
            "path": str(registry.source_path),
            "sha256": sha256_file(registry.source_path),
            "robotwin_revision": registry.robotwin_revision,
        },
        "runtime_lock": {
            "path": str(Path(runtime_lock_path).resolve()),
            "sha256": sha256_file(runtime_lock_path),
        },
        "evaluation": {
            "task": task,
            "split": split,
            "num_episodes": num_episodes,
            "scene_seed_start": protocol.seeds.start,
            "runtime_seed": runtime_seed,
            "run_seed": run_seed,
            "task_config": protocol.simulator.task_config,
            "step_limit": step_limit,
            "native_task_step_limit": native_task_step_limit,
            "robotwin_eval_mode": protocol.simulator.robotwin_eval_mode,
            "instruction_mode": protocol.instructions.mode,
            "seed_mode": protocol.seeds.mode,
            "action_chunk_size": protocol.policy.action_chunk_size,
            "execution_horizon": protocol.policy.execution_horizon,
            "inference_steps": protocol.policy.inference_steps,
            "policy_noise_mode": protocol.policy.noise_mode,
            "cudnn_benchmark": protocol.policy.cudnn_benchmark,
            "allow_tf32": protocol.policy.allow_tf32,
            "execution_backend": execution_backend,
            "num_envs": num_envs,
        },
        "sources": {
            "robotwin_root": str(robotwin),
            "robotwin_git_revision": git_revision(robotwin),
            "checkpoint_path": str(checkpoint),
            "checkpoint_git_revision": git_revision(checkpoint),
            "checkpoint_model_size": (checkpoint / "model.safetensors").stat().st_size,
        },
        "host": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version,
            "python_executable": sys.executable,
            "pid": os.getpid(),
        },
        "packages": _package_versions(),
        "torch": _torch_metadata(),
    }


def _identity(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "benchmark": metadata.get("benchmark"),
        "packages": metadata.get("packages"),
        "protocol": metadata["protocol"],
        "task_registry": metadata["task_registry"],
        "runtime_lock": metadata["runtime_lock"],
        "evaluation": metadata["evaluation"],
        "source_revisions": {
            "robotwin_git_revision": metadata["sources"]["robotwin_git_revision"],
            "checkpoint_git_revision": metadata["sources"]["checkpoint_git_revision"],
            "checkpoint_model_size": metadata["sources"]["checkpoint_model_size"],
        },
    }


def ensure_run_metadata(path: str | Path, metadata: dict[str, Any]) -> None:
    """Create metadata once and reject attempts to resume with a changed identity."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_path = destination.with_suffix(destination.suffix + ".lock")
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if destination.exists():
            existing = json.loads(destination.read_text(encoding="utf-8"))
            if _identity(existing) != _identity(metadata):
                raise ConfigurationError(f"Run metadata mismatch in {destination}; use a new output directory")
            return
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
