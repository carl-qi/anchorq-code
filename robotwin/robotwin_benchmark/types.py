"""Shared benchmark data types and lightweight runtime protocols."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import numpy as np

CAMERA_NAMES = ("head_camera", "left_camera", "right_camera")
ACTION_DIM = 14


def training_reward(success: bool) -> float:
    """Cost-to-go reward for the critic: -1 per outer decision, 0 on success.

    This is the repository's LIBERO convention
    (``anchorq/envs/libero_pi0_wrapper.py``: ``reward -= 1  # reward is -1, 0``),
    kept so the critic's finite-horizon values and diagnostics are on the LIBERO
    scale.

    The environment reward in ``env_adapter.py`` stays ``float(success)``: it is
    the environment's signal, it is what the evaluator reports, and
    ``episode_return`` in ``episodes.jsonl`` keeps its 0/1 meaning. Only the value
    the critic regresses on uses the cost-to-go form.
    """
    return float(success) - 1.0


def bellman_done(*, success: bool, terminated: bool) -> bool:
    """Mask bootstrapping only on true termination, matching LIBERO."""
    return bool(success or terminated)


@dataclass(frozen=True)
class RobotObservation:
    images: dict[str, np.ndarray]
    state: np.ndarray
    instruction: str


@dataclass(frozen=True)
class EnvironmentStep:
    observation: RobotObservation
    reward: float
    terminated: bool
    truncated: bool
    success: bool
    simulator_steps: int


@dataclass(frozen=True)
class SeedValidation:
    task: str
    seed: int
    episode_index: int
    expert_success: bool
    episode_info: dict[str, Any] | None
    error: str | None = None

    def to_json(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class EpisodeSpec:
    seed: int
    episode_index: int
    inference_seed: int
    episode_info: dict[str, Any] | None = None


@dataclass(frozen=True)
class EpisodeResult:
    protocol: str
    task: str
    split: str
    seed: int
    episode_index: int
    inference_seed: int
    success: bool
    policy_decisions: int
    simulator_steps: int
    step_limit: int
    instruction: str
    elapsed_seconds: float
    recorded_at: str
    status: str = "completed"
    error: str | None = None
    video_path: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {"schema_version": 1, **_jsonable(asdict(self))}


class ChunkPolicy(Protocol):
    action_chunk_size: int
    noise_dim: int

    def reset(self) -> None: ...

    def predict_chunk(
        self,
        observation: RobotObservation,
        noise: np.ndarray | None = None,
    ) -> np.ndarray: ...


class BatchedChunkPolicy(ChunkPolicy, Protocol):
    def predict_chunks(
        self,
        observations: Sequence[RobotObservation],
        noise: np.ndarray | None = None,
    ) -> np.ndarray: ...


class BenchmarkEnvironment(Protocol):
    task_name: str
    step_limit: int

    def reset(
        self,
        seed: int,
        episode_index: int,
        episode_info: dict[str, Any] | None = None,
    ) -> RobotObservation: ...

    def step(self, action: np.ndarray) -> EnvironmentStep: ...

    def close(self, clear_cache: bool = False) -> None: ...


class VectorBenchmarkEnvironment(Protocol):
    num_envs: int

    def reset(
        self,
        *,
        seed: list[int],
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]: ...

    def step(
        self,
        actions: np.ndarray,
    ) -> tuple[
        dict[str, Any],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[str, Any],
    ]: ...

    def call(self, name: str, *args: Any, **kwargs: Any) -> Sequence[Any]: ...

    def close(self) -> None: ...


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
