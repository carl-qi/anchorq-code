"""Adapter for RoboTwin 2.0's native chunked vector environment."""

from __future__ import annotations

import importlib
import os
import random
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .env_adapter import RoboTwinRuntimeError, _read_yaml
from .types import ACTION_DIM, CAMERA_NAMES, RobotObservation

NATIVE_VECTOR_BACKEND = "robotwin_native"
SERIAL_BACKEND = "serial"
VECTOR_BACKENDS = (SERIAL_BACKEND, NATIVE_VECTOR_BACKEND)

_NATIVE_CAMERA_KEYS = {
    "head_camera": "full_image",
    "left_camera": "left_wrist_image",
    "right_camera": "right_wrist_image",
}


@dataclass(frozen=True)
class NativeVectorStep:
    observations: list[RobotObservation]
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    success: np.ndarray
    simulator_steps: np.ndarray | None = None


@contextmanager
def _preserve_process_rng_state() -> Iterator[None]:
    """Keep thread-based simulator calls from mutating learner RNG streams."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_module = None
    torch_state = None
    cuda_states = None
    try:
        import torch

        torch_module = torch
        torch_state = torch.get_rng_state()
        if torch.cuda.is_initialized():
            cuda_states = torch.cuda.get_rng_state_all()
    except ImportError:
        pass
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        if torch_module is not None and torch_state is not None:
            torch_module.set_rng_state(torch_state)
            if cuda_states is not None:
                torch_module.cuda.set_rng_state_all(cuda_states)


def resolve_lane_simulator_steps(
    transition: NativeVectorStep,
    lane_index: int,
    *,
    previous_steps: int,
    execution_horizon: int,
    step_limit: int,
) -> int:
    """Resolve a lane's cumulative low-level step count after one chunk."""
    if transition.simulator_steps is not None:
        value = int(np.asarray(transition.simulator_steps).reshape(-1)[lane_index])
        if value < previous_steps:
            raise RoboTwinRuntimeError(
                "Native vector simulator step counter moved backwards: "
                f"{previous_steps} -> {value}"
            )
        return min(value, step_limit)
    return min(previous_steps + execution_horizon, step_limit)


@contextmanager
def _working_directory(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def load_native_vector_class(robotwin_root: str | Path) -> type:
    root = str(Path(robotwin_root).resolve())
    os.environ["ASSETS_PATH"] = root
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        module = importlib.import_module("robotwin.envs.vector_env")
    except ImportError as exc:
        raise RoboTwinRuntimeError(
            "RoboTwin's native vector environment is unavailable. "
            "Use the pinned benchmark runtime."
        ) from exc
    vector_class = getattr(module, "VectorEnv", None)
    if vector_class is None:
        raise RoboTwinRuntimeError(
            "Pinned RoboTwin does not expose robotwin.envs.vector_env.VectorEnv"
        )
    return vector_class


def load_native_vector_config(
    *,
    robotwin_root: str | Path,
    task_name: str,
    task_config: str,
    step_limit: int,
    robotwin_eval_mode: bool,
    scratch_dir: str | Path,
) -> dict[str, Any]:
    root = Path(robotwin_root).resolve()
    args = deepcopy(_read_yaml(root / "task_config" / f"{task_config}.yml"))
    output = Path(scratch_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    args.update(
        task_name=task_name,
        task_config=task_config,
        step_lim=int(step_limit),
        eval_mode=bool(robotwin_eval_mode),
        save_path=str(output),
        collect_data=False,
        save_data=False,
        eval_video_log=False,
        render_freq=0,
    )
    return args


def _lane_scalars(values: Any, *, lanes: int, dtype: Any, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.size != lanes:
        raise RoboTwinRuntimeError(
            f"Native vector {name} has {array.size} values for {lanes} lanes"
        )
    return np.ascontiguousarray(array.reshape(lanes).astype(dtype, copy=False))


def _convert_observation(raw: Any, *, instruction: str) -> RobotObservation:
    if not isinstance(raw, dict):
        raise RoboTwinRuntimeError(
            f"Native vector observation must be a mapping, got {type(raw).__name__}"
        )
    images: dict[str, np.ndarray] = {}
    for camera_name in CAMERA_NAMES:
        source_key = _NATIVE_CAMERA_KEYS[camera_name]
        image = raw.get(source_key)
        if image is None:
            raise RoboTwinRuntimeError(
                f"Native vector observation is missing camera {source_key!r}"
            )
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[-1] < 3:
            raise RoboTwinRuntimeError(
                f"Native vector camera {source_key!r} has invalid shape {array.shape}"
            )
        images[camera_name] = np.ascontiguousarray(array[..., :3], dtype=np.uint8)

    state = np.asarray(raw.get("state"), dtype=np.float32).reshape(-1)
    if state.shape != (ACTION_DIM,):
        raise RoboTwinRuntimeError(
            f"Native vector state must have shape ({ACTION_DIM},), got {state.shape}"
        )
    if not np.isfinite(state).all():
        raise RoboTwinRuntimeError("Native vector environment returned non-finite state")
    return RobotObservation(
        images=images,
        state=np.ascontiguousarray(state),
        instruction=instruction,
    )


class RoboTwinNativeVectorEnvironment:
    """Thin contract around RoboTwin's upstream chunk-level ``VectorEnv``.

    The upstream implementation owns one SAPIEN task per lane, executes
    ``(H, 14)`` chunks through ``gen_sparse_reward_data``, and parallelizes
    lanes with its thread pool. This adapter only normalizes observations,
    seeds, terminal flags, and cleanup for the benchmark runner.
    """

    def __init__(
        self,
        *,
        robotwin_root: str | Path,
        task_name: str,
        task_config: str,
        step_limit: int,
        robotwin_eval_mode: bool,
        num_envs: int,
        initial_seeds: Sequence[int],
        instruction: str,
        instruction_type: str,
        scratch_dir: str | Path,
        vector_env_factory: Callable[..., Any] | None = None,
    ):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        if len(initial_seeds) != num_envs:
            raise ValueError(
                f"Expected {num_envs} initial seeds, got {len(initial_seeds)}"
            )

        self.robotwin_root = Path(robotwin_root).resolve()
        self.task_name = task_name
        self.task_config = task_config
        self.step_limit = int(step_limit)
        self.robotwin_eval_mode = bool(robotwin_eval_mode)
        self.num_envs = int(num_envs)
        self.instruction = str(instruction)
        self._lane_seeds: list[int | None] = [None] * self.num_envs
        self._used_episode_seeds: set[int] = set()
        self._next_seed_hint = max(int(seed) for seed in initial_seeds) + 1
        os.environ["ASSETS_PATH"] = str(self.robotwin_root)
        task_args = load_native_vector_config(
            robotwin_root=self.robotwin_root,
            task_name=task_name,
            task_config=task_config,
            step_limit=step_limit,
            robotwin_eval_mode=self.robotwin_eval_mode,
            scratch_dir=scratch_dir,
        )
        factory = vector_env_factory or load_native_vector_class(self.robotwin_root)
        with (
            _working_directory(self.robotwin_root),
            _preserve_process_rng_state(),
        ):
            self._env = factory(
                task_config=task_args,
                n_envs=self.num_envs,
                env_seeds=[int(seed) for seed in initial_seeds],
                instruction_type=instruction_type,
            )
        self._restore_protocol_configuration()
        # Native VectorEnv normally regenerates an official description from
        # cached episode metadata on every reset. This training protocol uses
        # the checkpoint's task-name prompt, so pin it before the first reset.
        for sub_env in getattr(self._env, "envs", ()):
            sub_env.create_instruction = lambda prompt=self.instruction: prompt
        self._has_reset = False

    def _restore_protocol_configuration(self) -> None:
        """Undo upstream VectorEnv's hard-coded ``eval_mode=True`` override."""
        args = getattr(self._env, "args", None)
        if not isinstance(args, dict):
            raise RoboTwinRuntimeError(
                "Native VectorEnv does not expose its runtime argument mapping"
            )
        args["eval_mode"] = self.robotwin_eval_mode
        args["step_lim"] = self.step_limit
        for sub_env in getattr(self._env, "envs", ()):
            sub_args = getattr(sub_env, "args", None)
            if not isinstance(sub_args, dict):
                raise RoboTwinRuntimeError(
                    "Native SubEnv does not expose its runtime argument mapping"
                )
            sub_args["eval_mode"] = self.robotwin_eval_mode
            sub_args["step_lim"] = self.step_limit

    def _validate_reset_contract(
        self,
        lane_indices: Sequence[int],
        expected_seeds: Sequence[int],
    ) -> dict[int, int]:
        indices = [int(index) for index in lane_indices]
        seeds = [int(seed) for seed in expected_seeds]
        if len(indices) != len(seeds):
            raise ValueError("lane_indices and expected_seeds must have the same length")
        sub_envs = getattr(self._env, "envs", None)
        if sub_envs is None or len(sub_envs) != self.num_envs:
            raise RoboTwinRuntimeError(
                "Native VectorEnv does not expose one SubEnv per benchmark lane"
            )
        resolved: dict[int, int] = {}
        for lane_index, expected_seed in zip(indices, seeds, strict=True):
            task = getattr(sub_envs[int(lane_index)], "task", None)
            if task is None:
                raise RoboTwinRuntimeError(
                    f"Native lane {lane_index} has no task after reset"
                )
            actual_seed = getattr(task, "ep_num", None)
            if actual_seed is None or int(actual_seed) < expected_seed:
                raise RoboTwinRuntimeError(
                    "Native lane "
                    f"{lane_index} reset with seed={actual_seed!r}; "
                    f"expected seed >= {expected_seed}"
                )
            resolved[lane_index] = int(actual_seed)
            actual_eval_mode = getattr(task, "eval_mode", None)
            if (
                actual_eval_mode is None
                or bool(actual_eval_mode) != self.robotwin_eval_mode
            ):
                raise RoboTwinRuntimeError(
                    "Native lane "
                    f"{lane_index} reset with eval_mode={actual_eval_mode!r}; "
                    f"expected {self.robotwin_eval_mode}"
                )
            actual_step_limit = getattr(task, "step_lim", None)
            if actual_step_limit is None or int(actual_step_limit) != self.step_limit:
                raise RoboTwinRuntimeError(
                    "Native lane "
                    f"{lane_index} reset with step_lim={actual_step_limit!r}; "
                    f"expected {self.step_limit}"
                )
            action_count = getattr(task, "take_action_cnt", None)
            if action_count is None or int(action_count) != 0:
                raise RoboTwinRuntimeError(
                    "Native lane "
                    f"{lane_index} action counter is {action_count!r} after reset; "
                    "expected 0"
                )
        return resolved

    def _record_resolved_seeds(
        self,
        lane_indices: Sequence[int],
        requested_seeds: Sequence[int],
    ) -> None:
        """Accept upstream unstable-seed advances without reusing a scene.

        RoboTwin retries ``seed + 1`` when object placement is unstable but
        does not expose the resolved seed through ``VectorEnv.reset``. Read it
        from each task, then repair collisions deterministically. This keeps
        every episode on a unique stable seed and lets callers record the
        scene that was actually executed.
        """

        pending_indices = [int(index) for index in lane_indices]
        pending_seeds = [int(seed) for seed in requested_seeds]
        resolved: dict[int, int] = {}
        reserved = set(self._used_episode_seeds)
        max_attempts = max(8, self.num_envs * 2)

        for _ in range(max_attempts):
            observed = self._validate_reset_contract(
                pending_indices,
                pending_seeds,
            )
            collisions: list[int] = []
            for lane_index in pending_indices:
                actual_seed = observed[lane_index]
                if actual_seed in reserved:
                    collisions.append(lane_index)
                    continue
                resolved[lane_index] = actual_seed
                reserved.add(actual_seed)

            if not collisions:
                break

            cursor = max(
                self._next_seed_hint,
                max(reserved, default=-1) + 1,
                max(observed.values(), default=-1) + 1,
            )
            repair_seeds: list[int] = []
            for _lane_index in collisions:
                while cursor in reserved:
                    cursor += 1
                repair_seeds.append(cursor)
                cursor += 1
            self._next_seed_hint = cursor
            self._env.reset(
                env_idx=collisions,
                env_seeds=repair_seeds,
            )
            pending_indices = collisions
            pending_seeds = repair_seeds
        else:
            raise RoboTwinRuntimeError(
                "Native vector environment could not resolve unique stable "
                f"seeds for lanes {pending_indices}"
            )

        for lane_index, actual_seed in resolved.items():
            self._lane_seeds[lane_index] = actual_seed
        self._used_episode_seeds.update(resolved.values())
        if resolved:
            self._next_seed_hint = max(
                self._next_seed_hint,
                max(resolved.values()) + 1,
            )

    @property
    def lane_seeds(self) -> tuple[int, ...]:
        if any(seed is None for seed in self._lane_seeds):
            raise RoboTwinRuntimeError(
                "Native vector environment has unresolved lane seeds; call "
                "reset_all() first"
            )
        return tuple(int(seed) for seed in self._lane_seeds)

    def _all_observations(self) -> list[RobotObservation]:
        with _working_directory(self.robotwin_root):
            raw_observations = self._env.get_obs()
        if len(raw_observations) != self.num_envs:
            raise RoboTwinRuntimeError(
                "Native vector environment returned "
                f"{len(raw_observations)} observations for {self.num_envs} lanes"
            )
        return [
            _convert_observation(raw, instruction=self.instruction)
            for raw in raw_observations
        ]

    def reset_all(self, seeds: Sequence[int]) -> list[RobotObservation]:
        if len(seeds) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} reset seeds, got {len(seeds)}")
        with (
            _working_directory(self.robotwin_root),
            _preserve_process_rng_state(),
        ):
            self._restore_protocol_configuration()
            self._env.reset(env_seeds=[int(seed) for seed in seeds])
            self._record_resolved_seeds(range(self.num_envs), seeds)
        observations = self._all_observations()
        self._has_reset = True
        return observations

    def reset_lanes(
        self,
        lane_indices: Sequence[int],
        seeds: Sequence[int],
    ) -> dict[int, RobotObservation]:
        indices = [int(index) for index in lane_indices]
        if len(indices) != len(seeds):
            raise ValueError("lane_indices and seeds must have the same length")
        if not indices:
            return {}
        if not self._has_reset:
            raise RoboTwinRuntimeError(
                "Native vector lanes cannot be reset before reset_all()"
            )
        if len(set(indices)) != len(indices):
            raise ValueError("lane_indices must be unique")
        if min(indices) < 0 or max(indices) >= self.num_envs:
            raise IndexError("lane index is outside the vector environment")
        with (
            _working_directory(self.robotwin_root),
            _preserve_process_rng_state(),
        ):
            self._restore_protocol_configuration()
            self._env.reset(
                env_idx=indices,
                env_seeds=[int(seed) for seed in seeds],
            )
            self._record_resolved_seeds(indices, seeds)
            sub_envs = getattr(self._env, "envs", None)
            if sub_envs is None:
                raw_observations = self._env.get_obs()
                selected = {index: raw_observations[index] for index in indices}
            else:
                selected = {
                    index: sub_envs[index].get_obs()
                    for index in indices
                }
        return {
            index: _convert_observation(raw, instruction=self.instruction)
            for index, raw in selected.items()
        }

    def step(self, action_chunks: np.ndarray) -> NativeVectorStep:
        chunks = np.asarray(action_chunks, dtype=np.float32)
        if chunks.ndim != 3:
            raise ValueError(
                f"action_chunks must have shape (N, H, {ACTION_DIM}), got {chunks.shape}"
            )
        if chunks.shape[0] != self.num_envs or chunks.shape[2] != ACTION_DIM:
            raise ValueError(
                f"action_chunks must have shape ({self.num_envs}, H, {ACTION_DIM}), "
                f"got {chunks.shape}"
            )
        if chunks.shape[1] <= 0:
            raise ValueError("action_chunks must contain at least one action")
        if not np.isfinite(chunks).all():
            raise ValueError("action_chunks contain non-finite values")
        if not self._has_reset:
            raise RoboTwinRuntimeError(
                "Native vector environment must complete reset_all() before step()"
            )

        with (
            _working_directory(self.robotwin_root),
            _preserve_process_rng_state(),
        ):
            raw_observations, rewards, terminated, truncated, infos = self._env.step(
                np.ascontiguousarray(chunks)
            )
        if len(raw_observations) != self.num_envs:
            raise RoboTwinRuntimeError(
                "Native vector environment returned "
                f"{len(raw_observations)} observations for {self.num_envs} lanes"
            )
        observations = [
            _convert_observation(raw, instruction=self.instruction)
            for raw in raw_observations
        ]
        reward_array = _lane_scalars(
            rewards,
            lanes=self.num_envs,
            dtype=np.float32,
            name="rewards",
        )
        terminated_array = _lane_scalars(
            terminated,
            lanes=self.num_envs,
            dtype=bool,
            name="terminated",
        )
        truncated_array = _lane_scalars(
            truncated,
            lanes=self.num_envs,
            dtype=bool,
            name="truncated",
        )
        info_success = np.zeros(self.num_envs, dtype=bool)
        if isinstance(infos, Sequence) and len(infos) == self.num_envs:
            for lane, info in enumerate(infos):
                if isinstance(info, dict):
                    info_success[lane] = bool(
                        info.get("success", info.get("is_success", False))
                    )
        success = terminated_array | (reward_array > 0.0) | info_success
        simulator_steps = None
        sub_envs = getattr(self._env, "envs", None)
        if sub_envs is not None:
            lane_steps = [
                getattr(
                    getattr(sub_env, "task", None),
                    "take_action_cnt",
                    None,
                )
                for sub_env in sub_envs
            ]
            if all(step is not None for step in lane_steps):
                simulator_steps = np.ascontiguousarray(
                    np.asarray(lane_steps, dtype=np.int64).reshape(self.num_envs)
                )
        return NativeVectorStep(
            observations=observations,
            rewards=reward_array,
            terminated=terminated_array,
            truncated=truncated_array,
            success=np.ascontiguousarray(success),
            simulator_steps=simulator_steps,
        )

    def close(self, *, clear_cache: bool = True) -> None:
        env = getattr(self, "_env", None)
        if env is None:
            return
        self._env = None
        self._has_reset = False
        with _working_directory(self.robotwin_root):
            try:
                env.close(clear_cache=clear_cache)
            finally:
                executor = getattr(env, "env_thread_pool", None)
                if executor is not None:
                    executor.shutdown(wait=True, cancel_futures=True)
