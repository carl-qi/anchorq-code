"""Chunk-aware episode evaluation with deterministic, resumable artifacts."""

from __future__ import annotations

import re
import time
import traceback
import warnings
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .types import (
    ACTION_DIM,
    CAMERA_NAMES,
    BatchedChunkPolicy,
    BenchmarkEnvironment,
    ChunkPolicy,
    EpisodeResult,
    EpisodeSpec,
    RobotObservation,
    VectorBenchmarkEnvironment,
)

LEROBOT_NEW_ROLLOUT_OPTION = "lerobot_new_rollout"

# RoboTwin rejects a scene whose objects never settle, raising UnStableError from
# reset. Its own VectorEnv retries seed + 1, but the evaluator runs on gymnasium's
# AsyncVectorEnv, which instead shuts the failing worker down and re-raises. Mirror
# the upstream advance here so one unsettleable scene costs a reseed rather than the
# whole batch of lanes sharing that reset call.
UNSTABLE_RESET_MARKER = "Objects is unstable in seed("
_UNSTABLE_SEED_PATTERN = re.compile(r"Objects is unstable in seed\((\d+)\)")

# RoboTwin's official evaluator advances unstable seeds until one settles. Keep
# a generous finite guard for pathological simulator regressions; eight rounds
# is too small for tasks such as pick_diverse_bottles, where valid object-model
# combinations can be separated by long runs of unstable seeds.
DEFAULT_MAX_UNSTABLE_RESEEDS = 64


def unstable_reset_seeds(error: str | None) -> frozenset[int]:
    """Return the seeds an UnStableError blamed, empty if it is another failure."""
    if not error or UNSTABLE_RESET_MARKER not in error:
        return frozenset()
    return frozenset(int(match) for match in _UNSTABLE_SEED_PATTERN.findall(error))


def _close_vector_env(env: VectorBenchmarkEnvironment) -> None:
    """Best-effort close for an AsyncVectorEnv whose worker pipe may be dead."""
    try:
        env.close()
    except Exception:
        # Reset/step failures can close a worker pipe before Gymnasium drains its
        # pending call. Cleanup must not hide the recorded lane error or prevent
        # the caller from rebuilding the vector environment and retrying.
        pass


class VideoRecorder:
    """Stream RGB frames to disk without retaining a long episode in RAM."""

    def __init__(self, path: Path | None, fps: int = 10):
        self.path = path
        self.fps = fps
        self._writer: Any | None = None

    def __enter__(self) -> VideoRecorder:
        if self.path is not None:
            import imageio.v2 as imageio

            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = imageio.get_writer(
                self.path,
                fps=self.fps,
                codec="libx264",
                quality=7,
                macro_block_size=None,
            )
        return self

    def add(self, frame: np.ndarray) -> None:
        if self._writer is not None:
            self._writer.append_data(np.asarray(frame, dtype=np.uint8))

    def __exit__(self, exc_type, exc_value, traceback_value) -> None:
        if self._writer is not None:
            self._writer.close()


def run_episode(
    *,
    env: BenchmarkEnvironment,
    policy: ChunkPolicy,
    protocol: str,
    task: str,
    split: str,
    seed: int,
    episode_index: int,
    inference_seed: int,
    execution_horizon: int,
    noise_mode: str,
    episode_info: dict[str, Any] | None = None,
    video_path: Path | None = None,
    clear_cache_on_close: bool = False,
) -> EpisodeResult:
    """Run one episode, stopping immediately on success or task truncation."""
    started = time.perf_counter()
    policy_decisions = 0
    simulator_steps = 0
    instruction = ""
    success = False
    finished = False
    status = "completed"
    error = None
    if noise_mode == "explicit_numpy":
        noise_rng = np.random.default_rng(inference_seed)
    elif noise_mode == "policy_rng":
        noise_rng = None
    else:
        raise ValueError(f"Unsupported policy noise mode {noise_mode!r}")

    try:
        policy.reset()
        observation = env.reset(
            seed=seed,
            episode_index=episode_index,
            episode_info=episode_info,
        )
        instruction = observation.instruction

        with VideoRecorder(video_path) as recorder:
            recorder.add(observation.images["head_camera"])
            while simulator_steps < env.step_limit and not finished:
                noise_dim = int(getattr(policy, "noise_dim", 0))
                noise = (
                    noise_rng.standard_normal(
                        (policy.action_chunk_size, noise_dim),
                        dtype=np.float32,
                    )
                    if noise_rng is not None and noise_dim > 0
                    else None
                )
                chunk = np.asarray(
                    policy.predict_chunk(observation, noise=noise),
                    dtype=np.float32,
                )
                if chunk.ndim != 2 or chunk.shape[1] != ACTION_DIM:
                    raise ValueError(f"Policy returned invalid chunk shape {chunk.shape}")
                if len(chunk) < execution_horizon:
                    raise ValueError(f"Policy chunk has {len(chunk)} actions, execution_horizon={execution_horizon}")
                if not np.isfinite(chunk).all():
                    raise ValueError("Policy returned non-finite actions")
                policy_decisions += 1

                remaining = env.step_limit - simulator_steps
                for action in chunk[: min(execution_horizon, remaining)]:
                    previous_steps = simulator_steps
                    transition = env.step(action)
                    observation = transition.observation
                    simulator_steps = transition.simulator_steps
                    if simulator_steps != previous_steps + 1:
                        raise RuntimeError(
                            "RoboTwin simulator step counter must increase by exactly one: "
                            f"{previous_steps} -> {simulator_steps}"
                        )
                    if simulator_steps > env.step_limit:
                        raise RuntimeError(f"Simulator exceeded task limit {env.step_limit}: {simulator_steps}")
                    success = transition.success
                    finished = transition.terminated or transition.truncated
                    recorder.add(observation.images["head_camera"])
                    if finished:
                        break
    except Exception:
        status = "error"
        error = traceback.format_exc()
    finally:
        try:
            env.close(clear_cache=clear_cache_on_close)
        except Exception:
            close_error = traceback.format_exc()
            status = "error"
            error = f"{error or ''}\nEnvironment close failed:\n{close_error}".lstrip()

    return EpisodeResult(
        protocol=protocol,
        task=task,
        split=split,
        seed=seed,
        episode_index=episode_index,
        inference_seed=inference_seed,
        success=success,
        policy_decisions=policy_decisions,
        simulator_steps=simulator_steps,
        step_limit=env.step_limit,
        instruction=instruction,
        elapsed_seconds=time.perf_counter() - started,
        recorded_at=datetime.now(UTC).isoformat(),
        status=status,
        error=error,
        video_path=str(video_path) if video_path is not None else None,
    )


def _unbatch_vector_observation(
    observation: dict[str, Any],
    instructions: Sequence[str],
) -> list[RobotObservation]:
    pixels = observation.get("pixels")
    states = observation.get("agent_pos")
    if not isinstance(pixels, dict) or states is None:
        raise ValueError("Vector observation must contain pixels and agent_pos")

    state_batch = np.asarray(states, dtype=np.float32)
    batch_size = len(instructions)
    if state_batch.shape != (batch_size, ACTION_DIM):
        raise ValueError(
            f"Vector state shape must be ({batch_size}, {ACTION_DIM}), got {state_batch.shape}"
        )

    image_batches: dict[str, np.ndarray] = {}
    for camera_name in CAMERA_NAMES:
        if camera_name not in pixels:
            raise ValueError(f"Vector observation is missing camera {camera_name!r}")
        image_batch = np.asarray(pixels[camera_name])
        if (
            image_batch.ndim != 4
            or image_batch.shape[0] != batch_size
            or image_batch.shape[-1] != 3
        ):
            raise ValueError(
                f"Vector camera {camera_name!r} has invalid shape {image_batch.shape}"
            )
        image_batches[camera_name] = image_batch

    return [
        RobotObservation(
            images={
                camera_name: np.ascontiguousarray(
                    image_batches[camera_name][index],
                    dtype=np.uint8,
                )
                for camera_name in CAMERA_NAMES
            },
            state=np.ascontiguousarray(state_batch[index]),
            instruction=str(instructions[index]),
        )
        for index in range(batch_size)
    ]


def _vector_noise(
    *,
    noise_mode: str,
    noise_rngs: Sequence[np.random.Generator] | None,
    action_chunk_size: int,
    noise_dim: int,
) -> np.ndarray | None:
    if noise_mode == "policy_rng":
        return None
    if noise_mode != "explicit_numpy" or noise_rngs is None:
        raise ValueError(f"Unsupported policy noise mode {noise_mode!r}")
    if noise_dim <= 0:
        return None
    return np.stack(
        [
            rng.standard_normal(
                (action_chunk_size, noise_dim),
                dtype=np.float32,
            )
            for rng in noise_rngs
        ]
    )


def run_vector_batch(
    *,
    env: VectorBenchmarkEnvironment,
    policy: BatchedChunkPolicy,
    specs: Sequence[EpisodeSpec],
    protocol: str,
    task: str,
    split: str,
    step_limit: int,
    execution_horizon: int,
    noise_mode: str,
    timing_callback: Callable[[dict[str, Any]], None] | None = None,
) -> list[EpisodeResult]:
    """Run one fixed-size batch through LeRobot's native vector environment."""
    batch_size = len(specs)
    if batch_size == 0:
        return []
    if env.num_envs != batch_size:
        raise ValueError(
            f"Vector environment has {env.num_envs} lanes for a batch of {batch_size}"
        )

    started = time.perf_counter()
    policy_decisions = np.zeros(batch_size, dtype=np.int64)
    simulator_steps = np.zeros(batch_size, dtype=np.int64)
    success = np.zeros(batch_size, dtype=bool)
    active = np.ones(batch_size, dtype=bool)
    completion_seconds = np.full(batch_size, np.nan, dtype=np.float64)
    instructions = [task.replace("_", " ")] * batch_size
    errors: list[str | None] = [None] * batch_size
    reset_seconds = 0.0
    inference_seconds = 0.0
    simulator_seconds = 0.0
    policy_calls = 0
    vector_step_calls = 0
    reset_error_warnings: list[str] = []
    noise_rngs = (
        [np.random.default_rng(spec.inference_seed) for spec in specs]
        if noise_mode == "explicit_numpy"
        else None
    )

    try:
        policy.reset()
        phase_started = time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")
                try:
                    raw_observation, _ = env.reset(
                        seed=[spec.seed for spec in specs],
                        options={LEROBOT_NEW_ROLLOUT_OPTION: True},
                    )
                except Exception:
                    reset_error_warnings = [
                        str(item.message) for item in caught_warnings
                    ]
                    raise
        finally:
            reset_seconds += time.perf_counter() - phase_started
        try:
            descriptions = list(env.call("task_description"))
            if len(descriptions) == batch_size:
                instructions = [str(value) for value in descriptions]
        except (AttributeError, NotImplementedError):
            pass
        observations = _unbatch_vector_observation(raw_observation, instructions)

        while np.any(active):
            noise = _vector_noise(
                noise_mode=noise_mode,
                noise_rngs=noise_rngs,
                action_chunk_size=policy.action_chunk_size,
                noise_dim=int(getattr(policy, "noise_dim", 0)),
            )
            phase_started = time.perf_counter()
            try:
                chunks = np.asarray(
                    policy.predict_chunks(observations, noise=noise),
                    dtype=np.float32,
                )
            finally:
                inference_seconds += time.perf_counter() - phase_started
                policy_calls += 1
            expected = (batch_size, policy.action_chunk_size, ACTION_DIM)
            if chunks.shape != expected:
                raise ValueError(
                    f"Policy returned invalid chunk batch shape {chunks.shape}; expected {expected}"
                )
            if policy.action_chunk_size < execution_horizon:
                raise ValueError(
                    f"Policy chunk has {policy.action_chunk_size} actions, "
                    f"execution_horizon={execution_horizon}"
                )
            if not np.isfinite(chunks).all():
                raise ValueError("Policy returned non-finite actions")
            policy_decisions[active] += 1

            for action_index in range(execution_horizon):
                stepping = active.copy()
                if not np.any(stepping):
                    break

                actions = chunks[:, action_index].copy()
                actions[~stepping] = 0.0
                phase_started = time.perf_counter()
                try:
                    raw_observation, rewards, terminated, truncated, _ = env.step(actions)
                finally:
                    simulator_seconds += time.perf_counter() - phase_started
                    vector_step_calls += 1
                observations = _unbatch_vector_observation(raw_observation, instructions)
                rewards_array = np.asarray(rewards, dtype=np.float32)
                terminated_array = np.asarray(terminated, dtype=bool)
                truncated_array = np.asarray(truncated, dtype=bool)
                expected_vector = (batch_size,)
                if (
                    rewards_array.shape != expected_vector
                    or terminated_array.shape != expected_vector
                    or truncated_array.shape != expected_vector
                ):
                    raise RuntimeError("Vector environment returned invalid transition shapes")

                simulator_steps[stepping] += 1
                if np.any(simulator_steps > step_limit):
                    raise RuntimeError(f"Vector simulator exceeded task limit {step_limit}")
                success |= stepping & (terminated_array | (rewards_array > 0))
                finished = stepping & (
                    terminated_array
                    | truncated_array
                    | (simulator_steps >= step_limit)
                )
                completion_seconds[finished] = time.perf_counter() - started
                active[finished] = False
    except Exception:
        error = traceback.format_exc()
        if reset_error_warnings:
            error += (
                "\nCaptured reset warnings:\n"
                + "\n".join(reset_error_warnings)
            )
        errors = [error if lane_active else None for lane_active in active]
        completion_seconds[active] = time.perf_counter() - started
        active[:] = False

    recorded_at = datetime.now(UTC).isoformat()
    elapsed = time.perf_counter() - started
    results = [
        EpisodeResult(
            protocol=protocol,
            task=task,
            split=split,
            seed=spec.seed,
            episode_index=spec.episode_index,
            inference_seed=spec.inference_seed,
            success=bool(success[index]),
            policy_decisions=int(policy_decisions[index]),
            simulator_steps=int(simulator_steps[index]),
            step_limit=step_limit,
            instruction=instructions[index],
            elapsed_seconds=(
                float(completion_seconds[index])
                if np.isfinite(completion_seconds[index])
                else elapsed
            ),
            recorded_at=recorded_at,
            status="error" if errors[index] is not None else "completed",
            error=errors[index],
        )
        for index, spec in enumerate(specs)
    ]
    if timing_callback is not None:
        measured_seconds = reset_seconds + inference_seconds + simulator_seconds
        lane_steps = int(simulator_steps.sum())
        timing_callback(
            {
                "event": "vector_batch_timing",
                "task": task,
                "seeds": [spec.seed for spec in specs],
                "num_envs": batch_size,
                "elapsed_seconds": elapsed,
                "reset_seconds": reset_seconds,
                "policy_inference_seconds": inference_seconds,
                "simulator_step_seconds": simulator_seconds,
                "orchestration_seconds": max(0.0, elapsed - measured_seconds),
                "policy_calls": policy_calls,
                "vector_step_calls": vector_step_calls,
                "lane_steps": lane_steps,
                "lane_steps_per_elapsed_second": lane_steps / elapsed if elapsed else 0.0,
            }
        )
    return results


def run_vector_episodes(
    *,
    make_env: Callable[[int], VectorBenchmarkEnvironment],
    policy: BatchedChunkPolicy,
    specs: Sequence[EpisodeSpec],
    num_envs: int,
    protocol: str,
    task: str,
    split: str,
    step_limit: int,
    execution_horizon: int,
    noise_mode: str,
    on_result: Callable[[EpisodeResult], None] | None = None,
    timing_callback: Callable[[dict[str, Any]], None] | None = None,
    max_unstable_reseeds: int = DEFAULT_MAX_UNSTABLE_RESEEDS,
) -> list[EpisodeResult]:
    """Run pending specs, reusing full-size worker processes across batches."""
    if num_envs <= 1:
        raise ValueError("Vector evaluation requires num_envs > 1")

    all_results: list[EpisodeResult] = []
    env: VectorBenchmarkEnvironment | None = None
    env_size = 0
    reserved_seeds = {int(spec.seed) for spec in specs}
    try:
        for start in range(0, len(specs), num_envs):
            batch = list(specs[start : start + num_envs])
            reseeds = 0
            while True:
                if env is None or env_size != len(batch):
                    if env is not None:
                        _close_vector_env(env)
                    env = make_env(len(batch))
                    env_size = len(batch)

                results = run_vector_batch(
                    env=env,
                    policy=policy,
                    specs=batch,
                    protocol=protocol,
                    task=task,
                    split=split,
                    step_limit=step_limit,
                    execution_horizon=execution_horizon,
                    noise_mode=noise_mode,
                    timing_callback=timing_callback,
                )

                # A failed reset leaves gymnasium's AsyncVectorEnv with a closed
                # worker pipe, so the batch can only be retried on a fresh env.
                failed = any(result.status != "completed" for result in results)
                if failed:
                    _close_vector_env(env)
                    env = None
                    env_size = 0

                blamed = frozenset().union(
                    *(unstable_reset_seeds(result.error) for result in results)
                )
                retryable = blamed & {int(spec.seed) for spec in batch}
                if not retryable or reseeds >= max_unstable_reseeds:
                    break

                # Advance only the unsettleable scenes, exactly as RoboTwin's own
                # VectorEnv does, and keep every seed unique across the split so
                # two episodes can never report the same scene.
                cursor = max(reserved_seeds) + 1
                rescheduled: list[EpisodeSpec] = []
                for spec in batch:
                    if int(spec.seed) not in retryable:
                        rescheduled.append(spec)
                        continue
                    reserved_seeds.add(cursor)
                    rescheduled.append(replace(spec, seed=cursor))
                    cursor += 1
                batch = rescheduled
                reseeds += 1

            all_results.extend(results)
            if on_result is not None:
                for result in results:
                    on_result(result)
    finally:
        if env is not None:
            _close_vector_env(env)
    return all_results
