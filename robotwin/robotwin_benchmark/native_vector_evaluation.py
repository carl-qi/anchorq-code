"""Native RoboTwin vector evaluation for benchmark RL policies."""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .evaluator import VideoRecorder
from .native_vector_env import (
    RoboTwinNativeVectorEnvironment,
    resolve_lane_simulator_steps,
)
from .types import ACTION_DIM, RobotObservation


@dataclass
class _EvaluationLane:
    lane: int
    episode_index: int | None
    environment_seed: int
    observation: RobotObservation
    simulator_steps: int
    policy_decisions: int
    episode_return: float
    started_at: float
    rng: np.random.Generator
    video_path: Path | None = None
    recorder: VideoRecorder | None = None


def _stack_tensor_observations(
    observations: Sequence[dict[str, np.ndarray]],
    device: Any,
) -> dict[str, Any]:
    import torch

    if not observations:
        raise ValueError("At least one evaluation observation is required")
    keys = tuple(observations[0])
    if any(tuple(observation) != keys for observation in observations[1:]):
        raise ValueError("All evaluation observations must have identical keys")
    return {
        key: torch.as_tensor(
            np.stack([observation[key] for observation in observations]),
            device=device,
        )
        for key in keys
    }


def _video_path(
    *,
    config: Any,
    video_dir: str | Path | None,
    evaluation_round: int,
    episode_index: int,
) -> Path | None:
    if (
        not config.evaluation.record_video
        or episode_index >= config.evaluation.video_episodes
    ):
        return None
    if video_dir is None:
        raise ValueError("Vector evaluation video recording requires video_dir")
    return (
        Path(video_dir)
        / f"round_{evaluation_round:04d}"
        / f"episode_{episode_index:03d}.mp4"
    )


def _start_lane(
    *,
    lane_index: int,
    episode_index: int,
    environment_seed: int,
    observation: RobotObservation,
    config: Any,
    video_dir: str | Path | None,
    evaluation_round: int,
) -> _EvaluationLane:
    video_path = _video_path(
        config=config,
        video_dir=video_dir,
        evaluation_round=evaluation_round,
        episode_index=episode_index,
    )
    recorder = None
    if video_path is not None:
        recorder = VideoRecorder(video_path, fps=config.evaluation.video_fps)
        recorder.__enter__()
        recorder.add(observation.images["head_camera"])
    return _EvaluationLane(
        lane=lane_index,
        episode_index=episode_index,
        environment_seed=environment_seed,
        observation=observation,
        simulator_steps=0,
        policy_decisions=0,
        episode_return=0.0,
        started_at=time.perf_counter(),
        rng=np.random.default_rng(environment_seed),
        video_path=video_path,
        recorder=recorder,
    )


def _close_recorder(lane: _EvaluationLane) -> None:
    recorder = lane.recorder
    if recorder is None:
        return
    lane.recorder = None
    recorder.__exit__(None, None, None)


def _hold_chunks(
    lanes: Sequence[_EvaluationLane],
    execution_horizon: int,
) -> np.ndarray:
    return np.stack(
        [
            np.broadcast_to(
                np.asarray(lane.observation.state, dtype=np.float32),
                (execution_horizon, ACTION_DIM),
            )
            for lane in lanes
        ]
    ).copy()


def _aggregate_metrics(
    episode_records: Sequence[dict[str, Any]],
) -> dict[str, float | int]:
    rewards = [float(record["return"]) for record in episode_records]
    successes = [bool(record["success"]) for record in episode_records]
    policy_decisions = [
        int(record["policy_decisions"]) for record in episode_records
    ]
    return {
        "avg_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "min_reward": float(np.min(rewards)),
        "max_reward": float(np.max(rewards)),
        "avg_steps": float(np.mean(policy_decisions)),
        "success_rate": float(np.mean(successes)),
        "num_eval_episodes": len(episode_records),
    }


def _run_native_vector_evaluation(
    *,
    config: Any,
    protocol: Any,
    task_spec: Any,
    robotwin_root: str | Path,
    policy: Any,
    evaluation_round: int,
    video_dir: str | Path | None,
    action_builder: Callable[
        [Sequence[_EvaluationLane]],
        tuple[np.ndarray, dict[str, float]],
    ],
    vector_environment_factory: Callable[..., Any] | None = None,
    # Candidate-Q may run a shorter horizon than the frozen eval protocol; DSRL
    # passes None and keeps the protocol's 50. In-training eval must use the same
    # horizon the rollouts used, or eval and training measure different policies.
    execution_horizon_override: int | None = None,
    episode_sink: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[
    dict[str, float | int],
    list[dict[str, Any]],
    dict[str, float | int],
]:
    num_episodes = int(config.evaluation.num_episodes)
    if num_episodes <= 0:
        raise ValueError("Vector evaluation requires at least one episode")
    num_envs = min(int(config.rollout.num_envs), num_episodes)
    if num_envs <= 0:
        raise ValueError("Vector evaluation requires at least one environment")

    step_limit = protocol.simulator.resolve_step_limit(task_spec.step_limit)
    execution_horizon = (
        int(execution_horizon_override)
        if execution_horizon_override is not None
        else int(protocol.policy.execution_horizon)
    )
    initial_episode_indices = list(range(num_envs))
    initial_seeds = [
        config.evaluation.environment_seed_start + episode_index
        for episode_index in initial_episode_indices
    ]
    environment_factory = (
        vector_environment_factory or RoboTwinNativeVectorEnvironment
    )

    episode_records: list[dict[str, Any]] = []
    phase_totals: dict[str, float] = {}
    policy_decisions = 0
    vector_step_calls = 0
    simulator_seconds = 0.0
    reset_seconds = 0.0
    evaluation_started = time.perf_counter()
    env = None
    lanes: list[_EvaluationLane] = []

    policy.reset()
    try:
        with tempfile.TemporaryDirectory(
            prefix=f"robotwin-eval-{evaluation_round:04d}-"
        ) as scratch_dir:
            env = environment_factory(
                robotwin_root=robotwin_root,
                task_name=task_spec.name,
                task_config=protocol.simulator.task_config,
                step_limit=step_limit,
                robotwin_eval_mode=protocol.simulator.robotwin_eval_mode,
                num_envs=num_envs,
                initial_seeds=initial_seeds,
                instruction=task_spec.name.replace("_", " "),
                instruction_type=protocol.instructions.instruction_type,
                scratch_dir=scratch_dir,
            )
            reset_started = time.perf_counter()
            initial_observations = env.reset_all(initial_seeds)
            resolved_initial_seeds = env.lane_seeds
            reset_seconds += time.perf_counter() - reset_started
            lanes = [
                _start_lane(
                    lane_index=lane_index,
                    episode_index=episode_index,
                    environment_seed=resolved_initial_seeds[lane_index],
                    observation=initial_observations[lane_index],
                    config=config,
                    video_dir=video_dir,
                    evaluation_round=evaluation_round,
                )
                for lane_index, episode_index in enumerate(
                    initial_episode_indices
                )
            ]
            next_episode_index = num_envs

            while len(episode_records) < num_episodes:
                active_indices = [
                    lane_index
                    for lane_index, lane in enumerate(lanes)
                    if lane.episode_index is not None
                ]
                if not active_indices:
                    raise RuntimeError(
                        "Vector evaluation has no active episodes before completion"
                    )
                active_lanes = [lanes[index] for index in active_indices]
                active_chunks, phase_times = action_builder(active_lanes)
                chunks = np.asarray(active_chunks, dtype=np.float32)
                expected_prefix = (len(active_lanes), execution_horizon)
                if (
                    chunks.ndim != 3
                    or chunks.shape[:2] != expected_prefix
                    or chunks.shape[2] != ACTION_DIM
                ):
                    raise ValueError(
                        "Vector evaluation action builder returned shape "
                        f"{chunks.shape}, expected "
                        f"({len(active_lanes)}, {execution_horizon}, {ACTION_DIM})"
                    )
                if not np.isfinite(chunks).all():
                    raise ValueError(
                        "Vector evaluation action chunks contain non-finite values"
                    )
                for key, value in phase_times.items():
                    phase_totals[key] = phase_totals.get(key, 0.0) + float(value)

                all_chunks = _hold_chunks(lanes, execution_horizon)
                all_chunks[active_indices] = chunks
                simulator_started = time.perf_counter()
                transition = env.step(all_chunks)
                simulator_seconds += time.perf_counter() - simulator_started
                vector_step_calls += 1

                finished_indices: list[int] = []
                finished_success: dict[int, bool] = {}
                for lane_index in active_indices:
                    lane = lanes[lane_index]
                    lane.policy_decisions += 1
                    policy_decisions += 1
                    lane.simulator_steps = resolve_lane_simulator_steps(
                        transition,
                        lane_index,
                        previous_steps=lane.simulator_steps,
                        execution_horizon=execution_horizon,
                        step_limit=step_limit,
                    )
                    lane.observation = transition.observations[lane_index]
                    success = bool(transition.success[lane_index])
                    lane.episode_return += float(success)
                    if lane.recorder is not None:
                        # RoboTwin's native chunk API exposes the observation at
                        # the end of each action chunk, not every low-level frame.
                        lane.recorder.add(
                            lane.observation.images["head_camera"]
                        )
                    finished = bool(
                        success
                        or transition.terminated[lane_index]
                        or transition.truncated[lane_index]
                        or lane.simulator_steps >= step_limit
                    )
                    if finished:
                        finished_indices.append(lane_index)
                        finished_success[lane_index] = success

                for lane_index in finished_indices:
                    lane = lanes[lane_index]
                    _close_recorder(lane)
                    if lane.episode_index is None:
                        raise RuntimeError("Finished evaluation lane is inactive")
                    episode_records.append(
                        {
                            "evaluation_round": evaluation_round,
                            "episode_index": lane.episode_index,
                            "environment_seed": lane.environment_seed,
                            "success": finished_success[lane_index],
                            "return": lane.episode_return,
                            "policy_decisions": lane.policy_decisions,
                            "simulator_steps": lane.simulator_steps,
                            "elapsed_seconds": (
                                time.perf_counter() - lane.started_at
                            ),
                            "video_path": (
                                str(lane.video_path)
                                if lane.video_path is not None
                                else None
                            ),
                        }
                    )
                    if episode_sink is not None:
                        episode_sink(dict(episode_records[-1]))
                    lane.episode_index = None

                if len(episode_records) >= num_episodes:
                    break
                if not finished_indices:
                    continue

                reset_indices: list[int] = []
                reset_seeds: list[int] = []
                replacement_episode_indices: dict[int, int | None] = {}
                for lane_index in finished_indices:
                    reset_indices.append(lane_index)
                    if next_episode_index < num_episodes:
                        replacement_episode_indices[lane_index] = (
                            next_episode_index
                        )
                        reset_seeds.append(
                            config.evaluation.environment_seed_start
                            + next_episode_index
                        )
                        next_episode_index += 1
                    else:
                        replacement_episode_indices[lane_index] = None
                        reset_seeds.append(
                            config.evaluation.environment_seed_start
                            + num_episodes
                            + lane_index
                        )

                reset_started = time.perf_counter()
                replacements = env.reset_lanes(reset_indices, reset_seeds)
                resolved_lane_seeds = env.lane_seeds
                reset_seconds += time.perf_counter() - reset_started
                for lane_index in reset_indices:
                    environment_seed = resolved_lane_seeds[lane_index]
                    episode_index = replacement_episode_indices[lane_index]
                    observation = replacements[lane_index]
                    if episode_index is None:
                        lanes[lane_index] = _EvaluationLane(
                            lane=lane_index,
                            episode_index=None,
                            environment_seed=environment_seed,
                            observation=observation,
                            simulator_steps=0,
                            policy_decisions=0,
                            episode_return=0.0,
                            started_at=time.perf_counter(),
                            rng=np.random.default_rng(environment_seed),
                        )
                    else:
                        lanes[lane_index] = _start_lane(
                            lane_index=lane_index,
                            episode_index=episode_index,
                            environment_seed=environment_seed,
                            observation=observation,
                            config=config,
                            video_dir=video_dir,
                            evaluation_round=evaluation_round,
                        )
    finally:
        for lane in lanes:
            _close_recorder(lane)
        if env is not None:
            env.close(clear_cache=True)
        policy.reset()

    episode_records.sort(key=lambda record: int(record["episode_index"]))
    if len(episode_records) != num_episodes:
        raise RuntimeError(
            f"Vector evaluation completed {len(episode_records)} episodes, "
            f"expected {num_episodes}"
        )
    elapsed_seconds = time.perf_counter() - evaluation_started
    timing: dict[str, float | int] = {
        "evaluation_round": evaluation_round,
        "elapsed_seconds": elapsed_seconds,
        "reset_seconds": reset_seconds,
        "simulator_seconds": simulator_seconds,
        "policy_decisions": policy_decisions,
        "simulator_steps": int(
            sum(record["simulator_steps"] for record in episode_records)
        ),
        "num_envs": num_envs,
        "vector_step_calls": vector_step_calls,
        "episodes_per_second": (
            num_episodes / elapsed_seconds if elapsed_seconds else 0.0
        ),
        "video_frame_stride_actions": execution_horizon,
        **phase_totals,
    }
    return _aggregate_metrics(episode_records), episode_records, timing


def run_native_vector_candidate_q_evaluation(
    *,
    config: Any,
    protocol: Any,
    task_spec: Any,
    robotwin_root: str | Path,
    policy: Any,
    anchor_mapper: Any,
    actor: Any,
    observation_encoder: Any,
    device: Any,
    evaluation_round: int,
    video_dir: str | Path | None = None,
    vector_environment_factory: Callable[..., Any] | None = None,
) -> tuple[
    dict[str, float | int],
    list[dict[str, Any]],
    dict[str, float | int],
]:
    import torch

    from .rl_training import (
        _decode_candidate_actor_output,
        make_cartesian_candidate_banks,
        make_critic_observations,
        map_cartesian_joint_references,
    )

    torch_device = torch.device(device)
    cuda_devices: list[int] = []
    if torch_device.type == "cuda":
        cuda_devices.append(
            torch_device.index
            if torch_device.index is not None
            else torch.cuda.current_device()
        )

    from .rl_training import resolve_execution_horizon

    # Eval must execute the SAME horizon the rollouts did, or the eval curve
    # measures a policy the critic was never trained for.
    execution_horizon = resolve_execution_horizon(config, protocol)

    actor_training = bool(getattr(actor, "training", False))
    actor_step = getattr(actor, "_act_step", None)
    actor_step_snapshot = (
        actor_step.detach().clone() if torch.is_tensor(actor_step) else None
    )
    actor_diagnostics = getattr(actor, "_last_diagnostics", None)
    actor_diagnostics_snapshot = (
        dict(actor_diagnostics)
        if isinstance(actor_diagnostics, dict)
        else actor_diagnostics
    )
    if hasattr(actor, "eval"):
        actor.eval()

    def build_actions(
        lanes: Sequence[_EvaluationLane],
    ) -> tuple[np.ndarray, dict[str, float]]:
        observations = [lane.observation for lane in lanes]
        candidate_started = time.perf_counter()
        reference_batch = map_cartesian_joint_references(
            anchor_mapper,
            observations,
            action_horizon=policy.action_chunk_size,
        )
        candidate_banks = make_cartesian_candidate_banks(
            policy,
            observations,
            reference_batch.actions,
            [lane.rng for lane in lanes],
            reverse_flow_steps=config.anchors.reverse_flow_steps,
        )
        candidate_bank_seconds = time.perf_counter() - candidate_started
        observation_started = time.perf_counter()
        critic_observations = make_critic_observations(
            observations,
            candidate_banks,
            observation_encoder=observation_encoder,
        )
        observation_seconds = time.perf_counter() - observation_started

        with torch.inference_mode():
            tensor_observation = _stack_tensor_observations(
                critic_observations,
                torch_device,
            )
            actor_output, _ = actor.act(
                tensor_observation,
                deterministic=True,
            )
            selected_noise, _, _ = _decode_candidate_actor_output(
                actor_output,
                tensor_observation["frs_z_candidates"],
            )
        inference_started = time.perf_counter()
        action_chunks = policy.predict_chunks(
            observations,
            noise=np.ascontiguousarray(
                selected_noise.detach().cpu().numpy(),
                dtype=np.float32,
            ),
        )
        policy_inference_seconds = time.perf_counter() - inference_started
        return (
            np.ascontiguousarray(
                action_chunks[:, :execution_horizon],
                dtype=np.float32,
            ),
            {
                "candidate_bank_seconds": candidate_bank_seconds,
                "observation_seconds": observation_seconds,
                "policy_inference_seconds": policy_inference_seconds,
            },
        )

    try:
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(config.evaluation.environment_seed_start)
            if torch_device.type == "cuda":
                torch.cuda.manual_seed(config.evaluation.environment_seed_start)
            return _run_native_vector_evaluation(
                config=config,
                protocol=protocol,
                task_spec=task_spec,
                robotwin_root=robotwin_root,
                policy=policy,
                evaluation_round=evaluation_round,
                video_dir=video_dir,
                action_builder=build_actions,
                vector_environment_factory=vector_environment_factory,
                execution_horizon_override=execution_horizon,
            )
    finally:
        if actor_step_snapshot is not None:
            actor_step.copy_(actor_step_snapshot)
        if hasattr(actor, "_last_diagnostics"):
            actor._last_diagnostics = actor_diagnostics_snapshot
        if hasattr(actor, "train"):
            actor.train(actor_training)


def run_native_vector_dsrl_evaluation(
    *,
    config: Any,
    protocol: Any,
    task_spec: Any,
    robotwin_root: str | Path,
    policy: Any,
    actor: Any,
    observation_encoder: Any,
    device: Any,
    evaluation_round: int,
    video_dir: str | Path | None = None,
    vector_environment_factory: Callable[..., Any] | None = None,
) -> tuple[
    dict[str, float | int],
    list[dict[str, Any]],
    dict[str, float | int],
]:
    import torch

    from .dsrl_training import expand_dsrl_noise, make_dsrl_observations

    torch_device = torch.device(device)
    cuda_devices: list[int] = []
    if torch_device.type == "cuda":
        cuda_devices.append(
            torch_device.index
            if torch_device.index is not None
            else torch.cuda.current_device()
        )
    actor_training = bool(actor.training)
    actor.eval()

    def build_actions(
        lanes: Sequence[_EvaluationLane],
    ) -> tuple[np.ndarray, dict[str, float]]:
        observation_started = time.perf_counter()
        dsrl_observations = make_dsrl_observations(
            [lane.observation for lane in lanes],
            observation_encoder=observation_encoder,
        )
        observation_seconds = time.perf_counter() - observation_started
        with torch.inference_mode():
            noise, _ = actor.act(
                _stack_tensor_observations(
                    dsrl_observations,
                    torch_device,
                ),
                deterministic=True,
            )
        expanded_noise = expand_dsrl_noise(
            noise.detach().cpu().numpy(),
            action_horizon=policy.action_chunk_size,
            noise_dim=config.noise.dimension,
        )
        inference_started = time.perf_counter()
        action_chunks = policy.predict_chunks(
            [lane.observation for lane in lanes],
            noise=expanded_noise,
        )
        policy_inference_seconds = time.perf_counter() - inference_started
        return (
            np.ascontiguousarray(
                action_chunks[:, : protocol.policy.execution_horizon],
                dtype=np.float32,
            ),
            {
                "observation_seconds": observation_seconds,
                "policy_inference_seconds": policy_inference_seconds,
            },
        )

    try:
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(config.evaluation.environment_seed_start)
            if torch_device.type == "cuda":
                torch.cuda.manual_seed(config.evaluation.environment_seed_start)
            return _run_native_vector_evaluation(
                config=config,
                protocol=protocol,
                task_spec=task_spec,
                robotwin_root=robotwin_root,
                policy=policy,
                evaluation_round=evaluation_round,
                video_dir=video_dir,
                action_builder=build_actions,
                vector_environment_factory=vector_environment_factory,
            )
    finally:
        actor.train(actor_training)
