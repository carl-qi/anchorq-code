"""Batched DSRL training on RoboTwin's native vector environment."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .metadata import checkpoint_files_from_lock, tokenizer_from_lock
from .native_vector_env import (
    RoboTwinNativeVectorEnvironment,
    resolve_lane_simulator_steps,
)
from .observation_encoder import create_observation_encoder
from .policy_adapter import LeRobotPi05Policy
from .tokenizer import default_tokenizer_path
from .types import RobotObservation, bellman_done, training_reward
from .wandb_logging import create_wandb_run


@dataclass
class _LaneState:
    lane: int
    episode_id: int
    environment_seed: int
    raw_observation: RobotObservation
    dsrl_observation: dict[str, np.ndarray]
    episode_decision: int
    episode_return: float
    simulator_steps: int
    started_at: float


def stack_dsrl_observations(
    observations: Sequence[dict[str, np.ndarray]],
    device,
) -> dict[str, Any]:
    import torch

    if not observations:
        raise ValueError("At least one DSRL observation is required")
    keys = tuple(observations[0])
    if any(tuple(observation) != keys for observation in observations[1:]):
        raise ValueError("All DSRL observations must have identical keys and order")
    return {
        key: torch.as_tensor(
            np.stack([observation[key] for observation in observations]),
            device=device,
        )
        for key in keys
    }


def select_dsrl_noise(
    actor,
    tensor_observation: dict[str, Any],
    rng: np.random.Generator,
    *,
    transitions_before_step: int,
    learning_starts: int,
    noise_dim: int,
    action_bound: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Select one 32-D DSRL action per lane.

    Before ``learning_starts``, mirror LIBERO's ``DummyDSRLEnv.sample_action``
    by sampling one bounded DSRL action and repeating it across vector lanes.
    Afterwards the shared LIBERO SAC actor samples its unsquashed diagonal
    Gaussian.
    """
    import torch

    first_value = next(iter(tensor_observation.values()))
    batch_size = int(first_value.shape[0])
    warmup_active = transitions_before_step < learning_starts
    if warmup_active:
        sampled = rng.uniform(
            -action_bound,
            action_bound,
            size=(1, noise_dim),
        ).astype(
            np.float32,
            copy=False,
        )
        selected = np.repeat(sampled, batch_size, axis=0)
    else:
        with torch.inference_mode():
            selected_tensor, _ = actor.act(
                tensor_observation,
                deterministic=False,
            )
        selected = np.ascontiguousarray(
            selected_tensor.detach().cpu().numpy(),
            dtype=np.float32,
        )
    expected = (batch_size, noise_dim)
    if selected.shape != expected:
        raise ValueError(
            f"DSRL actor noise must have shape {expected}, got {selected.shape}"
        )
    if not np.isfinite(selected).all():
        raise ValueError("DSRL actor returned non-finite noise")
    return selected, {
        "random_action_warmup_active": float(warmup_active),
        "noise_mean": float(selected.mean()),
        "noise_std": float(selected.std()),
        "noise_abs_max": float(np.abs(selected).max()),
    }


def _write_json(path: Path, value: Any) -> None:
    from .rl_training import _write_json as write_json

    write_json(path, value)


def _jsonable(value: Any) -> Any:
    from .rl_training import _jsonable as jsonable

    return jsonable(value)


def run_native_vector_dsrl_training(
    *,
    config,
    protocol,
    task_spec,
    runtime_lock: dict[str, Any],
    robotwin_root: str | Path,
    checkpoint: str | None,
    device: str,
    output_root: str | Path,
    total_outer_steps: int | None = None,
) -> Path:
    """Train the shared LIBERO DSRL SAC implementation on RoboTwin."""
    import torch

    from .dsrl_training import (
        DSRLConfigurationError,
        _build_dsrl,
        _run_dsrl_evaluation,
        expand_dsrl_noise,
        make_dsrl_observations,
    )
    from .rl_training import (
        _algorithm_update_count,
        _libero_episode_metrics,
        _libero_metric_prefixes,
        _save_checkpoint,
    )

    if config.task != task_spec.name:
        raise DSRLConfigurationError(
            f"Training config task {config.task!r} does not match requested task "
            f"{task_spec.name!r}"
        )
    if protocol.simulator.expert_prefilter:
        raise DSRLConfigurationError(
            "RoboTwin native vector training does not support expert-prefiltered seeds"
        )
    if protocol.instructions.mode != "task_name":
        raise DSRLConfigurationError(
            "RoboTwin native vector training currently requires task-name prompts"
        )

    num_envs = int(config.rollout.num_envs)
    transition_budget = (
        config.total_outer_steps
        if total_outer_steps is None
        else int(total_outer_steps)
    )
    if transition_budget <= 0:
        raise DSRLConfigurationError("total_outer_steps override must be positive")
    if transition_budget % num_envs:
        raise DSRLConfigurationError(
            "Vector transition budget must be divisible by rollout.num_envs: "
            f"{transition_budget} % {num_envs} != 0"
        )
    if config.algorithm.learning_starts % num_envs:
        raise DSRLConfigurationError(
            "algorithm.learning_starts must be divisible by rollout.num_envs "
            "so a vector batch cannot straddle the LIBERO collection boundary"
        )
    if (
        config.evaluation.frequency
        and config.evaluation.frequency % num_envs
    ):
        raise DSRLConfigurationError(
            "evaluation.frequency must be divisible by rollout.num_envs for "
            "exact transition-based evaluation cadence"
        )
    if config.output.checkpoint_every % num_envs:
        raise DSRLConfigurationError(
            "output.checkpoint_every must be divisible by rollout.num_envs for "
            "exact transition-based checkpoint cadence"
        )

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    model_id = checkpoint or protocol.policy.model_id
    tokenizer = tokenizer_from_lock(runtime_lock)
    policy = LeRobotPi05Policy(
        model_id=model_id,
        revision=protocol.revisions.checkpoint,
        device=device,
        action_chunk_size=protocol.policy.action_chunk_size,
        inference_steps=protocol.policy.inference_steps,
        compile_model=protocol.policy.compile_model,
        expected_files=checkpoint_files_from_lock(runtime_lock),
        tokenizer_path=default_tokenizer_path(),
        expected_tokenizer=tokenizer["file"],
    )
    policy.reset()
    observation_encoder = create_observation_encoder(
        config.observation,
        policy,
        device,
    )
    if policy.noise_dim != config.noise.dimension:
        raise DSRLConfigurationError(
            f"PI0.5 noise_dim={policy.noise_dim}, config expects "
            f"{config.noise.dimension}"
        )

    execution_horizon = int(protocol.policy.execution_horizon)
    if execution_horizon != policy.action_chunk_size:
        raise DSRLConfigurationError(
            "The direct-comparison preset requires execution_horizon to equal "
            f"PI0.5 chunk size: {execution_horizon} != {policy.action_chunk_size}"
        )
    step_limit = protocol.simulator.resolve_step_limit(task_spec.step_limit)
    torch_device = torch.device(device)
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    output_dir = Path(output_root) / f"{config.name}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoints_dir = output_dir / "checkpoints"
    wandb_run = create_wandb_run(
        run_name=config.name,
        task=task_spec.name,
        output_dir=output_dir,
        config=_jsonable(asdict(config)),
        transition_budget=transition_budget,
        rollout_backend=config.rollout.backend,
        num_envs=num_envs,
        algorithm_name="sac",
    )
    algorithm, actor, buffer = _build_dsrl(
        config,
        device=torch_device,
        logger=wandb_run.logger,
        step_tracker=wandb_run.step_tracker,
    )
    expected_actor_updates = (
        max(0, transition_budget - config.algorithm.learning_starts)
    ) * config.algorithm.actor_updates_per_transition
    expected_critic_updates = (
        expected_actor_updates
        * config.algorithm.critic_updates_per_actor_update
    )
    _write_json(
        output_dir / "run_metadata.json",
        {
            "schema_version": 1,
            "task": task_spec.name,
            "protocol": protocol.name,
            "training_config": _jsonable(asdict(config)),
            "checkpoint_path": str(policy.checkpoint_path),
            "device": device,
            "rollout_backend": config.rollout.backend,
            "num_envs": num_envs,
            "environment_contract": {
                "task_config": protocol.simulator.task_config,
                "robotwin_eval_mode": protocol.simulator.robotwin_eval_mode,
                "step_limit": step_limit,
            },
            "algorithm_contract": {
                "implementation": (
                    "anchorq.algorithms.sac.SAC"
                ),
                "actor": "shared MLPActor, LIBERO KL-E3.2 architecture",
                "critic": "shared MLPCritic ensemble",
                "target": (
                    "random two target critics, then mean, matching the shared "
                    "LIBERO DSRL SAC implementation"
                ),
                "cost_to_go_reward": "0 on success, -1 otherwise",
                "bootstrap_mask": (
                    "done only; RoboTwin timeout remains truncated=True, "
                    "done=False, matching LIBERO"
                ),
                "actor_entropy": False,
                "critic_entropy": False,
                "gaussian_kl_to_standard_normal": (
                    config.algorithm.gaussian_kl_reg
                ),
                "behavior_cloning": False,
            },
            "noise_contract": {
                "mode": config.noise.mode,
                "actor_shape_per_lane": [config.noise.dimension],
                "pi05_shape_per_lane": [
                    policy.action_chunk_size,
                    policy.noise_dim,
                ],
                "broadcast": (
                    "repeat the same 32-D actor sample at all 50 latent "
                    "positions, matching LIBERO pi0_infer_with_noise"
                ),
                "warmup": (
                    "uniform DSRL action-space samples in "
                    f"[-{config.noise.action_bound}, {config.noise.action_bound}] "
                    f"before learning_starts={config.algorithm.learning_starts}, "
                    "matching LIBERO DummyDSRLEnv.sample_action"
                ),
            },
            "observation_contract": {
                **observation_encoder.metadata(),
                "comparison": (
                    "identical normalized-state and DINO content to RoboTwin "
                    "Candidate-Q, without the candidate bank"
                ),
            },
            "transition_budget": transition_budget,
            "vector_step_budget": transition_budget // num_envs,
            "actions_per_decision": execution_horizon,
            "nominal_low_level_action_budget": (
                transition_budget * execution_horizon
            ),
            "counter_contract": {
                "outer_transition": (
                    "one replay transition per vector lane and PI0.5 decision"
                ),
                "low_level_action": (
                    "RoboTwin task.take_action_cnt; attempted action commands, "
                    "not physics interpolation frames"
                ),
            },
            "expected_actor_updates": expected_actor_updates,
            "expected_critic_updates": expected_critic_updates,
            "wandb": wandb_run.metadata,
            "started_at": datetime.now(UTC).isoformat(),
        },
    )

    rng = np.random.default_rng(config.seed)
    initial_episode_ids = list(range(num_envs))
    initial_seeds = [
        config.environment_seed_start + episode_id
        for episode_id in initial_episode_ids
    ]
    next_episode_id = num_envs
    completed_episodes = 0
    completed_successes = 0
    completed_episode_rewards: list[float] = []
    completed_episode_successes: list[bool] = []
    transitions_collected = 0
    total_simulator_steps = 0
    vector_steps = 0
    actor_update_calls = 0
    critic_gradient_steps = 0
    run_started = time.perf_counter()
    next_checkpoint = config.output.checkpoint_every
    steps_path = output_dir / "steps.jsonl"
    vector_steps_path = output_dir / "vector_steps.jsonl"
    episodes_path = output_dir / "episodes.jsonl"
    evaluations_path = output_dir / "evaluations.jsonl"
    evaluation_episodes_path = output_dir / "evaluation_episodes.jsonl"
    evaluation_round = 0
    next_evaluation_step = (
        config.evaluation.frequency
        if config.evaluation.frequency > 0
        else None
    )
    env: RoboTwinNativeVectorEnvironment | None = None

    try:
        env = RoboTwinNativeVectorEnvironment(
            robotwin_root=robotwin_root,
            task_name=task_spec.name,
            task_config=protocol.simulator.task_config,
            step_limit=step_limit,
            robotwin_eval_mode=protocol.simulator.robotwin_eval_mode,
            num_envs=num_envs,
            initial_seeds=initial_seeds,
            instruction=task_spec.name.replace("_", " "),
            instruction_type=protocol.instructions.instruction_type,
            scratch_dir=output_dir / "simulator",
        )
        reset_started = time.perf_counter()
        raw_observations = env.reset_all(initial_seeds)
        resolved_initial_seeds = list(env.lane_seeds)
        initial_reset_seconds = time.perf_counter() - reset_started
        initial_observation_started = time.perf_counter()
        initial_dsrl_observations = make_dsrl_observations(
            raw_observations,
            observation_encoder=observation_encoder,
        )
        initial_observation_seconds = (
            time.perf_counter() - initial_observation_started
        )
        started = time.perf_counter()
        lanes = [
            _LaneState(
                lane=lane,
                episode_id=initial_episode_ids[lane],
                environment_seed=resolved_initial_seeds[lane],
                raw_observation=raw_observations[lane],
                dsrl_observation=initial_dsrl_observations[lane],
                episode_decision=0,
                episode_return=0.0,
                simulator_steps=0,
                started_at=started,
            )
            for lane in range(num_envs)
        ]

        with (
            steps_path.open("a", encoding="utf-8", buffering=1) as step_stream,
            vector_steps_path.open("a", encoding="utf-8", buffering=1) as vector_stream,
            episodes_path.open("a", encoding="utf-8", buffering=1) as episode_stream,
            evaluations_path.open(
                "a",
                encoding="utf-8",
                buffering=1,
            ) as evaluation_stream,
            evaluation_episodes_path.open(
                "a",
                encoding="utf-8",
                buffering=1,
            ) as evaluation_episode_stream,
        ):
            while transitions_collected < transition_budget:
                transitions_before_step = transitions_collected
                can_train = (
                    transitions_before_step
                    >= config.algorithm.learning_starts
                )
                vector_started = time.perf_counter()
                tensor_observation = stack_dsrl_observations(
                    [lane.dsrl_observation for lane in lanes],
                    torch_device,
                )
                selected_noise, noise_metrics = select_dsrl_noise(
                    actor,
                    tensor_observation,
                    rng,
                    transitions_before_step=transitions_before_step,
                    learning_starts=config.algorithm.learning_starts,
                    noise_dim=config.noise.dimension,
                    action_bound=config.noise.action_bound,
                )
                expanded_noise = expand_dsrl_noise(
                    selected_noise,
                    action_horizon=policy.action_chunk_size,
                    noise_dim=config.noise.dimension,
                )

                inference_started = time.perf_counter()
                action_chunks = policy.predict_chunks(
                    [lane.raw_observation for lane in lanes],
                    noise=expanded_noise,
                )
                inference_seconds = time.perf_counter() - inference_started
                executable_chunks = np.ascontiguousarray(
                    action_chunks[:, :execution_horizon],
                    dtype=np.float32,
                )

                simulator_started = time.perf_counter()
                transition = env.step(executable_chunks)
                simulator_seconds = time.perf_counter() - simulator_started
                vector_steps += 1

                observation_started = time.perf_counter()
                terminal_next_observations = make_dsrl_observations(
                    list(transition.observations),
                    observation_encoder=observation_encoder,
                )
                observation_seconds = time.perf_counter() - observation_started
                finished_indices: list[int] = []
                chunk_lengths: list[int] = []
                for lane_index, lane in enumerate(lanes):
                    lane.episode_decision += 1
                    lane.episode_return += float(
                        transition.rewards[lane_index]
                    )
                    previous_simulator_steps = lane.simulator_steps
                    lane.simulator_steps = resolve_lane_simulator_steps(
                        transition,
                        lane_index,
                        previous_steps=previous_simulator_steps,
                        execution_horizon=execution_horizon,
                        step_limit=step_limit,
                    )
                    chunk_len_executed = (
                        lane.simulator_steps - previous_simulator_steps
                    )
                    chunk_lengths.append(chunk_len_executed)
                    terminal_next_observation = terminal_next_observations[
                        lane_index
                    ]
                    finished = bool(
                        transition.success[lane_index]
                        or transition.terminated[lane_index]
                        or transition.truncated[lane_index]
                    )
                    buffer.add(
                        obs=lane.dsrl_observation,
                        action=selected_noise[lane_index],
                        reward=training_reward(
                            bool(transition.success[lane_index])
                        ),
                        next_obs=terminal_next_observation,
                        done=bellman_done(
                            success=bool(transition.success[lane_index]),
                            terminated=bool(transition.terminated[lane_index]),
                        ),
                        truncated=bool(transition.truncated[lane_index]),
                        episode_id=lane.episode_id,
                        step_in_episode=lane.episode_decision - 1,
                        info={"chunk_len_executed": chunk_len_executed},
                    )
                    if finished:
                        finished_indices.append(lane_index)

                transitions_collected += num_envs
                total_simulator_steps += sum(chunk_lengths)
                for lane_index in finished_indices:
                    if bool(transition.success[lane_index]):
                        algorithm.on_episode_success()
                wandb_run.set_step_counts(
                    total_env_steps=total_simulator_steps,
                    total_chunk_steps=transitions_collected,
                )

                training_started = time.perf_counter()
                training_metrics: dict[str, Any] = {}
                if can_train:
                    updates = (
                        config.algorithm.actor_updates_per_transition
                        * num_envs
                    )
                    updates_before = _algorithm_update_count(algorithm)
                    for _ in range(updates):
                        training_metrics = algorithm.train_step(
                            logging_prefix="online/policy",
                            rollout_step=transitions_collected,
                        )
                    updates_after = _algorithm_update_count(algorithm)
                    completed_updates = updates_after - updates_before
                    if completed_updates != updates:
                        raise RuntimeError(
                            "DSRL optimizer count changed by an unexpected amount: "
                            f"expected {updates}, got {completed_updates}"
                        )
                    actor_update_calls += completed_updates
                    critic_gradient_steps += (
                        completed_updates
                        * config.algorithm.critic_updates_per_actor_update
                    )
                training_seconds = time.perf_counter() - training_started

                episode_elapsed = {
                    lane_index: (
                        time.perf_counter() - lanes[lane_index].started_at
                    )
                    for lane_index in finished_indices
                }
                reset_seconds = 0.0
                reset_observation_seconds = 0.0
                replacement_observations: dict[int, RobotObservation] = {}
                replacement_dsrl_observations: dict[
                    int, dict[str, np.ndarray]
                ] = {}
                replacement_ids: dict[int, int] = {}
                replacement_seeds: dict[int, int] = {}
                more_rollout_needed = transitions_collected < transition_budget
                if finished_indices and more_rollout_needed:
                    new_ids = list(
                        range(
                            next_episode_id,
                            next_episode_id + len(finished_indices),
                        )
                    )
                    next_episode_id += len(finished_indices)
                    new_seeds = [
                        config.environment_seed_start + episode_id
                        for episode_id in new_ids
                    ]
                    reset_started = time.perf_counter()
                    replacement_observations = env.reset_lanes(
                        finished_indices,
                        new_seeds,
                    )
                    resolved_lane_seeds = env.lane_seeds
                    reset_seconds = time.perf_counter() - reset_started
                    replacement_ids = dict(
                        zip(finished_indices, new_ids, strict=True)
                    )
                    replacement_seeds = {
                        lane_index: resolved_lane_seeds[lane_index]
                        for lane_index in finished_indices
                    }
                    reset_observation_started = time.perf_counter()
                    reset_dsrl_observations = make_dsrl_observations(
                        [
                            replacement_observations[index]
                            for index in finished_indices
                        ],
                        observation_encoder=observation_encoder,
                    )
                    reset_observation_seconds = (
                        time.perf_counter() - reset_observation_started
                    )
                    replacement_dsrl_observations = dict(
                        zip(
                            finished_indices,
                            reset_dsrl_observations,
                            strict=True,
                        )
                    )

                vector_elapsed = time.perf_counter() - vector_started
                base_transition_step = transitions_collected - num_envs
                for lane_index, lane in enumerate(lanes):
                    success = bool(transition.success[lane_index])
                    finished = lane_index in finished_indices
                    step_record = {
                        "outer_step": base_transition_step + lane_index + 1,
                        "vector_step": vector_steps,
                        "lane": lane_index,
                        "episode_id": lane.episode_id,
                        "episode_decision": lane.episode_decision,
                        "environment_seed": lane.environment_seed,
                        "reward": float(transition.rewards[lane_index]),
                        "training_reward": training_reward(success),
                        "success": success,
                        "terminated": bool(
                            transition.terminated[lane_index]
                        ),
                        "truncated": bool(
                            transition.truncated[lane_index]
                        ),
                        "simulator_steps": lane.simulator_steps,
                        "chunk_len_executed": chunk_lengths[lane_index],
                        "total_simulator_steps": total_simulator_steps,
                        "buffer_size": len(buffer),
                        "actor_update_calls": actor_update_calls,
                        "critic_gradient_steps": critic_gradient_steps,
                        "inference_seconds": inference_seconds,
                        "simulator_seconds": simulator_seconds,
                        "observation_seconds": observation_seconds,
                        "training_seconds": training_seconds,
                        "reset_seconds": reset_seconds,
                        "reset_observation_seconds": reset_observation_seconds,
                        "vector_step_seconds": vector_elapsed,
                        **noise_metrics,
                        **training_metrics,
                    }
                    if torch.cuda.is_available():
                        step_record["cuda_memory_allocated_gb"] = (
                            torch.cuda.memory_allocated(torch_device)
                            / 1024**3
                        )
                    step_stream.write(
                        json.dumps(
                            _jsonable(step_record),
                            sort_keys=True,
                        )
                        + "\n"
                    )

                    if finished:
                        completed_episodes += 1
                        completed_successes += int(success)
                        completed_episode_rewards.append(
                            float(lane.episode_return)
                        )
                        completed_episode_successes.append(success)
                        episode_record = {
                            "episode_id": lane.episode_id,
                            "lane": lane_index,
                            "environment_seed": lane.environment_seed,
                            "success": success,
                            "return": lane.episode_return,
                            "outer_decisions": lane.episode_decision,
                            "simulator_steps": lane.simulator_steps,
                            "elapsed_seconds": episode_elapsed[lane_index],
                            "terminated": bool(
                                transition.terminated[lane_index]
                            ),
                            "truncated": bool(
                                transition.truncated[lane_index]
                            ),
                        }
                        episode_stream.write(
                            json.dumps(
                                _jsonable(episode_record),
                                sort_keys=True,
                            )
                            + "\n"
                        )
                        if more_rollout_needed:
                            new_raw = replacement_observations[lane_index]
                            lanes[lane_index] = _LaneState(
                                lane=lane_index,
                                episode_id=replacement_ids[lane_index],
                                environment_seed=replacement_seeds[lane_index],
                                raw_observation=new_raw,
                                dsrl_observation=(
                                    replacement_dsrl_observations[lane_index]
                                ),
                                episode_decision=0,
                                episode_return=0.0,
                                simulator_steps=0,
                                started_at=time.perf_counter(),
                            )
                    else:
                        lane.raw_observation = transition.observations[
                            lane_index
                        ]
                        lane.dsrl_observation = (
                            terminal_next_observations[lane_index]
                        )

                vector_record = {
                    "vector_step": vector_steps,
                    "transitions_collected": transitions_collected,
                    "total_simulator_steps": total_simulator_steps,
                    "num_envs": num_envs,
                    "buffer_size": len(buffer),
                    "episodes_completed": completed_episodes,
                    "successes": completed_successes,
                    "actor_update_calls": actor_update_calls,
                    "critic_gradient_steps": critic_gradient_steps,
                    "inference_seconds": inference_seconds,
                    "simulator_seconds": simulator_seconds,
                    "observation_seconds": observation_seconds,
                    "training_seconds": training_seconds,
                    "reset_seconds": reset_seconds,
                    "reset_observation_seconds": reset_observation_seconds,
                    "vector_step_seconds": vector_elapsed,
                    "transitions_per_second": (
                        num_envs / vector_elapsed if vector_elapsed else 0.0
                    ),
                    "policy_actions_per_simulator_second": (
                        num_envs * execution_horizon / simulator_seconds
                        if simulator_seconds
                        else 0.0
                    ),
                    **noise_metrics,
                    **training_metrics,
                }
                if vector_steps == 1:
                    vector_record["initial_reset_seconds"] = (
                        initial_reset_seconds
                    )
                    vector_record["initial_observation_seconds"] = (
                        initial_observation_seconds
                    )
                if torch.cuda.is_available():
                    vector_record["cuda_memory_allocated_gb"] = (
                        torch.cuda.memory_allocated(torch_device) / 1024**3
                    )
                vector_stream.write(
                    json.dumps(_jsonable(vector_record), sort_keys=True) + "\n"
                )
                print(
                    json.dumps(_jsonable(vector_record), sort_keys=True),
                    flush=True,
                )
                wandb_run.log_robotwin_diagnostics(
                    perf={
                        "transitions_per_second": vector_record[
                            "transitions_per_second"
                        ],
                        "cuda_memory_allocated_gb": vector_record.get(
                            "cuda_memory_allocated_gb"
                        ),
                    },
                    rollout={
                        "random_action_warmup_active": noise_metrics[
                            "random_action_warmup_active"
                        ],
                        "noise_std": noise_metrics["noise_std"],
                        "noise_abs_max": noise_metrics["noise_abs_max"],
                    },
                )
                if finished_indices:
                    train_prefix, buffer_prefix = _libero_metric_prefixes(
                        can_train=can_train
                    )
                    wandb_run.log(
                        _libero_episode_metrics(
                            completed_episode_rewards,
                            completed_episode_successes,
                            window_size=num_envs,
                            total_chunk_steps=transitions_collected,
                            total_env_steps=total_simulator_steps,
                        ),
                        prefix=train_prefix,
                    )
                    wandb_run.log(
                        {
                            "total_size": len(buffer),
                            "successful_episodes": completed_successes,
                            "failed_episodes": (
                                completed_episodes - completed_successes
                            ),
                        },
                        prefix=buffer_prefix,
                    )

                if (
                    next_evaluation_step is not None
                    and can_train
                    and transitions_collected >= next_evaluation_step
                ):
                    evaluation_round += 1
                    eval_metrics, eval_episodes, eval_timing = (
                        _run_dsrl_evaluation(
                            config=config,
                            protocol=protocol,
                            task_spec=task_spec,
                            robotwin_root=robotwin_root,
                            policy=policy,
                            actor=actor,
                            observation_encoder=observation_encoder,
                            device=torch_device,
                            evaluation_round=evaluation_round,
                            video_dir=output_dir / "evaluation_videos",
                        )
                    )
                    evaluation_record = {
                        "outer_step": transitions_collected,
                        "total_simulator_steps": total_simulator_steps,
                        **eval_metrics,
                        **eval_timing,
                    }
                    evaluation_stream.write(
                        json.dumps(
                            _jsonable(evaluation_record),
                            sort_keys=True,
                        )
                        + "\n"
                    )
                    for eval_episode in eval_episodes:
                        evaluation_episode_stream.write(
                            json.dumps(
                                _jsonable(
                                    {
                                        "outer_step": transitions_collected,
                                        **eval_episode,
                                    }
                                ),
                                sort_keys=True,
                            )
                            + "\n"
                        )
                    wandb_run.log(eval_metrics, prefix="eval")
                    wandb_run.log(
                        {"elapsed_seconds": eval_timing["elapsed_seconds"]},
                        prefix="robotwin/eval",
                    )
                    for video_index, eval_episode in enumerate(eval_episodes):
                        video_path = eval_episode.get("video_path")
                        if video_path:
                            wandb_run.log_video_file(
                                video_path,
                                name=(
                                    "eval_video"
                                    if video_index == 0
                                    else f"eval_video_{video_index}"
                                ),
                                fps=config.evaluation.video_fps,
                            )
                    next_evaluation_step = (
                        transitions_collected + config.evaluation.frequency
                    )

                if transitions_collected >= next_checkpoint:
                    _save_checkpoint(
                        checkpoints_dir / f"step_{transitions_collected:06d}",
                        algorithm=algorithm,
                        actor=actor,
                        outer_step=transitions_collected,
                        episodes_completed=completed_episodes,
                    )
                    next_checkpoint = (
                        transitions_collected
                        // config.output.checkpoint_every
                        + 1
                    ) * config.output.checkpoint_every

        algorithm_updates = _algorithm_update_count(algorithm)
        if (
            algorithm_updates != expected_actor_updates
            or actor_update_calls != expected_actor_updates
            or critic_gradient_steps != expected_critic_updates
        ):
            raise RuntimeError(
                "DSRL optimizer counts do not match the LIBERO schedule: "
                f"expected actor={expected_actor_updates}, "
                f"critic={expected_critic_updates}; got "
                f"algorithm={algorithm_updates}, actor={actor_update_calls}, "
                f"critic={critic_gradient_steps}"
            )
        _save_checkpoint(
            checkpoints_dir / "final",
            algorithm=algorithm,
            actor=actor,
            outer_step=transition_budget,
            episodes_completed=completed_episodes,
        )
        elapsed_seconds = time.perf_counter() - run_started
        summary = {
            "status": "completed",
            "task": task_spec.name,
            "algorithm": "dsrl_sac_kl_e32",
            "rollout_backend": config.rollout.backend,
            "num_envs": num_envs,
            "outer_steps": transition_budget,
            "nominal_low_level_action_steps": (
                transition_budget * execution_horizon
            ),
            "total_simulator_steps": total_simulator_steps,
            "vector_steps": vector_steps,
            "actor_update_calls": actor_update_calls,
            "critic_gradient_steps": critic_gradient_steps,
            "episodes_completed": completed_episodes,
            "successes": completed_successes,
            "evaluations_completed": evaluation_round,
            "success_rate": (
                completed_successes / completed_episodes
                if completed_episodes
                else None
            ),
            "buffer_size": len(buffer),
            "elapsed_seconds": elapsed_seconds,
            "transitions_per_second": (
                transition_budget / elapsed_seconds
                if elapsed_seconds
                else 0.0
            ),
            "output_dir": str(output_dir),
        }
        _write_json(output_dir / "summary.json", summary)
        wandb_run.finish(summary=summary)
        return output_dir
    except Exception as exc:
        failure = {
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "transitions_collected": transitions_collected,
            "total_simulator_steps": total_simulator_steps,
            "vector_steps": vector_steps,
            "actor_update_calls": actor_update_calls,
            "critic_gradient_steps": critic_gradient_steps,
            "episodes_completed": completed_episodes,
            "elapsed_seconds": time.perf_counter() - run_started,
        }
        _write_json(output_dir / "failure.json", failure)
        wandb_run.finish(summary=failure, exit_code=1)
        raise
    finally:
        if env is not None:
            env.close(clear_cache=True)
