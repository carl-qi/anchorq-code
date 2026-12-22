"""Batched FRS Candidate-Q training on RoboTwin's native vector environment."""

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

from .cartesian_anchors import CANDIDATE_LABELS
from .curobo_kinematics import create_bimanual_cartesian_joint_mapper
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
    critic_observation: dict[str, np.ndarray]
    episode_decision: int
    episode_return: float
    simulator_steps: int
    started_at: float


def stack_critic_observations(
    observations: Sequence[dict[str, np.ndarray]],
    device,
) -> dict[str, Any]:
    """Stack lane observations without changing the shared actor contract."""
    import torch

    if not observations:
        raise ValueError("At least one critic observation is required")
    keys = tuple(observations[0])
    if any(tuple(observation) != keys for observation in observations[1:]):
        raise ValueError("All critic observations must have identical keys and order")
    return {
        key: torch.as_tensor(
            np.stack([observation[key] for observation in observations]),
            device=device,
        )
        for key in keys
    }


def _new_lane_states(
    *,
    raw_observations: Sequence[RobotObservation],
    episode_ids: Sequence[int],
    seeds: Sequence[int],
    critic_observations: Sequence[dict[str, np.ndarray]],
) -> list[_LaneState]:
    if not (
        len(raw_observations)
        == len(episode_ids)
        == len(seeds)
        == len(critic_observations)
    ):
        raise ValueError("Lane initialization arrays must have the same length")
    started = time.perf_counter()
    return [
        _LaneState(
            lane=lane,
            episode_id=int(episode_ids[lane]),
            environment_seed=int(seeds[lane]),
            raw_observation=raw_observations[lane],
            critic_observation=critic_observations[lane],
            episode_decision=0,
            episode_return=0.0,
            simulator_steps=0,
            started_at=started,
        )
        for lane in range(len(raw_observations))
    ]


def _write_json(path: Path, value: Any) -> None:
    from .rl_training import _write_json as write_json

    write_json(path, value)


def _jsonable(value: Any) -> Any:
    from .rl_training import _jsonable as jsonable

    return jsonable(value)


def run_native_vector_frs_candidate_q_training(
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
    """Train Candidate-Q with one parent learner and native chunked lanes."""
    import torch

    from .rl_training import (
        RLConfigurationError,
        _actor_diagnostics,
        _algorithm_update_count,
        _build_candidate_q,
        _libero_episode_metrics,
        _libero_metric_prefixes,
        _notify_episode_success,
        _run_candidate_q_evaluation,
        _save_checkpoint,
        _target_contract,
        make_cartesian_candidate_banks,
        make_critic_observations,
        map_cartesian_joint_references,
        resolve_execution_horizon,
        select_training_candidate_noise,
    )

    if config.task != task_spec.name:
        raise RLConfigurationError(
            f"Training config task {config.task!r} does not match requested task "
            f"{task_spec.name!r}"
        )
    if protocol.simulator.expert_prefilter:
        raise RLConfigurationError(
            "RoboTwin native vector training does not support expert-prefiltered seeds"
        )
    if protocol.instructions.mode != "task_name":
        raise RLConfigurationError(
            "RoboTwin native vector training currently requires task-name prompts"
        )

    execution_horizon = resolve_execution_horizon(config, protocol)
    num_envs = int(config.rollout.num_envs)
    transition_budget = (
        config.total_outer_steps
        if total_outer_steps is None
        else int(total_outer_steps)
    )
    if transition_budget <= 0:
        raise RLConfigurationError("total_outer_steps override must be positive")
    if transition_budget % num_envs:
        raise RLConfigurationError(
            "Vector transition budget must be divisible by rollout.num_envs: "
            f"{transition_budget} % {num_envs} != 0"
        )
    if config.algorithm.learning_starts % num_envs:
        raise RLConfigurationError(
            "algorithm.learning_starts must be divisible by rollout.num_envs "
            "so a vector batch cannot straddle the LIBERO collection boundary"
        )
    if (
        config.evaluation.frequency
        and config.evaluation.frequency % num_envs
    ):
        raise RLConfigurationError(
            "evaluation.frequency must be divisible by rollout.num_envs for "
            "exact transition-based evaluation cadence"
        )
    if config.output.checkpoint_every % num_envs:
        raise RLConfigurationError(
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
    anchor_mapper = create_bimanual_cartesian_joint_mapper(
        robotwin_root=robotwin_root,
        task_name=task_spec.name,
        task_config=protocol.simulator.task_config,
        device=device,
        max_num_envs=num_envs,
        translation_step_m=config.anchors.translation_step_m,
        num_seeds=config.anchors.ik_num_seeds,
        position_threshold_m=config.anchors.ik_position_threshold_m,
        rotation_threshold=config.anchors.ik_rotation_threshold,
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
    )
    algorithm, actor, buffer = _build_candidate_q(
        config,
        action_horizon=policy.action_chunk_size,
        latent_dim=policy.noise_dim,
        device=torch_device,
        logger=wandb_run.logger,
        step_tracker=wandb_run.step_tracker,
    )
    expected_gradient_updates = (
        max(0, transition_budget - config.algorithm.learning_starts)
        * config.algorithm.updates_per_step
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
            "observation_contract": observation_encoder.metadata(),
            "environment_contract": {
                "task_config": protocol.simulator.task_config,
                "robotwin_eval_mode": protocol.simulator.robotwin_eval_mode,
                "step_limit": step_limit,
            },
            "anchor_contract": {
                "mode": config.anchors.mode,
                "count": config.anchors.count,
                "labels": CANDIDATE_LABELS,
                "shape_per_lane": [
                    config.anchors.count,
                    policy.action_chunk_size,
                    policy.noise_dim,
                ],
                "base": "PI0.5 N(0,I)",
                "steering": (
                    "Left/right +/-XYZ Cartesian endpoints mapped by batched "
                    "CuRobo IK to absolute 14-D qpos chunks, then recovered "
                    "with PI0.5 Euler reverse flow"
                ),
                "mobile_base_action_dim": 0,
            },
            "algorithm_contract": {
                "collection": (
                    "plain LIBERO epsilon-greedy Candidate-Q from transition 1"
                ),
                "target": _target_contract(config.algorithm),
                "cost_to_go_reward": "0 on success, -1 otherwise",
                "bootstrap_mask": (
                    "done only; RoboTwin timeout remains truncated=True, "
                    "done=False, matching LIBERO"
                ),
                "particle_tilting": bool(
                    config.algorithm.particle_mode != "none"
                ),
                "random_prior_functions": bool(
                    config.algorithm.random_prior_functions
                ),
                "candidate_noise_augmentation": bool(
                    config.algorithm.candidate_noise_sigma > 0.0
                ),
                "replay_action": (
                    "discrete candidate index"
                    if config.algorithm.particle_mode == "none"
                    else "explicit latent trajectory"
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
            "expected_gradient_updates": expected_gradient_updates,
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
        initial_reference_batch = map_cartesian_joint_references(
            anchor_mapper,
            raw_observations,
            action_horizon=policy.action_chunk_size,
        )
        initial_banks = make_cartesian_candidate_banks(
            policy,
            raw_observations,
            initial_reference_batch.actions,
            rng,
            reverse_flow_steps=config.anchors.reverse_flow_steps,
        )
        initial_observation_started = time.perf_counter()
        initial_critic_observations = make_critic_observations(
            raw_observations,
            initial_banks,
            observation_encoder=observation_encoder,
        )
        initial_observation_seconds = (
            time.perf_counter() - initial_observation_started
        )
        lanes = _new_lane_states(
            raw_observations=raw_observations,
            episode_ids=initial_episode_ids,
            seeds=resolved_initial_seeds,
            critic_observations=initial_critic_observations,
        )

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
                tensor_observation = stack_critic_observations(
                    [lane.critic_observation for lane in lanes],
                    torch_device,
                )
                with torch.inference_mode():
                    selected_noise, replay_actions, selection_metrics = (
                        select_training_candidate_noise(
                            actor,
                            tensor_observation,
                        )
                    )
                selected_noise_np = np.ascontiguousarray(
                    selected_noise.detach().cpu().numpy(),
                    dtype=np.float32,
                )
                replay_actions_np = np.ascontiguousarray(
                    replay_actions.detach().cpu().numpy()
                )

                inference_started = time.perf_counter()
                action_chunks = policy.predict_chunks(
                    [lane.raw_observation for lane in lanes],
                    noise=selected_noise_np,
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

                candidate_bank_started = time.perf_counter()
                next_reference_batch = map_cartesian_joint_references(
                    anchor_mapper,
                    list(transition.observations),
                    action_horizon=policy.action_chunk_size,
                )
                next_banks = make_cartesian_candidate_banks(
                    policy,
                    list(transition.observations),
                    next_reference_batch.actions,
                    rng,
                    reverse_flow_steps=config.anchors.reverse_flow_steps,
                )
                candidate_bank_seconds = (
                    time.perf_counter() - candidate_bank_started
                )
                observation_started = time.perf_counter()
                terminal_next_observations = make_critic_observations(
                    list(transition.observations),
                    next_banks,
                    observation_encoder=observation_encoder,
                )
                observation_seconds = time.perf_counter() - observation_started
                finished_indices: list[int] = []
                chunk_lengths: list[int] = []
                for lane_index, lane in enumerate(lanes):
                    lane.episode_decision += 1
                    lane.episode_return += float(transition.rewards[lane_index])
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
                        obs=lane.critic_observation,
                        action=replay_actions_np[lane_index],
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
                        _notify_episode_success(algorithm)
                wandb_run.set_step_counts(
                    total_env_steps=total_simulator_steps,
                    total_chunk_steps=transitions_collected,
                )
                training_started = time.perf_counter()
                training_metrics: dict[str, Any] = {}
                if can_train:
                    for _ in range(config.algorithm.updates_per_step * num_envs):
                        training_metrics = algorithm.train_step(
                            logging_prefix="online/policy",
                            rollout_step=transitions_collected,
                        )
                training_seconds = time.perf_counter() - training_started
                actor_metrics = {
                    **_actor_diagnostics(actor),
                    **selection_metrics,
                }
                episode_elapsed = {
                    lane_index: time.perf_counter() - lanes[lane_index].started_at
                    for lane_index in finished_indices
                }

                reset_seconds = 0.0
                reset_candidate_bank_seconds = 0.0
                reset_observation_seconds = 0.0
                replacement_observations: dict[int, RobotObservation] = {}
                replacement_critic_observations: dict[
                    int, dict[str, np.ndarray]
                ] = {}
                replacement_ids: dict[int, int] = {}
                replacement_seeds: dict[int, int] = {}
                more_rollout_needed = transitions_collected < transition_budget
                if finished_indices and more_rollout_needed:
                    new_ids = list(
                        range(next_episode_id, next_episode_id + len(finished_indices))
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
                    replacement_ids = dict(zip(finished_indices, new_ids, strict=True))
                    replacement_seeds = {
                        lane_index: resolved_lane_seeds[lane_index]
                        for lane_index in finished_indices
                    }
                    reset_candidate_bank_started = time.perf_counter()
                    reset_reference_batch = map_cartesian_joint_references(
                        anchor_mapper,
                        [
                            replacement_observations[index]
                            for index in finished_indices
                        ],
                        action_horizon=policy.action_chunk_size,
                    )
                    reset_banks = make_cartesian_candidate_banks(
                        policy,
                        [
                            replacement_observations[index]
                            for index in finished_indices
                        ],
                        reset_reference_batch.actions,
                        rng,
                        reverse_flow_steps=config.anchors.reverse_flow_steps,
                    )
                    reset_candidate_bank_seconds = (
                        time.perf_counter() - reset_candidate_bank_started
                    )
                    reset_observation_started = time.perf_counter()
                    reset_critic_observations = make_critic_observations(
                        [
                            replacement_observations[index]
                            for index in finished_indices
                        ],
                        reset_banks,
                        observation_encoder=observation_encoder,
                    )
                    reset_observation_seconds = (
                        time.perf_counter() - reset_observation_started
                    )
                    replacement_critic_observations = dict(
                        zip(
                            finished_indices,
                            reset_critic_observations,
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
                        "terminated": bool(transition.terminated[lane_index]),
                        "truncated": bool(transition.truncated[lane_index]),
                        "simulator_steps": lane.simulator_steps,
                        "chunk_len_executed": chunk_lengths[lane_index],
                        "total_simulator_steps": total_simulator_steps,
                        "buffer_size": len(buffer),
                        "inference_seconds": inference_seconds,
                        "simulator_seconds": simulator_seconds,
                        "candidate_bank_seconds": candidate_bank_seconds,
                        "observation_seconds": observation_seconds,
                        "training_seconds": training_seconds,
                        "reset_seconds": reset_seconds,
                        "reset_candidate_bank_seconds": reset_candidate_bank_seconds,
                        "reset_observation_seconds": reset_observation_seconds,
                        "vector_step_seconds": vector_elapsed,
                        "epsilon": float(actor.current_epsilon()),
                        **next_reference_batch.diagnostics(),
                        **actor_metrics,
                        **training_metrics,
                    }
                    if torch.cuda.is_available():
                        step_record["cuda_memory_allocated_gb"] = (
                            torch.cuda.memory_allocated(torch_device) / 1024**3
                        )
                    step_stream.write(
                        json.dumps(_jsonable(step_record), sort_keys=True) + "\n"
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
                            "terminated": bool(transition.terminated[lane_index]),
                            "truncated": bool(transition.truncated[lane_index]),
                        }
                        episode_stream.write(
                            json.dumps(_jsonable(episode_record), sort_keys=True)
                            + "\n"
                        )
                        if more_rollout_needed:
                            new_raw = replacement_observations[lane_index]
                            lanes[lane_index] = _LaneState(
                                lane=lane_index,
                                episode_id=replacement_ids[lane_index],
                                environment_seed=replacement_seeds[lane_index],
                                raw_observation=new_raw,
                                critic_observation=(
                                    replacement_critic_observations[lane_index]
                                ),
                                episode_decision=0,
                                episode_return=0.0,
                                simulator_steps=0,
                                started_at=time.perf_counter(),
                            )
                    else:
                        lane.raw_observation = transition.observations[lane_index]
                        lane.critic_observation = terminal_next_observations[lane_index]

                vector_record = {
                    "vector_step": vector_steps,
                    "transitions_collected": transitions_collected,
                    "total_simulator_steps": total_simulator_steps,
                    "num_envs": num_envs,
                    "buffer_size": len(buffer),
                    "episodes_completed": completed_episodes,
                    "successes": completed_successes,
                    "inference_seconds": inference_seconds,
                    "simulator_seconds": simulator_seconds,
                    "candidate_bank_seconds": candidate_bank_seconds,
                    "observation_seconds": observation_seconds,
                    "training_seconds": training_seconds,
                    "reset_seconds": reset_seconds,
                    "reset_candidate_bank_seconds": reset_candidate_bank_seconds,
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
                    "epsilon": float(actor.current_epsilon()),
                    **next_reference_batch.diagnostics(),
                    **actor_metrics,
                    **training_metrics,
                }
                if vector_steps == 1:
                    vector_record["initial_reset_seconds"] = initial_reset_seconds
                    vector_record["initial_observation_seconds"] = (
                        initial_observation_seconds
                    )
                    vector_record.update(
                        {
                            f"initial_{key}": value
                            for key, value in initial_reference_batch.diagnostics().items()
                        }
                    )
                if torch.cuda.is_available():
                    vector_record["cuda_memory_allocated_gb"] = (
                        torch.cuda.memory_allocated(torch_device) / 1024**3
                    )
                vector_stream.write(
                    json.dumps(_jsonable(vector_record), sort_keys=True) + "\n"
                )
                print(json.dumps(_jsonable(vector_record), sort_keys=True), flush=True)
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
                        "epsilon": float(actor.current_epsilon()),
                        "ik_success_rate": (
                            next_reference_batch.diagnostics()[
                                "ik_success_rate"
                            ]
                        ),
                        "selected_base_fraction": actor_metrics.get(
                            "selected_base_fraction"
                        ),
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
                        _run_candidate_q_evaluation(
                            config=config,
                            protocol=protocol,
                            task_spec=task_spec,
                            robotwin_root=robotwin_root,
                            policy=policy,
                            anchor_mapper=anchor_mapper,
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
                        transitions_collected // config.output.checkpoint_every + 1
                    ) * config.output.checkpoint_every

        gradient_updates = _algorithm_update_count(algorithm)
        if gradient_updates != expected_gradient_updates:
            raise RuntimeError(
                "Candidate-Q optimizer count does not match the LIBERO schedule: "
                f"expected {expected_gradient_updates}, got {gradient_updates}"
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
            "rollout_backend": config.rollout.backend,
            "num_envs": num_envs,
            "outer_steps": transition_budget,
            "nominal_low_level_action_steps": (
                transition_budget * execution_horizon
            ),
            "total_simulator_steps": total_simulator_steps,
            "vector_steps": vector_steps,
            "episodes_completed": completed_episodes,
            "successes": completed_successes,
            "evaluations_completed": evaluation_round,
            "success_rate": (
                completed_successes / completed_episodes
                if completed_episodes
                else None
            ),
            "buffer_size": len(buffer),
            "gradient_updates": gradient_updates,
            "elapsed_seconds": elapsed_seconds,
            "transitions_per_second": (
                transition_budget / elapsed_seconds if elapsed_seconds else 0.0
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
            "episodes_completed": completed_episodes,
            "gradient_updates": int(getattr(algorithm, "_n_updates", 0)),
            "elapsed_seconds": time.perf_counter() - run_started,
        }
        _write_json(output_dir / "failure.json", failure)
        wandb_run.finish(summary=failure, exit_code=1)
        raise
    finally:
        if env is not None:
            env.close(clear_cache=True)
