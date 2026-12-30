"""Command-line interface for the RoboTwin 2.0 benchmark.

Commands train AnchorQ (``train-frs-candidate-q``; FRS Candidate-Q is AnchorQ's
code name) and DSRL (``train-dsrl``), evaluate the base pi0.5 policy
(``evaluate``), and validate the benchmark configuration and list its tasks.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import random
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from .config import ConfigurationError, ProtocolConfig, load_protocol
from .metadata import (
    checkpoint_files_from_lock,
    collect_run_metadata,
    ensure_run_metadata,
    git_revision,
    load_runtime_lock,
    tokenizer_from_lock,
    validate_static_configuration,
    verify_git_revision,
)
from .results import (
    append_episode,
    completed_episode_keys,
    load_episode_records,
    summarize_records,
    write_summaries,
)
from .task_registry import TaskRegistry, TaskSpec, load_task_registry
from .tokenizer import default_tokenizer_path
from .types import CAMERA_NAMES, EpisodeSpec, RobotObservation

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = BENCHMARK_ROOT / "configs" / "protocol_model_card.yaml"
DEFAULT_REGISTRY = BENCHMARK_ROOT / "configs" / "task_registry.yaml"
DEFAULT_RUNTIME_LOCK = BENCHMARK_ROOT / "runtime" / "runtime.lock.yaml"
# AnchorQ (adaptive beta and sigma), the main RoboTwin configuration.
DEFAULT_RL_CONFIG = (
    BENCHMARK_ROOT
    / "configs"
    / "rl_frs_candidate_q_product37_adabeta_adasigma_p10_500k_envsteps.yaml"
)
DEFAULT_DSRL_CONFIG = (
    BENCHMARK_ROOT / "configs" / "rl_dsrl_kl_e32_500k_envsteps.yaml"
)
DEFAULT_ARTIFACTS = Path(os.environ.get("ROBOTWIN_ARTIFACTS", BENCHMARK_ROOT / "artifacts"))


def _positive_int_arg(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _nonnegative_int_arg(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be a non-negative integer")
    return parsed


def _json_print(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def _load_configuration(
    args: argparse.Namespace,
) -> tuple[ProtocolConfig, TaskRegistry, dict[str, Any]]:
    protocol = load_protocol(args.protocol)
    registry = load_task_registry(args.registry)
    runtime_lock = load_runtime_lock(args.runtime_lock)
    validate_static_configuration(protocol, registry, runtime_lock)
    return protocol, registry, runtime_lock


def _requested_tasks(
    args: argparse.Namespace,
    registry: TaskRegistry,
) -> list[TaskSpec]:
    requested = None if getattr(args, "all_tasks", False) else getattr(args, "tasks", None)
    if requested is None and not getattr(args, "all_tasks", False):
        raise ConfigurationError("Pass --tasks TASK [TASK ...] or --all-tasks")
    return registry.resolve(requested)


def _validate_checkout_if_present(
    path: str | Path | None,
    expected: str,
    label: str,
) -> None:
    if path is None:
        return
    source = Path(path)
    if not source.exists():
        raise ConfigurationError(f"{label} root does not exist: {source}")
    verify_git_revision(source, expected, label)


def _validate_local_checkpoint(
    path_or_id: str,
    expected: str,
    expected_files: dict[str, dict[str, Any]] | None = None,
) -> None:
    path = Path(path_or_id).expanduser()
    if not path.exists():
        return
    revision = git_revision(path)
    if revision is not None and revision != expected:
        raise ConfigurationError(f"Checkpoint checkout must be {expected}, found {revision} at {path}")
    if expected_files is not None:
        from .policy_adapter import verify_checkpoint_files

        verify_checkpoint_files(path, expected_files)


def command_validate_config(args: argparse.Namespace) -> int:
    protocol, registry, runtime_lock = _load_configuration(args)
    if args.robotwin_root:
        verify_git_revision(args.robotwin_root, protocol.revisions.robotwin, "RoboTwin")
    if args.lerobot_root:
        verify_git_revision(args.lerobot_root, protocol.revisions.lerobot, "LeRobot")
    _validate_local_checkpoint(
        args.checkpoint or protocol.policy.model_id,
        protocol.revisions.checkpoint,
        checkpoint_files_from_lock(runtime_lock),
    )
    _json_print(
        {
            "valid": True,
            "protocol": protocol.name,
            "tasks": len(registry.tasks),
            "revisions": {
                "robotwin": protocol.revisions.robotwin,
                "lerobot": protocol.revisions.lerobot,
                "checkpoint": protocol.revisions.checkpoint,
            },
            "base_image": runtime_lock["base_image"],
        }
    )
    return 0


def command_list_tasks(args: argparse.Namespace) -> int:
    _, registry, _ = _load_configuration(args)
    tasks = registry.resolve(args.tasks)
    if args.json:
        _json_print([{"name": task.name, "step_limit": task.step_limit} for task in tasks])
    else:
        print("task\tlimit")
        for task in tasks:
            print(f"{task.name}\t{task.step_limit}")
    return 0


def _configure_evaluation_runtime(
    *,
    seed: int,
    cudnn_benchmark: bool,
    allow_tf32: bool,
) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32


def _make_policy(
    protocol: ProtocolConfig,
    runtime_lock: dict[str, Any],
    *,
    checkpoint: str | None,
    device: str | None,
):
    from .policy_adapter import LeRobotPi05Policy

    model_id = checkpoint or protocol.policy.model_id
    expected_files = checkpoint_files_from_lock(runtime_lock)
    tokenizer = tokenizer_from_lock(runtime_lock)
    _validate_local_checkpoint(model_id, protocol.revisions.checkpoint)
    return LeRobotPi05Policy(
        model_id=model_id,
        revision=protocol.revisions.checkpoint,
        device=device or protocol.policy.device,
        action_chunk_size=protocol.policy.action_chunk_size,
        inference_steps=protocol.policy.inference_steps,
        compile_model=protocol.policy.compile_model,
        expected_files=expected_files,
        tokenizer_path=default_tokenizer_path(),
        expected_tokenizer=tokenizer["file"],
    )


def command_policy_smoke(args: argparse.Namespace) -> int:
    protocol, _, runtime_lock = _load_configuration(args)
    _validate_checkout_if_present(
        args.lerobot_root,
        protocol.revisions.lerobot,
        "LeRobot",
    )
    _configure_evaluation_runtime(
        seed=args.seed,
        cudnn_benchmark=protocol.policy.cudnn_benchmark,
        allow_tf32=protocol.policy.allow_tf32,
    )
    started = time.perf_counter()
    policy = _make_policy(
        protocol,
        runtime_lock,
        checkpoint=args.checkpoint,
        device=args.device,
    )
    observation = RobotObservation(
        images={name: np.zeros((240, 320, 3), dtype=np.uint8) for name in CAMERA_NAMES},
        state=np.zeros(14, dtype=np.float32),
        instruction=args.instruction,
    )
    noise = np.random.default_rng(args.seed).standard_normal(
        (policy.action_chunk_size, policy.noise_dim),
        dtype=np.float32,
    )
    policy.reset()
    inference_started = time.perf_counter()
    actions = policy.predict_chunk(observation, noise=noise)
    _json_print(
        {
            "checkpoint_path": str(policy.checkpoint_path),
            "tokenizer_path": str(policy.tokenizer_path),
            "shape": list(actions.shape),
            "dtype": str(actions.dtype),
            "finite": bool(np.isfinite(actions).all()),
            "minimum": float(actions.min()),
            "maximum": float(actions.max()),
            "mean": float(actions.mean()),
            "inference_seconds": time.perf_counter() - inference_started,
            "total_seconds": time.perf_counter() - started,
        }
    )
    return 0


def command_train_frs_candidate_q(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from .native_vector_env import SERIAL_BACKEND
    from .rl_training import (
        RLConfigurationError,
        load_rl_training_config,
        run_frs_candidate_q_training,
    )

    protocol, registry, runtime_lock = _load_configuration(args)
    training_config = load_rl_training_config(args.training_config)
    if args.task is not None:
        training_config = replace(training_config, task=args.task)
    if args.seed is not None:
        training_config = replace(training_config, seed=args.seed)
    if args.run_name is not None:
        training_config = replace(training_config, name=args.run_name)
    if args.environment_seed_start is not None:
        training_config = replace(
            training_config,
            environment_seed_start=args.environment_seed_start,
        )
    if args.checkpoint_every is not None:
        training_config = replace(
            training_config,
            output=replace(
                training_config.output,
                checkpoint_every=args.checkpoint_every,
            ),
        )
    if (
        args.eval_frequency is not None
        or args.eval_episodes is not None
        or args.eval_seed_start is not None
    ):
        training_config = replace(
            training_config,
            evaluation=replace(
                training_config.evaluation,
                frequency=(
                    args.eval_frequency
                    if args.eval_frequency is not None
                    else training_config.evaluation.frequency
                ),
                num_episodes=(
                    args.eval_episodes
                    if args.eval_episodes is not None
                    else training_config.evaluation.num_episodes
                ),
                environment_seed_start=(
                    args.eval_seed_start
                    if args.eval_seed_start is not None
                    else training_config.evaluation.environment_seed_start
                ),
            ),
        )
    if args.rollout_backend is not None or args.num_envs is not None:
        backend = args.rollout_backend or training_config.rollout.backend
        num_envs = (
            args.num_envs
            if args.num_envs is not None
            else (1 if backend == SERIAL_BACKEND else training_config.rollout.num_envs)
        )
        if backend == SERIAL_BACKEND and num_envs != 1:
            raise RLConfigurationError(
                "rollout backend 'serial' requires --num-envs 1"
            )
        training_config = replace(
            training_config,
            rollout=replace(
                training_config.rollout,
                backend=backend,
                num_envs=num_envs,
            ),
        )
    task_spec = registry[training_config.task]

    _validate_checkout_if_present(
        args.robotwin_root,
        protocol.revisions.robotwin,
        "RoboTwin",
    )
    _validate_checkout_if_present(
        args.lerobot_root,
        protocol.revisions.lerobot,
        "LeRobot",
    )
    _validate_local_checkpoint(
        args.checkpoint or protocol.policy.model_id,
        protocol.revisions.checkpoint,
        checkpoint_files_from_lock(runtime_lock),
    )
    _configure_evaluation_runtime(
        seed=training_config.seed,
        cudnn_benchmark=protocol.policy.cudnn_benchmark,
        allow_tf32=protocol.policy.allow_tf32,
    )
    output_dir = run_frs_candidate_q_training(
        config=training_config,
        protocol=protocol,
        task_spec=task_spec,
        runtime_lock=runtime_lock,
        robotwin_root=args.robotwin_root,
        checkpoint=args.checkpoint,
        device=args.device or protocol.policy.device,
        output_root=args.output_dir,
        total_outer_steps=args.steps,
    )
    _json_print({"status": "completed", "output_dir": str(output_dir)})
    return 0


def command_train_dsrl(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from .dsrl_training import (
        DSRLConfigurationError,
        load_dsrl_training_config,
        run_dsrl_training,
    )
    from .native_vector_env import NATIVE_VECTOR_BACKEND

    protocol, registry, runtime_lock = _load_configuration(args)
    training_config = load_dsrl_training_config(args.training_config)
    if args.task is not None:
        training_config = replace(training_config, task=args.task)
    if args.seed is not None:
        training_config = replace(training_config, seed=args.seed)
    if args.run_name is not None:
        training_config = replace(training_config, name=args.run_name)
    if args.environment_seed_start is not None:
        training_config = replace(
            training_config,
            environment_seed_start=args.environment_seed_start,
        )
    if args.checkpoint_every is not None:
        training_config = replace(
            training_config,
            output=replace(
                training_config.output,
                checkpoint_every=args.checkpoint_every,
            ),
        )
    if (
        args.eval_frequency is not None
        or args.eval_episodes is not None
        or args.eval_seed_start is not None
    ):
        training_config = replace(
            training_config,
            evaluation=replace(
                training_config.evaluation,
                frequency=(
                    args.eval_frequency
                    if args.eval_frequency is not None
                    else training_config.evaluation.frequency
                ),
                num_episodes=(
                    args.eval_episodes
                    if args.eval_episodes is not None
                    else training_config.evaluation.num_episodes
                ),
                environment_seed_start=(
                    args.eval_seed_start
                    if args.eval_seed_start is not None
                    else training_config.evaluation.environment_seed_start
                ),
            ),
        )
    if args.rollout_backend is not None or args.num_envs is not None:
        backend = args.rollout_backend or training_config.rollout.backend
        if backend != NATIVE_VECTOR_BACKEND:
            raise DSRLConfigurationError(
                "RoboTwin DSRL requires rollout backend 'robotwin_native'"
            )
        training_config = replace(
            training_config,
            rollout=replace(
                training_config.rollout,
                backend=backend,
                num_envs=(
                    args.num_envs
                    if args.num_envs is not None
                    else training_config.rollout.num_envs
                ),
            ),
        )
    task_spec = registry[training_config.task]

    _validate_checkout_if_present(
        args.robotwin_root,
        protocol.revisions.robotwin,
        "RoboTwin",
    )
    _validate_checkout_if_present(
        args.lerobot_root,
        protocol.revisions.lerobot,
        "LeRobot",
    )
    _validate_local_checkpoint(
        args.checkpoint or protocol.policy.model_id,
        protocol.revisions.checkpoint,
        checkpoint_files_from_lock(runtime_lock),
    )
    _configure_evaluation_runtime(
        seed=training_config.seed,
        cudnn_benchmark=protocol.policy.cudnn_benchmark,
        allow_tf32=protocol.policy.allow_tf32,
    )
    output_dir = run_dsrl_training(
        config=training_config,
        protocol=protocol,
        task_spec=task_spec,
        runtime_lock=runtime_lock,
        robotwin_root=args.robotwin_root,
        checkpoint=args.checkpoint,
        device=args.device or protocol.policy.device,
        output_root=args.output_dir,
        total_outer_steps=args.steps,
    )
    _json_print({"status": "completed", "output_dir": str(output_dir)})
    return 0


def _episode_specs(protocol: ProtocolConfig, count: int) -> list[EpisodeSpec]:
    return [
        EpisodeSpec(
            seed=protocol.seeds.start + index,
            episode_index=index,
            inference_seed=(protocol.seeds.start + index + protocol.seeds.policy_seed_offset) % (2**32),
        )
        for index in range(count)
    ]


def _release_evaluation_task_locks(locks: Iterable[Any]) -> None:
    for lock in reversed(list(locks)):
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


def _acquire_evaluation_task_locks(task_roots: Iterable[Path]) -> list[Any]:
    """Hold one nonblocking process lock for every requested task."""
    locks: list[Any] = []
    try:
        for task_root in sorted(task_roots):
            task_root.mkdir(parents=True, exist_ok=True)
            lock_path = task_root / ".evaluation.lock"
            lock = lock_path.open("a", encoding="utf-8")
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                lock.close()
                raise ConfigurationError(
                    f"Another evaluator already owns task output {task_root}"
                ) from exc
            locks.append(lock)
    except BaseException:
        _release_evaluation_task_locks(locks)
        raise
    return locks


def _validate_vector_evaluation(
    protocol: ProtocolConfig,
    *,
    num_envs: int,
    videos: int,
) -> None:
    if num_envs == 1:
        return
    if videos:
        raise ConfigurationError("Vector evaluation does not yet support --videos")

    incompatible = []
    if protocol.simulator.task_config != "demo_clean":
        incompatible.append("simulator.task_config=demo_clean")
    if protocol.simulator.robotwin_eval_mode:
        incompatible.append("simulator.robotwin_eval_mode=false")
    if protocol.seeds.mode != "sequential":
        incompatible.append("seeds.mode=sequential")
    if protocol.instructions.mode != "task_name":
        incompatible.append("instructions.mode=task_name")
    if incompatible:
        requirements = ", ".join(incompatible)
        raise ConfigurationError(
            "Vector evaluation uses LeRobot's native RoboTwin wrapper and requires "
            f"{requirements}; use --num-envs 1 for this protocol"
        )


def _base_pi05_eval_metrics(summary: dict[str, Any]) -> dict[str, int | float]:
    episodes = int(summary.get("episodes", 0))
    successes = int(summary.get("successes", 0))
    metrics: dict[str, int | float] = {
        "num_eval_episodes": episodes,
    }
    if episodes <= 0 or summary.get("errors", 0):
        return metrics

    success_rate = successes / episodes
    metrics.update(
        {
            "avg_reward": success_rate,
            "std_reward": math.sqrt(success_rate * (1.0 - success_rate)),
            "min_reward": float(successes == episodes),
            "max_reward": float(successes > 0),
            "success_rate": success_rate,
        }
    )
    mean_policy_decisions = summary.get("mean_policy_decisions")
    if mean_policy_decisions is not None:
        metrics["avg_steps"] = float(mean_policy_decisions)
    return metrics


def command_evaluate(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from .env_adapter import (
        RoboTwinEnvironment,
        create_lerobot_vector_environment,
    )
    from .evaluator import run_episode, run_vector_episodes
    from .wandb_logging import create_wandb_run

    protocol, registry, runtime_lock = _load_configuration(args)
    if args.seed_start is not None:
        protocol = replace(
            protocol,
            seeds=replace(protocol.seeds, start=args.seed_start),
        )
    _validate_vector_evaluation(
        protocol,
        num_envs=args.num_envs,
        videos=args.videos,
    )
    runtime_seed = (
        args.runtime_seed
        if args.runtime_seed is not None
        else protocol.seeds.start
    )
    _configure_evaluation_runtime(
        seed=runtime_seed,
        cudnn_benchmark=protocol.policy.cudnn_benchmark,
        allow_tf32=protocol.policy.allow_tf32,
    )
    verify_git_revision(args.robotwin_root, protocol.revisions.robotwin, "RoboTwin")
    _validate_checkout_if_present(
        args.lerobot_root,
        protocol.revisions.lerobot,
        "LeRobot",
    )
    tasks = _requested_tasks(args, registry)
    wandb_enabled = (
        os.environ.get("ROBOTWIN_WANDB_ENABLED", "").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    if wandb_enabled and len(tasks) != 1:
        raise ConfigurationError(
            "W&B evaluation jobs must contain exactly one task"
        )
    output_root = Path(args.output_dir) / protocol.name / args.split
    task_locks = _acquire_evaluation_task_locks(
        output_root / task.name for task in tasks
    )
    policy = _make_policy(
        protocol,
        runtime_lock,
        checkpoint=args.checkpoint,
        device=args.device,
    )
    had_errors = False

    for task in tasks:
        task_root = output_root / task.name
        step_limit = protocol.simulator.resolve_step_limit(task.step_limit)
        result_path = task_root / "episodes.jsonl"
        specs = _episode_specs(protocol, args.episodes or (1 if args.split == "smoke" else 25))
        rollout_backend = (
            "lerobot_async_vector"
            if args.num_envs > 1
            else "direct_serial"
        )
        metadata = collect_run_metadata(
            protocol=protocol,
            registry=registry,
            runtime_lock_path=args.runtime_lock,
            robotwin_root=args.robotwin_root,
            checkpoint_path=policy.checkpoint_path,
            task=task.name,
            split=args.split,
            num_episodes=len(specs),
            runtime_seed=runtime_seed,
            run_seed=args.seed,
            step_limit=step_limit,
            native_task_step_limit=task.step_limit,
            execution_backend=rollout_backend,
            num_envs=args.num_envs,
        )
        ensure_run_metadata(task_root / "run_metadata.json", metadata)
        wandb_run = create_wandb_run(
            run_name=(
                args.run_name
                or f"{protocol.name}_{task.name}_{args.split}_seed{args.seed}"
            ),
            task=task.name,
            output_dir=task_root,
            config={
                "seed": args.seed,
                "protocol": protocol.name,
                "policy": {
                    "model_id": protocol.policy.model_id,
                    "action_chunk_size": protocol.policy.action_chunk_size,
                    "execution_horizon": protocol.policy.execution_horizon,
                    "inference_steps": protocol.policy.inference_steps,
                    "noise_mode": protocol.policy.noise_mode,
                },
                "evaluation": {
                    "split": args.split,
                    "num_episodes": len(specs),
                    "environment_seed_start": protocol.seeds.start,
                    "runtime_seed": runtime_seed,
                },
            },
            transition_budget=len(specs),
            rollout_backend=rollout_backend,
            num_envs=args.num_envs,
            algorithm_name="base_pi05",
        )
        wandb_run.set_step_counts(
            total_env_steps=0,
            total_chunk_steps=0,
        )
        previous = load_episode_records([result_path])
        completed = completed_episode_keys(previous)

        pending = [
            spec
            for spec in specs
            if (protocol.name, task.name, args.split, spec.episode_index) not in completed
        ]
        if args.num_envs > 1:

            def record_result(result, path=result_path):
                append_episode(path, result)
                print(json.dumps(result.to_json(), sort_keys=True), flush=True)

            def record_timing(timing):
                print(json.dumps(timing, sort_keys=True), flush=True)

            vector_results = run_vector_episodes(
                make_env=lambda lanes, task_name=task.name, task_step_limit=step_limit: (
                    create_lerobot_vector_environment(
                        robotwin_root=args.robotwin_root,
                        task_name=task_name,
                        num_envs=lanes,
                        step_limit=task_step_limit,
                    )
                ),
                policy=policy,
                specs=pending,
                reserved_scene_seeds=(
                    {spec.seed for spec in specs}
                    | {record["seed"] for record in previous if record["status"] == "completed"}
                ),
                num_envs=args.num_envs,
                protocol=protocol.name,
                task=task.name,
                split=args.split,
                step_limit=step_limit,
                execution_horizon=protocol.policy.execution_horizon,
                noise_mode=protocol.policy.noise_mode,
                on_result=record_result,
                timing_callback=record_timing,
            )
            had_errors |= any(
                result.status != "completed" for result in vector_results
            )
        else:
            environment = RoboTwinEnvironment(
                robotwin_root=args.robotwin_root,
                task_name=task.name,
                task_config=protocol.simulator.task_config,
                step_limit=step_limit,
                native_step_limit=task.step_limit,
                robotwin_eval_mode=protocol.simulator.robotwin_eval_mode,
                instructions=protocol.instructions,
                instruction_seed_offset=protocol.seeds.instruction_seed_offset,
            )
            for position, spec in enumerate(pending):
                clear_cache = (
                    (position + 1) % protocol.simulator.clear_cache_frequency == 0
                    or position + 1 == len(pending)
                )
                video_path = (
                    task_root / "videos" / f"seed_{spec.seed}.mp4"
                    if position < args.videos
                    else None
                )
                result = run_episode(
                    env=environment,
                    policy=policy,
                    protocol=protocol.name,
                    task=task.name,
                    split=args.split,
                    seed=spec.seed,
                    episode_index=spec.episode_index,
                    inference_seed=spec.inference_seed,
                    execution_horizon=protocol.policy.execution_horizon,
                    noise_mode=protocol.policy.noise_mode,
                    episode_info=spec.episode_info,
                    video_path=video_path,
                    clear_cache_on_close=clear_cache,
                )
                append_episode(result_path, result)
                print(json.dumps(result.to_json(), sort_keys=True), flush=True)
                had_errors |= result.status != "completed"

        summaries = summarize_records(load_episode_records([result_path]))
        write_summaries(summaries, task_root)
        if len(summaries) != 1:
            failure = {
                "algorithm": "base_pi05",
                "task": task.name,
                "seed": args.seed,
                "status": "invalid_summary",
            }
            wandb_run.finish(summary=failure, exit_code=1)
            raise RuntimeError(
                f"Expected one summary for {task.name}, got {len(summaries)}"
            )
        summary = summaries[0]
        eval_metrics = _base_pi05_eval_metrics(summary)
        wandb_run.log(eval_metrics, prefix="eval")
        task_had_errors = int(summary.get("errors", 0)) > 0
        had_errors |= task_had_errors
        success_rate = summary.get("success_rate")
        wandb_run.finish(
            summary={
                "algorithm": "base_pi05",
                "task": task.name,
                "seed": args.seed,
                "episodes": int(summary.get("episodes", 0)),
                "errors": int(summary.get("errors", 0)),
                "success_rate": success_rate,
                "eval/success_rate": success_rate,
            },
            exit_code=int(task_had_errors),
        )
    _release_evaluation_task_locks(task_locks)
    return int(had_errors)


def _add_config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--runtime-lock", type=Path, default=DEFAULT_RUNTIME_LOCK)


def _add_task_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--tasks", nargs="+")
    group.add_argument("--all-tasks", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robotwin-benchmark",
        description=(
            "RoboTwin 2.0 benchmark: AnchorQ and DSRL training, pi0.5 "
            "evaluation on six tasks"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-config")
    _add_config_arguments(validate)
    validate.add_argument("--robotwin-root", type=Path)
    validate.add_argument("--lerobot-root", type=Path)
    validate.add_argument("--checkpoint")
    validate.set_defaults(handler=command_validate_config)

    list_tasks = subparsers.add_parser("list-tasks")
    _add_config_arguments(list_tasks)
    list_tasks.add_argument("--tasks", nargs="+")
    list_tasks.add_argument("--json", action="store_true")
    list_tasks.set_defaults(handler=command_list_tasks)

    policy_smoke = subparsers.add_parser("policy-smoke")
    _add_config_arguments(policy_smoke)
    policy_smoke.add_argument("--checkpoint")
    policy_smoke.add_argument("--device")
    policy_smoke.add_argument("--lerobot-root", type=Path)
    policy_smoke.add_argument("--seed", type=_nonnegative_int_arg, default=0)
    policy_smoke.add_argument(
        "--instruction",
        default="handover the microphone",
    )
    policy_smoke.set_defaults(handler=command_policy_smoke)

    evaluate = subparsers.add_parser("evaluate")
    _add_config_arguments(evaluate)
    _add_task_arguments(evaluate)
    evaluate.add_argument(
        "--robotwin-root",
        type=Path,
        default=Path(os.environ.get("ROBOTWIN_ROOT", "/opt/robotwin")),
    )
    evaluate.add_argument(
        "--lerobot-root",
        type=Path,
        default=(Path(os.environ["LEROBOT_ROOT"]) if "LEROBOT_ROOT" in os.environ else None),
    )
    evaluate.add_argument("--checkpoint")
    evaluate.add_argument("--device")
    evaluate.add_argument(
        "--seed",
        type=_nonnegative_int_arg,
        default=0,
        help="Run identity recorded in W&B; does not select simulator scenes",
    )
    evaluate.add_argument("--run-name")
    evaluate.add_argument(
        "--seed-start",
        type=_nonnegative_int_arg,
        help="Override the protocol's first sequential simulator seed",
    )
    evaluate.add_argument(
        "--runtime-seed",
        type=_nonnegative_int_arg,
        help="Override Python/NumPy/Torch RNG seeding independently of scene seeds",
    )
    evaluate.add_argument(
        "--split",
        choices=("reproduction", "smoke"),
        default="reproduction",
    )
    evaluate.add_argument("--episodes", type=_positive_int_arg)
    evaluate.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS / "runs",
    )
    evaluate.add_argument(
        "--num-envs",
        type=_positive_int_arg,
        default=1,
        help="parallel RoboTwin simulators; values above 1 use LeRobot AsyncVectorEnv",
    )
    evaluate.add_argument("--videos", type=_nonnegative_int_arg, default=0)
    evaluate.set_defaults(handler=command_evaluate)

    train_candidate_q = subparsers.add_parser("train-frs-candidate-q")
    _add_config_arguments(train_candidate_q)
    train_candidate_q.add_argument(
        "--training-config",
        type=Path,
        default=DEFAULT_RL_CONFIG,
    )
    train_candidate_q.add_argument("--task")
    train_candidate_q.add_argument("--seed", type=_nonnegative_int_arg)
    train_candidate_q.add_argument("--run-name")
    train_candidate_q.add_argument(
        "--environment-seed-start",
        type=_nonnegative_int_arg,
    )
    train_candidate_q.add_argument("--steps", type=_positive_int_arg)
    train_candidate_q.add_argument(
        "--checkpoint-every",
        type=_positive_int_arg,
    )
    train_candidate_q.add_argument(
        "--eval-frequency",
        type=_nonnegative_int_arg,
    )
    train_candidate_q.add_argument(
        "--eval-episodes",
        type=_positive_int_arg,
    )
    train_candidate_q.add_argument(
        "--eval-seed-start",
        type=_nonnegative_int_arg,
    )
    train_candidate_q.add_argument(
        "--rollout-backend",
        choices=("serial", "robotwin_native"),
    )
    train_candidate_q.add_argument(
        "--num-envs",
        type=_positive_int_arg,
        help="RoboTwin lanes (the AnchorQ configs use 4)",
    )
    train_candidate_q.add_argument(
        "--robotwin-root",
        type=Path,
        default=Path(os.environ.get("ROBOTWIN_ROOT", "/opt/robotwin")),
    )
    train_candidate_q.add_argument(
        "--lerobot-root",
        type=Path,
        default=(Path(os.environ["LEROBOT_ROOT"]) if "LEROBOT_ROOT" in os.environ else None),
    )
    train_candidate_q.add_argument("--checkpoint")
    train_candidate_q.add_argument("--device")
    train_candidate_q.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS / "rl",
    )
    train_candidate_q.set_defaults(handler=command_train_frs_candidate_q)

    train_dsrl = subparsers.add_parser("train-dsrl")
    _add_config_arguments(train_dsrl)
    train_dsrl.add_argument(
        "--training-config",
        type=Path,
        default=DEFAULT_DSRL_CONFIG,
    )
    train_dsrl.add_argument("--task")
    train_dsrl.add_argument("--seed", type=_nonnegative_int_arg)
    train_dsrl.add_argument("--run-name")
    train_dsrl.add_argument(
        "--environment-seed-start",
        type=_nonnegative_int_arg,
    )
    train_dsrl.add_argument("--steps", type=_positive_int_arg)
    train_dsrl.add_argument(
        "--checkpoint-every",
        type=_positive_int_arg,
    )
    train_dsrl.add_argument(
        "--eval-frequency",
        type=_nonnegative_int_arg,
    )
    train_dsrl.add_argument(
        "--eval-episodes",
        type=_positive_int_arg,
    )
    train_dsrl.add_argument(
        "--eval-seed-start",
        type=_nonnegative_int_arg,
    )
    train_dsrl.add_argument(
        "--rollout-backend",
        choices=("robotwin_native",),
    )
    train_dsrl.add_argument(
        "--num-envs",
        type=_positive_int_arg,
        help="RoboTwin lanes (the DSRL config uses 8)",
    )
    train_dsrl.add_argument(
        "--robotwin-root",
        type=Path,
        default=Path(os.environ.get("ROBOTWIN_ROOT", "/opt/robotwin")),
    )
    train_dsrl.add_argument(
        "--lerobot-root",
        type=Path,
        default=(
            Path(os.environ["LEROBOT_ROOT"])
            if "LEROBOT_ROOT" in os.environ
            else None
        ),
    )
    train_dsrl.add_argument("--checkpoint")
    train_dsrl.add_argument("--device")
    train_dsrl.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS / "rl",
    )
    train_dsrl.set_defaults(handler=command_train_dsrl)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (ConfigurationError, FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    sys.exit(main())
