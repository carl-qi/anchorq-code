"""Re-evaluate a saved AnchorQ critic ensemble on RoboTwin.

Loads ``critics.pt`` from a checkpoint directory written by
``robotwin-benchmark train-frs-candidate-q`` (``<run>/checkpoints/step_<N>`` or
``final``) together with that run's ``run_metadata.json``, and evaluates the
training actor: its particle tilt, with adaptive beta/sigma as trained.

Run inside the pinned RoboTwin runtime with ``python -m
robotwin_benchmark.checkpoint_evaluation``; it needs a CUDA device. All
environment execution is delegated to the native vector evaluator. No optimizer
or replay buffer is built. Results go to ``--output``: ``manifest.json``,
``steps.jsonl``, ``episodes.jsonl`` and ``summary.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from .config import load_protocol
from .curobo_kinematics import create_bimanual_cartesian_joint_mapper
from .metadata import checkpoint_files_from_lock, load_runtime_lock, tokenizer_from_lock
from .native_vector_evaluation import _run_native_vector_evaluation, _stack_tensor_observations
from .observation_encoder import create_observation_encoder
from .policy_adapter import LeRobotPi05Policy
from .rl_training import (
    load_rl_training_config,
    make_cartesian_candidate_banks,
    make_critic_observations,
    map_cartesian_joint_references,
    resolve_execution_horizon,
)
from .task_registry import load_task_registry
from .tokenizer import default_tokenizer_path

# Keys of run_metadata.json's training_config that are not RL config fields.
_NON_SCHEMA_KEYS = ("source_path",)
# Options older runs recorded that only affected the removed particle_mode
# "sample"; they are inert for "tilt" and "none" and are dropped on load.
_RETIRED_ALGORITHM_KEYS = ("tilt_backup", "sample_per_cardinal")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


class MicrobatchedReverseFlowPolicy:
    """Bound reverse-flow memory while retaining every reference and its order."""

    def __init__(self, policy, batch_size):
        self._delegate = policy
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError("Reverse-flow batch size must be positive.")

    def __getattr__(self, name):
        return getattr(self._delegate, name)

    def reverse_flow(self, observations, reference_actions, *, num_steps=10):
        if len(observations) != len(reference_actions):
            raise ValueError("Observation/reference batch sizes differ.")
        return np.concatenate([
            self._delegate.reverse_flow(
                observations[start:start + self.batch_size],
                reference_actions[start:start + self.batch_size],
                num_steps=num_steps,
            )
            for start in range(0, len(observations), self.batch_size)
        ], axis=0)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="run_metadata.json of the training run",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="checkpoint directory that contains critics.pt",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument(
        "--seed-start",
        type=int,
        default=9200000,
        help=(
            "first scene seed; the run uses seed-start + 1000 * training seed, "
            "disjoint from the in-training evaluation scenes (9000000+)"
        ),
    )
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument(
        "--reverse-batch-size",
        type=int,
        default=36,
        help="reverse-flow micro-batch size (bounds GPU memory)",
    )
    parser.add_argument(
        "--rollout-step",
        type=int,
        default=16000,
        help="training transitions at the checkpoint; sets any annealed particle sigma",
    )
    parser.add_argument("--protocol", type=Path, default=root / "configs/protocol_model_card.yaml")
    parser.add_argument("--registry", type=Path, default=root / "configs/task_registry.yaml")
    parser.add_argument("--runtime-lock", type=Path, default=root / "runtime/runtime.lock.yaml")
    parser.add_argument(
        "--robotwin-root",
        type=Path,
        default=Path(os.environ.get("ROBOTWIN_ROOT", "/opt/robotwin")),
    )
    parser.add_argument(
        "--base-checkpoint",
        default=None,
        help=(
            "local pi0.5 checkpoint directory; defaults to the protocol's "
            "Hugging Face model at the pinned revision"
        ),
    )
    args = parser.parse_args()
    if (args.output / "steps.jsonl").exists():
        raise FileExistsError(f"Use a fresh output directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    source = json.loads(args.metadata.read_text())
    raw = source["training_config"]
    for key in _NON_SCHEMA_KEYS:
        raw.pop(key, None)
    for key in _RETIRED_ALGORITHM_KEYS:
        raw.get("algorithm", {}).pop(key, None)
    training_seed = int(raw["seed"])
    raw["evaluation"]["num_episodes"] = args.episodes
    raw["evaluation"]["record_video"] = False
    raw["evaluation"]["environment_seed_start"] = args.seed_start + training_seed * 1000
    raw["rollout"]["num_envs"] = args.num_envs
    eval_config_path = args.output / "evaluation_config.yaml"
    eval_config_path.write_text(yaml.safe_dump(raw))
    config = load_rl_training_config(eval_config_path)
    protocol = load_protocol(args.protocol)
    if source["protocol"] != protocol.name:
        raise ValueError("Saved checkpoint protocol and evaluation protocol differ.")
    runtime_lock = load_runtime_lock(args.runtime_lock)
    task = load_task_registry(args.registry)[config.task]
    device = torch.device("cuda")
    torch.set_num_threads(1)
    torch.manual_seed(config.evaluation.environment_seed_start)
    start = time.perf_counter()
    tokenizer = tokenizer_from_lock(runtime_lock)
    policy = MicrobatchedReverseFlowPolicy(LeRobotPi05Policy(
        model_id=args.base_checkpoint or protocol.policy.model_id,
        revision=protocol.revisions.checkpoint,
        device=str(device),
        action_chunk_size=protocol.policy.action_chunk_size,
        inference_steps=protocol.policy.inference_steps,
        compile_model=protocol.policy.compile_model,
        expected_files=checkpoint_files_from_lock(runtime_lock),
        tokenizer_path=default_tokenizer_path(),
        expected_tokenizer=tokenizer["file"],
    ), args.reverse_batch_size)
    encoder = create_observation_encoder(config.observation, policy, str(device))
    critics = torch.load(args.checkpoint / "critics.pt", map_location="cpu", weights_only=False)
    critics = critics.to(device).eval()
    from anchorq.modules.frs_candidate_q.checkpoint_eval import build_checkpoint_actor
    actor = build_checkpoint_actor(
        critics, asdict(config.algorithm), config.anchors.count,
        rollout_step=args.rollout_step, optimized=True,
    ).to(device).eval()
    mapper = create_bimanual_cartesian_joint_mapper(
        robotwin_root=args.robotwin_root,
        task_name=task.name,
        task_config=protocol.simulator.task_config,
        device=str(device),
        max_num_envs=args.num_envs,
        translation_step_m=config.anchors.translation_step_m,
        num_seeds=config.anchors.ik_num_seeds,
        position_threshold_m=config.anchors.ik_position_threshold_m,
        rotation_threshold=config.anchors.ik_rotation_threshold,
    )
    horizon = resolve_execution_horizon(config, protocol)
    metadata = {
        "schema_version": 1, "suite": "robotwin6", "task": task.name,
        "training_seed": training_seed,
        "checkpoint_sha256": file_hash(args.checkpoint / "critics.pt"),
        "source_metadata_sha256": file_hash(args.metadata),
        "rollout_decisions": args.rollout_step,
        "nominal_env_steps": args.rollout_step * horizon,
        "episodes": args.episodes, "num_envs": args.num_envs,
        "requested_reset_seeds": list(range(
            config.evaluation.environment_seed_start,
            config.evaluation.environment_seed_start + args.episodes,
        )),
        "candidate_count": config.anchors.count * (config.algorithm.particle_count + 1),
        "reverse_flow_microbatch_size": args.reverse_batch_size,
        "critic_heads": critics.num_critics,
        "critic_reduction": critics.reduction,
        "rpf_prior_scale": critics.rpf_prior_scale,
        "candidate_shape": list(critics.candidate_shape),
        "observation_contract": encoder.metadata(),
        "gpu": torch.cuda.get_device_name(), "torch_version": torch.__version__,
        "protocol": protocol.name,
        "execution_horizon": horizon,
        "setup_seconds": time.perf_counter() - start,
        "steady_state_discard_vector_calls": 3,
    }
    write_json(args.output / "manifest.json", metadata)
    step_rows = []
    initial_hashes = {}
    initial_robot_state_hashes = {}

    with (args.output / "steps.jsonl").open("w", buffering=1) as step_log, (
        args.output / "episodes.jsonl"
    ).open("w", buffering=1) as episode_log:
        def save_episode(episode):
            episode["initial_observation_sha256"] = initial_hashes[episode["episode_index"]]
            episode["initial_robot_state_sha256"] = initial_robot_state_hashes[episode["episode_index"]]
            episode_log.write(json.dumps(episode) + "\n")
            print(json.dumps(episode), flush=True)

        def build_actions(lanes):
            observations = [lane.observation for lane in lanes]
            for lane in lanes:
                if lane.policy_decisions == 0:
                    state_bytes = np.ascontiguousarray(lane.observation.state).tobytes()
                    initial_robot_state_hashes[lane.episode_index] = hashlib.sha256(state_bytes).hexdigest()
                    digest = hashlib.sha256(state_bytes)
                    for key in sorted(lane.observation.images):
                        digest.update(np.ascontiguousarray(lane.observation.images[key]).tobytes())
                    initial_hashes[lane.episode_index] = digest.hexdigest()
            if not step_rows:
                np.savez_compressed(
                    args.output / "initial_observation.npz",
                    **{
                        f"episode{lane.episode_index}_{key}": value
                        for lane in lanes
                        for key, value in {
                            "robot_state": lane.observation.state,
                            **lane.observation.images,
                        }.items()
                    },
                )
            phase_start = time.perf_counter()
            references = map_cartesian_joint_references(
                mapper, observations, action_horizon=policy.action_chunk_size
            )
            banks = make_cartesian_candidate_banks(
                policy, observations, references.actions, [lane.rng for lane in lanes],
                reverse_flow_steps=config.anchors.reverse_flow_steps,
            )
            candidate_seconds = time.perf_counter() - phase_start
            phase_start = time.perf_counter()
            features = make_critic_observations(observations, banks, observation_encoder=encoder)
            observation_seconds = time.perf_counter() - phase_start
            with torch.inference_mode():
                tensor_obs = _stack_tensor_observations(features, device)
                phase_start = time.perf_counter()
                selected, _ = actor.act(tensor_obs, deterministic=True)
                noise = np.ascontiguousarray(selected.detach().cpu().numpy(), dtype=np.float32)
                actor_seconds = time.perf_counter() - phase_start
                if noise.shape != (len(lanes), policy.action_chunk_size, policy.noise_dim):
                    raise ValueError(f"Unexpected selected-noise shape: {noise.shape}")
            phase_start = time.perf_counter()
            chunks = policy.predict_chunks(observations, noise=noise)
            decode_seconds = time.perf_counter() - phase_start
            timing = {
                "candidate_bank_seconds": candidate_seconds,
                "observation_seconds": observation_seconds,
                "actor_seconds": actor_seconds,
                "policy_inference_seconds": decode_seconds,
            }
            row = {
                "vector_call": len(step_rows) + 1,
                "num_active_envs": len(lanes),
                "episode_indices": [lane.episode_index for lane in lanes],
                "environment_seeds": [lane.environment_seed for lane in lanes],
                "episode_decisions": [lane.policy_decisions for lane in lanes],
                "selected_latent_norm": float(np.linalg.norm(noise, axis=(1, 2)).mean()),
                # The anchor-only actor (particle_count 0) reports no diagnostics.
                **timing, **(actor.last_diagnostics() if hasattr(actor, "last_diagnostics") else {}),
            }
            step_log.write(json.dumps(row) + "\n")
            step_rows.append(row)
            if len(step_rows) == 1:
                np.savez_compressed(
                    args.output / "profile_observation.npz",
                    **{key: value.detach().cpu().numpy() for key, value in tensor_obs.items()},
                )
            return np.ascontiguousarray(chunks[:, :horizon], dtype=np.float32), timing

        torch.cuda.reset_peak_memory_stats()
        # RoboTwin's motion solvers use autograd during scene setup and stepping.
        # Keep inference_mode confined to the actor and VLA forward calls.
        metrics, episodes, timing = _run_native_vector_evaluation(
            config=config, protocol=protocol, task_spec=task,
            robotwin_root=args.robotwin_root, policy=policy, evaluation_round=1,
            video_dir=None, action_builder=build_actions,
            execution_horizon_override=horizon,
            episode_sink=save_episode,
        )
    successes = sum(int(row["success"]) for row in episodes)
    steady = step_rows[3:] or step_rows
    summary = {
        "status": "completed", "suite": "robotwin6", "task": task.name,
        "training_seed": training_seed,
        "episodes": len(episodes), "successes": successes,
        "success_rate": successes / len(episodes),
        "metrics": metrics, "timing": timing,
        "completions_per_hour_parallel": successes * 3600 / timing["elapsed_seconds"],
        "throughput_denominator": "elapsed makespan, including simulator setup and resets",
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "steady_state_mean_seconds_per_vector_call": {
            key: float(np.mean([row[key] for row in steady]))
            for key in ("candidate_bank_seconds", "observation_seconds", "actor_seconds", "policy_inference_seconds")
        },
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
