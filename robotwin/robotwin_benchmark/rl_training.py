"""RoboTwin-specific AnchorQ (FRS Candidate-Q) training.

The reusable Candidate-Q algorithm, critics, particle actor and replay buffer
live in the ``anchorq`` package. This module owns only the RoboTwin
observation, latent-anchor, rollout, and artifact contracts needed to train it
against the pinned LeRobot PI0.5 policy.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .cartesian_anchors import (
    CANDIDATE_COUNT,
    CANDIDATE_LABELS,
    DIRECTION_LABELS,
    DIRECTIONS_PER_ARM,
    BimanualCartesianJointMapper,
    CartesianJointReferenceBatch,
)
from .curobo_kinematics import create_bimanual_cartesian_joint_mapper
from .env_adapter import RoboTwinEnvironment
from .evaluator import VideoRecorder
from .metadata import checkpoint_files_from_lock, tokenizer_from_lock
from .native_vector_env import NATIVE_VECTOR_BACKEND, SERIAL_BACKEND, VECTOR_BACKENDS
from .observation_encoder import (
    DINO_EMBEDDING_DIM,
    DINO_EMBEDDING_KEY,
    DINO_MODEL_ID,
    DINO_MODEL_REVISION,
    ROBOT_STATE_NORMALIZATION,
    create_observation_encoder,
)
from .policy_adapter import LeRobotPi05Policy
from .tokenizer import default_tokenizer_path
from .types import (
    ACTION_DIM,
    EnvironmentStep,
    RobotObservation,
    bellman_done,
    training_reward,
)
from .wandb_logging import create_wandb_run

CANDIDATE_BANK_KEY = "frs_z_candidates"
ANCHOR_MODE = "bimanual_cartesian_ik_absolute_joint_reverse_flow"


class RLConfigurationError(ValueError):
    """Raised when the benchmark RL configuration is inconsistent."""


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RLConfigurationError(f"{name} must be a mapping")
    return value


def _field_names(schema: type, *, exclude: Iterable[str] = ()) -> frozenset[str]:
    """Keys a YAML section may contain: the fields of its config dataclass."""
    excluded = set(exclude)
    return frozenset(
        field.name for field in fields(schema) if field.name not in excluded
    )


def _reject_unknown_keys(
    section: dict[str, Any],
    allowed: Iterable[str],
    name: str,
    *,
    error: type[ValueError] = RLConfigurationError,
) -> None:
    """Fail on keys the schema does not define instead of ignoring them.

    A misspelled or unsupported key would otherwise load without effect and
    silently change the experiment.
    """
    allowed_keys = set(allowed)
    unknown = sorted(str(key) for key in section if key not in allowed_keys)
    if unknown:
        raise error(
            f"{name} has unknown key(s) {unknown}; allowed keys: "
            f"{sorted(allowed_keys)}"
        )


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RLConfigurationError(f"{name} must be an integer >= {minimum}")
    return value


def _positive_float(value: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool):
        raise RLConfigurationError(f"{name} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise RLConfigurationError(f"{name} must be numeric") from exc
    lower_ok = result >= 0.0 if allow_zero else result > 0.0
    if not lower_ok or not np.isfinite(result):
        comparator = ">=" if allow_zero else ">"
        raise RLConfigurationError(f"{name} must be finite and {comparator} 0")
    return result


def _probability(value: Any, name: str) -> float:
    result = _positive_float(value, name, allow_zero=True)
    if result > 1.0:
        raise RLConfigurationError(f"{name} must be <= 1")
    return result


@dataclass(frozen=True)
class AnchorConfig:
    mode: str
    count: int
    translation_step_m: float
    reverse_flow_steps: int
    ik_num_seeds: int
    ik_position_threshold_m: float
    ik_rotation_threshold: float


@dataclass(frozen=True)
class ObservationConfig:
    dinov2_model: str
    dinov2_revision: str
    robot_state_normalization: str


@dataclass(frozen=True)
class RolloutConfig:
    backend: str
    num_envs: int


@dataclass(frozen=True)
class EvaluationConfig:
    frequency: int
    num_episodes: int
    environment_seed_start: int
    record_video: bool
    video_episodes: int
    video_fps: int


@dataclass(frozen=True)
class CandidateQConfig:
    buffer_capacity: int
    batch_size: int
    learning_starts: int
    updates_per_step: int
    learning_rate: float
    gamma: float
    tau: float
    n_step: int
    prior_alpha: float
    prior_beta_start: float
    prior_beta_end: float
    prior_beta_anneal_steps: int
    num_critics: int
    n_critics_to_sample: int
    target_critic_reduction: str
    critic_reduction: str
    pooled_critic_features: bool
    obs_feature_dim: int
    noise_feature_dim: int
    hidden_dim: int
    random_prior_functions: bool
    rpf_prior_scale: float
    eps_start: float
    eps_end: float
    eps_decay_steps: int
    candidate_noise_sigma: float
    particle_mode: str
    particle_count: int
    particle_sigma: float
    particle_temperature: float
    particle_include_center: bool
    particle_tilt_target: bool
    adaptive_beta_from_sigma_q: bool
    adaptive_beta_sigma_floor: float
    adaptive_sigma_from_sigma_q: bool
    sigma_min: float
    sigma_max: float


@dataclass(frozen=True)
class OutputConfig:
    checkpoint_every: int


@dataclass(frozen=True)
class RLTrainingConfig:
    schema_version: int
    name: str
    task: str
    seed: int
    environment_seed_start: int
    total_outer_steps: int
    # Actions executed per decision. None = inherit the evaluation protocol (50).
    # Overridable HERE rather than in protocol_model_card.yaml on purpose: that
    # file is the frozen selection/eval contract every reproduction artifact and
    # the model-card alignment depend on, so training must not mutate it.
    execution_horizon: int | None
    anchors: AnchorConfig
    observation: ObservationConfig
    rollout: RolloutConfig
    evaluation: EvaluationConfig
    algorithm: CandidateQConfig
    output: OutputConfig
    source_path: Path


def load_rl_training_config(path: str | Path) -> RLTrainingConfig:
    source = Path(path).resolve()
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    root = _mapping(raw, "training config")
    if root.get("schema_version") != 1:
        raise RLConfigurationError("training config schema_version must be 1")
    _reject_unknown_keys(
        root,
        _field_names(RLTrainingConfig, exclude=("source_path",)),
        "training config",
    )

    anchors = _mapping(root.get("anchors"), "anchors")
    observation = _mapping(root.get("observation"), "observation")
    dinov2_model = str(observation.get("dinov2_model", "")).strip()
    if dinov2_model != DINO_MODEL_ID:
        raise RLConfigurationError(
            f"observation.dinov2_model must be {DINO_MODEL_ID!r}"
        )
    dinov2_revision = str(observation.get("dinov2_revision", "")).strip()
    if dinov2_revision != DINO_MODEL_REVISION:
        raise RLConfigurationError(
            "observation.dinov2_revision must be the pinned revision "
            f"{DINO_MODEL_REVISION}"
        )
    robot_state_normalization = str(
        observation.get("robot_state_normalization", "")
    ).strip()
    if robot_state_normalization != ROBOT_STATE_NORMALIZATION:
        raise RLConfigurationError(
            "observation.robot_state_normalization must be "
            f"{ROBOT_STATE_NORMALIZATION!r}"
        )
    rollout = _mapping(root.get("rollout", {}), "rollout")
    evaluation = _mapping(root.get("evaluation", {}), "evaluation")
    algorithm = _mapping(root.get("algorithm"), "algorithm")
    output = _mapping(root.get("output"), "output")
    for section, schema, section_name in (
        (anchors, AnchorConfig, "anchors"),
        (observation, ObservationConfig, "observation"),
        (rollout, RolloutConfig, "rollout"),
        (evaluation, EvaluationConfig, "evaluation"),
        (algorithm, CandidateQConfig, "algorithm"),
        (output, OutputConfig, "output"),
    ):
        _reject_unknown_keys(section, _field_names(schema), section_name)

    anchor_mode = str(anchors.get("mode", "")).strip()
    if anchor_mode != ANCHOR_MODE:
        raise RLConfigurationError(f"anchors.mode must be {ANCHOR_MODE!r}")
    anchor_count = _integer(anchors.get("count"), "anchors.count", minimum=1)
    if anchor_count != CANDIDATE_COUNT:
        raise RLConfigurationError(
            f"anchors.count must be {CANDIDATE_COUNT}: base plus the "
            f"{DIRECTIONS_PER_ARM}x{DIRECTIONS_PER_ARM} product of Cartesian "
            "directions over the two arms"
        )

    num_critics = _integer(algorithm.get("num_critics"), "algorithm.num_critics", minimum=2)
    n_critics_to_sample = _integer(
        algorithm.get("n_critics_to_sample"),
        "algorithm.n_critics_to_sample",
        minimum=1,
    )
    if n_critics_to_sample > num_critics:
        raise RLConfigurationError("algorithm.n_critics_to_sample cannot exceed num_critics")
    target_critic_reduction = str(
        algorithm.get("target_critic_reduction", "")
    ).lower()
    if target_critic_reduction not in {"mean", "min"}:
        raise RLConfigurationError(
            "algorithm.target_critic_reduction must be 'mean' or 'min'"
        )
    critic_reduction = str(algorithm.get("critic_reduction", "")).lower()
    if critic_reduction not in {"mean", "min"}:
        raise RLConfigurationError("algorithm.critic_reduction must be 'mean' or 'min'")

    random_prior_functions = bool(algorithm.get("random_prior_functions"))
    pooled_critic_features = bool(algorithm.get("pooled_critic_features", True))
    if random_prior_functions and pooled_critic_features:
        raise RLConfigurationError(
            "algorithm.random_prior_functions=true requires "
            "algorithm.pooled_critic_features=false"
        )
    rpf_prior_scale = _positive_float(
        algorithm.get("rpf_prior_scale"),
        "algorithm.rpf_prior_scale",
        allow_zero=True,
    )
    if random_prior_functions and rpf_prior_scale == 0.0:
        raise RLConfigurationError(
            "algorithm.rpf_prior_scale must be positive when "
            "random_prior_functions=true"
        )
    adaptive_beta = bool(algorithm.get("adaptive_beta_from_sigma_q"))
    if adaptive_beta and not random_prior_functions:
        raise RLConfigurationError(
            "adaptive beta requires algorithm.random_prior_functions=true"
        )
    adaptive_sigma = bool(algorithm.get("adaptive_sigma_from_sigma_q", False))
    if adaptive_sigma and not random_prior_functions:
        raise RLConfigurationError(
            "adaptive sigma requires algorithm.random_prior_functions=true"
        )
    sigma_min = _positive_float(
        algorithm.get("sigma_min", 0.05),
        "algorithm.sigma_min",
        allow_zero=True,
    )
    sigma_max = _positive_float(
        algorithm.get("sigma_max", 0.3),
        "algorithm.sigma_max",
    )
    if sigma_min > sigma_max:
        raise RLConfigurationError(
            "algorithm.sigma_min cannot exceed algorithm.sigma_max"
        )
    particle_mode = str(algorithm.get("particle_mode", "")).lower()
    if particle_mode not in {"none", "tilt"}:
        raise RLConfigurationError(
            "algorithm.particle_mode must be 'none' or 'tilt' for this benchmark"
        )
    if particle_mode == "none" and adaptive_beta:
        raise RLConfigurationError(
            "anchor-only particle_mode='none' requires adaptive beta to be disabled"
        )
    if particle_mode == "none" and adaptive_sigma:
        raise RLConfigurationError(
            "anchor-only particle_mode='none' requires adaptive sigma to be disabled"
        )
    particle_count = _integer(
        algorithm.get("particle_count"),
        "algorithm.particle_count",
    )
    particle_tilt_target = bool(algorithm.get("particle_tilt_target"))
    if particle_mode == "tilt" and particle_count == 0:
        raise RLConfigurationError(
            "algorithm.particle_count must be positive when particle_mode='tilt'"
        )
    if particle_mode == "none" and particle_count != 0:
        raise RLConfigurationError(
            "anchor-only particle_mode='none' requires algorithm.particle_count=0"
        )
    if particle_mode == "none" and particle_tilt_target:
        raise RLConfigurationError(
            "anchor-only particle_mode='none' requires "
            "algorithm.particle_tilt_target=false"
        )
    eps_start = _probability(algorithm.get("eps_start"), "algorithm.eps_start")
    eps_end = _probability(algorithm.get("eps_end"), "algorithm.eps_end")
    if eps_end > eps_start:
        raise RLConfigurationError("algorithm.eps_end cannot exceed eps_start")

    rollout_backend = str(rollout.get("backend", SERIAL_BACKEND)).strip().lower()
    if rollout_backend not in VECTOR_BACKENDS:
        raise RLConfigurationError(
            f"rollout.backend must be one of {VECTOR_BACKENDS}, got {rollout_backend!r}"
        )
    rollout_num_envs = _integer(
        rollout.get("num_envs", 1),
        "rollout.num_envs",
        minimum=1,
    )
    if rollout_backend == SERIAL_BACKEND and rollout_num_envs != 1:
        raise RLConfigurationError("rollout.backend=serial requires rollout.num_envs=1")
    total_outer_steps = _integer(
        root.get("total_outer_steps"),
        "total_outer_steps",
        minimum=1,
    )
    execution_horizon = root.get("execution_horizon")
    if execution_horizon is not None:
        execution_horizon = _integer(
            execution_horizon,
            "execution_horizon",
            minimum=1,
        )
    learning_starts = _integer(
        algorithm.get("learning_starts"),
        "algorithm.learning_starts",
        minimum=0,
    )
    evaluation_frequency = _integer(
        evaluation.get("frequency", 0),
        "evaluation.frequency",
    )
    if evaluation_frequency < 0:
        raise RLConfigurationError("evaluation.frequency must be non-negative")
    checkpoint_every = _integer(
        output.get("checkpoint_every"),
        "output.checkpoint_every",
        minimum=1,
    )
    if rollout_backend == NATIVE_VECTOR_BACKEND:
        if total_outer_steps % rollout_num_envs:
            raise RLConfigurationError(
                "total_outer_steps must be divisible by rollout.num_envs for "
                "native vector training"
            )
        if learning_starts % rollout_num_envs:
            raise RLConfigurationError(
                "algorithm.learning_starts must be divisible by rollout.num_envs "
                "so the first vector batch cannot straddle the LIBERO collection "
                "boundary"
            )
        if evaluation_frequency and evaluation_frequency % rollout_num_envs:
            raise RLConfigurationError(
                "evaluation.frequency must be divisible by rollout.num_envs "
                "for exact transition-based evaluation cadence"
            )
        if checkpoint_every % rollout_num_envs:
            raise RLConfigurationError(
                "output.checkpoint_every must be divisible by rollout.num_envs "
                "for exact transition-based checkpoint cadence"
            )

    return RLTrainingConfig(
        schema_version=1,
        name=str(root.get("name", "")).strip(),
        task=str(root.get("task", "")).strip(),
        seed=_integer(root.get("seed"), "seed"),
        environment_seed_start=_integer(
            root.get("environment_seed_start"),
            "environment_seed_start",
        ),
        total_outer_steps=total_outer_steps,
        execution_horizon=execution_horizon,
        anchors=AnchorConfig(
            mode=anchor_mode,
            count=anchor_count,
            translation_step_m=_positive_float(
                anchors.get("translation_step_m"),
                "anchors.translation_step_m",
            ),
            reverse_flow_steps=_integer(
                anchors.get("reverse_flow_steps"),
                "anchors.reverse_flow_steps",
                minimum=1,
            ),
            ik_num_seeds=_integer(
                anchors.get("ik_num_seeds"),
                "anchors.ik_num_seeds",
                minimum=1,
            ),
            ik_position_threshold_m=_positive_float(
                anchors.get("ik_position_threshold_m"),
                "anchors.ik_position_threshold_m",
            ),
            ik_rotation_threshold=_positive_float(
                anchors.get("ik_rotation_threshold"),
                "anchors.ik_rotation_threshold",
            ),
        ),
        observation=ObservationConfig(
            dinov2_model=dinov2_model,
            dinov2_revision=dinov2_revision,
            robot_state_normalization=robot_state_normalization,
        ),
        rollout=RolloutConfig(
            backend=rollout_backend,
            num_envs=rollout_num_envs,
        ),
        evaluation=EvaluationConfig(
            frequency=evaluation_frequency,
            num_episodes=_integer(
                evaluation.get("num_episodes", 25),
                "evaluation.num_episodes",
                minimum=1,
            ),
            environment_seed_start=_integer(
                evaluation.get("environment_seed_start", 9000000),
                "evaluation.environment_seed_start",
            ),
            record_video=bool(evaluation.get("record_video", False)),
            video_episodes=_integer(
                evaluation.get("video_episodes", 1),
                "evaluation.video_episodes",
                minimum=1,
            ),
            video_fps=_integer(
                evaluation.get("video_fps", 10),
                "evaluation.video_fps",
                minimum=1,
            ),
        ),
        algorithm=CandidateQConfig(
            buffer_capacity=_integer(
                algorithm.get("buffer_capacity"),
                "algorithm.buffer_capacity",
                minimum=1,
            ),
            batch_size=_integer(algorithm.get("batch_size"), "algorithm.batch_size", minimum=1),
            learning_starts=learning_starts,
            updates_per_step=_integer(
                algorithm.get("updates_per_step"),
                "algorithm.updates_per_step",
                minimum=1,
            ),
            learning_rate=_positive_float(
                algorithm.get("learning_rate"),
                "algorithm.learning_rate",
            ),
            gamma=_probability(algorithm.get("gamma"), "algorithm.gamma"),
            tau=_probability(algorithm.get("tau"), "algorithm.tau"),
            n_step=_integer(algorithm.get("n_step"), "algorithm.n_step", minimum=1),
            prior_alpha=_positive_float(
                algorithm.get("prior_alpha"),
                "algorithm.prior_alpha",
                allow_zero=True,
            ),
            prior_beta_start=_probability(
                algorithm.get("prior_beta_start"),
                "algorithm.prior_beta_start",
            ),
            prior_beta_end=_probability(
                algorithm.get("prior_beta_end"),
                "algorithm.prior_beta_end",
            ),
            prior_beta_anneal_steps=_integer(
                algorithm.get("prior_beta_anneal_steps"),
                "algorithm.prior_beta_anneal_steps",
                minimum=1,
            ),
            num_critics=num_critics,
            n_critics_to_sample=n_critics_to_sample,
            target_critic_reduction=target_critic_reduction,
            critic_reduction=critic_reduction,
            pooled_critic_features=pooled_critic_features,
            obs_feature_dim=_integer(
                algorithm.get("obs_feature_dim"),
                "algorithm.obs_feature_dim",
                minimum=1,
            ),
            noise_feature_dim=_integer(
                algorithm.get("noise_feature_dim"),
                "algorithm.noise_feature_dim",
                minimum=1,
            ),
            hidden_dim=_integer(
                algorithm.get("hidden_dim"),
                "algorithm.hidden_dim",
                minimum=1,
            ),
            random_prior_functions=random_prior_functions,
            rpf_prior_scale=rpf_prior_scale,
            eps_start=eps_start,
            eps_end=eps_end,
            eps_decay_steps=_integer(
                algorithm.get("eps_decay_steps"),
                "algorithm.eps_decay_steps",
                minimum=1,
            ),
            candidate_noise_sigma=_positive_float(
                algorithm.get("candidate_noise_sigma"),
                "algorithm.candidate_noise_sigma",
                allow_zero=True,
            ),
            particle_mode=particle_mode,
            particle_count=particle_count,
            particle_sigma=_positive_float(
                algorithm.get("particle_sigma"),
                "algorithm.particle_sigma",
            ),
            particle_temperature=_positive_float(
                algorithm.get("particle_temperature"),
                "algorithm.particle_temperature",
            ),
            particle_include_center=bool(algorithm.get("particle_include_center")),
            particle_tilt_target=particle_tilt_target,
            adaptive_beta_from_sigma_q=adaptive_beta,
            adaptive_beta_sigma_floor=_positive_float(
                algorithm.get("adaptive_beta_sigma_floor"),
                "algorithm.adaptive_beta_sigma_floor",
            ),
            adaptive_sigma_from_sigma_q=adaptive_sigma,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
        ),
        output=OutputConfig(checkpoint_every=checkpoint_every),
        source_path=source,
    )


def resolve_execution_horizon(config: RLTrainingConfig, protocol) -> int:
    """Actions executed per decision for THIS training run.

    Falls back to the protocol's ``policy.execution_horizon`` (50) when the
    training config does not override it.
    The reverse-flow reference always spans the full ``action_chunk_size``
    regardless, so a shorter horizon realizes only ``horizon / chunk_size`` of
    each anchor's Cartesian offset per decision -- which is why ``gamma`` and any
    labelled env-step budget have to be recomputed alongside it.
    """
    chunk_size = int(protocol.policy.action_chunk_size)
    horizon = (
        int(protocol.policy.execution_horizon)
        if config.execution_horizon is None
        else int(config.execution_horizon)
    )
    if horizon > chunk_size:
        raise RLConfigurationError(
            f"execution_horizon={horizon} exceeds the PI0.5 chunk size {chunk_size}"
        )
    return horizon


def map_cartesian_joint_references(
    mapper: BimanualCartesianJointMapper,
    observations: list[RobotObservation],
    *,
    action_horizon: int,
) -> CartesianJointReferenceBatch:
    """Map each observation's current qpos to 36 absolute joint reference chunks.

    One chunk per non-base anchor: the 6x6 product of left- and right-arm
    Cartesian directions (see ``cartesian_anchors``).
    """
    if not observations:
        raise ValueError("At least one observation is required")
    current_actions = np.stack(
        [
            np.ascontiguousarray(observation.state, dtype=np.float32)
            for observation in observations
        ]
    )
    return mapper.map(current_actions, action_horizon=action_horizon)


def make_cartesian_candidate_banks(
    policy: LeRobotPi05Policy,
    observations: list[RobotObservation],
    references: np.ndarray,
    rng: np.random.Generator | Sequence[np.random.Generator],
    *,
    reverse_flow_steps: int,
) -> np.ndarray:
    """Prepend a base latent to the 36 reverse-flow Cartesian candidates per state."""
    if not observations:
        raise ValueError("At least one observation is required")
    reference_array = np.asarray(references, dtype=np.float32)
    expected_references = (
        len(observations),
        CANDIDATE_COUNT - 1,
        policy.action_chunk_size,
        ACTION_DIM,
    )
    if reference_array.shape != expected_references:
        raise ValueError(
            f"Cartesian references must have shape {expected_references}, "
            f"got {reference_array.shape}"
        )
    repeated_observations = [
        observation
        for observation in observations
        for _ in range(CANDIDATE_COUNT - 1)
    ]
    steer_latents = policy.reverse_flow(
        repeated_observations,
        reference_array.reshape(
            len(repeated_observations),
            policy.action_chunk_size,
            ACTION_DIM,
        ),
        num_steps=reverse_flow_steps,
    )
    expected_latents = (
        len(repeated_observations),
        policy.action_chunk_size,
        policy.noise_dim,
    )
    if steer_latents.shape != expected_latents:
        raise ValueError(
            f"PI0.5 reverse flow returned shape {steer_latents.shape}, "
            f"expected {expected_latents}"
        )
    steer_latents = steer_latents.reshape(
        len(observations),
        CANDIDATE_COUNT - 1,
        policy.action_chunk_size,
        policy.noise_dim,
    )
    if isinstance(rng, np.random.Generator):
        base_latents = rng.standard_normal(
            (
                len(observations),
                1,
                policy.action_chunk_size,
                policy.noise_dim,
            ),
            dtype=np.float32,
        )
    else:
        lane_rngs = list(rng)
        if len(lane_rngs) != len(observations):
            raise ValueError(
                f"Expected {len(observations)} per-lane RNGs, got {len(lane_rngs)}"
            )
        base_latents = np.stack(
            [
                lane_rng.standard_normal(
                    (1, policy.action_chunk_size, policy.noise_dim),
                    dtype=np.float32,
                )
                for lane_rng in lane_rngs
            ]
        )
    return np.ascontiguousarray(
        np.concatenate([base_latents, steer_latents], axis=1),
        dtype=np.float32,
    )


def make_critic_observations(
    observations: Sequence[RobotObservation],
    candidate_banks: Sequence[np.ndarray] | np.ndarray,
    *,
    observation_encoder,
) -> list[dict[str, np.ndarray]]:
    """Build batched LIBERO-style critic observations."""
    if len(observations) != len(candidate_banks):
        raise ValueError(
            "Observations and candidate banks must have the same batch size"
        )
    encoded = observation_encoder.encode(observations)
    if len(encoded) != len(observations):
        raise ValueError(
            "Observation encoder returned an unexpected batch size"
        )
    result = []
    for features, candidate_bank in zip(encoded, candidate_banks, strict=True):
        critic_observation = dict(features)
        critic_observation[CANDIDATE_BANK_KEY] = np.ascontiguousarray(
            candidate_bank,
            dtype=np.float16,
        )
        result.append(critic_observation)
    return result


def make_critic_observation(
    observation: RobotObservation,
    candidate_bank: np.ndarray,
    *,
    observation_encoder,
) -> dict[str, np.ndarray]:
    return make_critic_observations(
        [observation],
        [candidate_bank],
        observation_encoder=observation_encoder,
    )[0]


def execute_action_chunk(
    env: RoboTwinEnvironment,
    action_chunk: np.ndarray,
    execution_horizon: int,
    frame_callback: Callable[[np.ndarray], None] | None = None,
) -> tuple[EnvironmentStep, int]:
    actions = np.asarray(action_chunk, dtype=np.float32)
    if actions.ndim != 2:
        raise ValueError(f"action_chunk must be rank 2, got {actions.shape}")
    horizon = min(execution_horizon, len(actions))
    if horizon <= 0:
        raise ValueError("execution_horizon must select at least one action")

    transition = None
    for action in actions[:horizon]:
        transition = env.step(action)
        if frame_callback is not None:
            frame_callback(transition.observation.images["head_camera"])
        if transition.terminated or transition.truncated:
            break
    if transition is None:
        raise RuntimeError("No RoboTwin action was executed")
    return transition, int(transition.simulator_steps)


def _tensor_observation(observation: dict[str, np.ndarray], device):
    import torch

    return {
        key: torch.as_tensor(value, device=device).unsqueeze(0)
        for key, value in observation.items()
    }


def _advance_actor_schedule(actor, decision_count: int) -> None:
    if decision_count <= 0:
        return
    counter = getattr(actor, "_act_step", None)
    if counter is None:
        raise RuntimeError("FRS candidate actor does not expose its act-step counter (_act_step)")
    counter.add_(int(decision_count))


def _notify_episode_success(algorithm) -> None:
    """Call the learner's optional success hook, as LIBERO's SerialRunner does.

    SAC uses it to decay its BC weight; FRSCandidateQ has no such hook.
    """
    hook = getattr(algorithm, "on_episode_success", None)
    if callable(hook):
        hook()


def _actor_diagnostics(actor) -> dict[str, float]:
    diagnostics = getattr(actor, "last_diagnostics", None)
    if not callable(diagnostics):
        return {}
    return dict(diagnostics())


def _decode_candidate_actor_output(
    actor_output,
    candidate_bank,
):
    """Return executable noise, replay action, and nearest candidate index."""
    import torch

    if candidate_bank.ndim != 4:
        raise ValueError(
            "Candidate bank must have shape (B, C, H, D), got "
            f"{tuple(candidate_bank.shape)}"
        )
    batch_size = int(candidate_bank.shape[0])
    output = actor_output
    if output.ndim in {1, 2} and output.numel() == batch_size:
        flat = output.reshape(-1)
        if torch.is_floating_point(flat):
            rounded = flat.round()
            if not torch.allclose(flat, rounded):
                raise ValueError("Candidate actor returned non-integral action indices")
            flat = rounded
        selected_indices = flat.long()
        if bool((selected_indices < 0).any()) or bool(
            (selected_indices >= candidate_bank.shape[1]).any()
        ):
            raise IndexError("Candidate actor returned an out-of-range action index")
        batch_indices = torch.arange(
            batch_size,
            device=selected_indices.device,
        )
        selected_noise = candidate_bank.float()[batch_indices, selected_indices]
        replay_actions = selected_indices.unsqueeze(-1)
        return selected_noise, replay_actions, selected_indices

    expected = (batch_size, *candidate_bank.shape[2:])
    if tuple(output.shape) != expected:
        raise ValueError(
            "Candidate actor must return indices with shape (B, 1) or explicit "
            f"noise with shape {expected}, got {tuple(output.shape)}"
        )
    selected_noise = output.float()
    bank_float = candidate_bank.float()
    reduce_dims = tuple(range(2, bank_float.ndim))
    distances = (bank_float - selected_noise.unsqueeze(1)).square().mean(
        dim=reduce_dims
    )
    selected_indices = distances.argmin(dim=1)
    return selected_noise, selected_noise, selected_indices


def _select_plain_actor_transition_batch(
    actor,
    tensor_observation: dict[str, Any],
):
    """Apply the serial LIBERO epsilon schedule to a batched plain actor."""
    import torch

    candidate_bank = tensor_observation[CANDIDATE_BANK_KEY]
    batch_size = int(candidate_bank.shape[0])
    is_plain_index_actor = (
        batch_size > 1
        and not bool(getattr(actor, "emit_noise_vector", False))
        and not hasattr(actor, "tilt")
        and all(
            hasattr(actor, name)
            for name in (
                "_act_step",
                "eps_start",
                "eps_end",
                "eps_decay_steps",
                "num_actions",
            )
        )
    )
    if not is_plain_index_actor:
        return None

    greedy_output, _ = actor.act(
        tensor_observation,
        deterministic=True,
    )
    _, _, greedy_indices = _decode_candidate_actor_output(
        greedy_output,
        candidate_bank,
    )

    first_step = int(actor._act_step.item()) + 1
    transition_steps = torch.arange(
        first_step,
        first_step + batch_size,
        device=greedy_indices.device,
        dtype=torch.float32,
    )
    fractions = (transition_steps / float(actor.eps_decay_steps)).clamp(
        max=1.0
    )
    epsilons = float(actor.eps_start) + fractions * (
        float(actor.eps_end) - float(actor.eps_start)
    )
    random_mask = torch.rand(
        batch_size,
        device=greedy_indices.device,
    ) < epsilons
    random_indices = torch.randint(
        int(actor.num_actions),
        size=(batch_size,),
        device=greedy_indices.device,
    )
    selected_indices = torch.where(
        random_mask,
        random_indices,
        greedy_indices,
    )
    _advance_actor_schedule(actor, batch_size)
    batch_indices = torch.arange(batch_size, device=selected_indices.device)
    return (
        candidate_bank.float()[batch_indices, selected_indices],
        selected_indices.unsqueeze(-1),
        selected_indices,
    )


def select_training_candidate_noise(
    actor,
    tensor_observation: dict[str, Any],
) -> tuple[Any, Any, dict[str, float]]:
    """Select executable PI0 noise and the exact LIBERO replay action."""
    candidate_bank = tensor_observation[CANDIDATE_BANK_KEY]
    if candidate_bank.ndim != 4:
        raise ValueError(
            "Training candidate bank must have shape (B, C, H, D), got "
            f"{tuple(candidate_bank.shape)}"
        )
    batch_size = int(candidate_bank.shape[0])
    selection = _select_plain_actor_transition_batch(
        actor,
        tensor_observation,
    )
    if selection is None:
        actor_output, _ = actor.act(
            tensor_observation,
            deterministic=False,
        )
        # Shared actors advance once per act() call. Account for the remaining
        # lane decisions so schedules stay in replay-transition units.
        _advance_actor_schedule(actor, batch_size - 1)
        selected_noise, replay_actions, selected_indices = (
            _decode_candidate_actor_output(actor_output, candidate_bank)
        )
    else:
        selected_noise, replay_actions, selected_indices = selection

    # Every non-base anchor commands BOTH arms, so "left anchor" vs "right
    # anchor" does not partition the bank. Report the two per-arm direction
    # MARGINALS instead: row-1 = left_index*6 + right_index, so left = //6 and
    # right = %6. A marginal collapsing onto one direction is the signal that
    # selection has degenerated on that arm.
    base_mask = selected_indices == 0
    steer = selected_indices[~base_mask] - 1
    metrics = {
        "selected_base_fraction": float(base_mask.float().mean().item()),
    }
    for arm, axis in (("left", steer // DIRECTIONS_PER_ARM), ("right", steer % DIRECTIONS_PER_ARM)):
        for index, label in enumerate(DIRECTION_LABELS):
            metrics[f"selected_{arm}_{label}_fraction"] = (
                float((axis == index).float().mean().item())
                if axis.numel()
                else 0.0
            )
    return selected_noise, replay_actions, metrics


def _build_candidate_q(
    config: RLTrainingConfig,
    *,
    action_horizon: int,
    latent_dim: int,
    device,
    logger=None,
    step_tracker=None,
):
    import gymnasium as gym
    from anchorq.algorithms.frs_candidate_q import (
        FRSCandidateQ,
        FRSCandidateQConfig,
    )
    from anchorq.buffers.prioritized_replay_buffer import (
        PrioritizedReplayBuffer,
    )
    from anchorq.envs.discrete_action_wrapper import (
        FRS_CANDIDATE_BANK_KEY,
    )
    from anchorq.modules.frs_candidate_q.actor import (
        FRSCandidateActor,
    )
    from anchorq.modules.frs_candidate_q.critic import (
        FRSCandidateCritic,
        FRSCandidateCriticEnsemble,
    )
    from anchorq.modules.frs_candidate_q.particle_actor import (
        FRSParticleTiltActor,
    )

    if FRS_CANDIDATE_BANK_KEY != CANDIDATE_BANK_KEY:
        raise RuntimeError("Candidate-bank key drifted between benchmark and shared algorithm")

    algorithm_config = config.algorithm
    critic_observation_space = gym.spaces.Dict(
        {
            "robot_state": gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(ACTION_DIM,),
                dtype=np.float32,
            ),
            DINO_EMBEDDING_KEY: gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(DINO_EMBEDDING_DIM,),
                dtype=np.float32,
            ),
        }
    )
    featurizer = {
        key: [algorithm_config.obs_feature_dim]
        for key in critic_observation_space.spaces
    }
    critic_kwargs = {
        "observation_space": critic_observation_space,
        "candidate_shape": (action_horizon, latent_dim),
        "obs_feature_dim": algorithm_config.obs_feature_dim,
        "noise_feature_dim": algorithm_config.noise_feature_dim,
        "hidden_dim": algorithm_config.hidden_dim,
        "featurizer": featurizer,
    }
    critics = [
        FRSCandidateCritic(**critic_kwargs)
        for _ in range(algorithm_config.num_critics)
    ]
    prior_critics = None
    if algorithm_config.random_prior_functions:
        prior_critics = [
            FRSCandidateCritic(**critic_kwargs)
            for _ in range(algorithm_config.num_critics)
        ]
    ensemble = FRSCandidateCriticEnsemble(
        critics,
        reduction=algorithm_config.critic_reduction,
        pooled_critic_features=algorithm_config.pooled_critic_features,
        prior_critics=prior_critics,
        rpf_prior_scale=algorithm_config.rpf_prior_scale,
    ).to(device)

    if algorithm_config.particle_mode == "none":
        # Keep LIBERO's discrete replay action. The benchmark runner gathers
        # the selected float16 bank row separately for PI0.5 execution.
        actor = FRSCandidateActor(
            ensemble,
            num_actions=config.anchors.count,
            eps_start=algorithm_config.eps_start,
            eps_end=algorithm_config.eps_end,
            eps_decay_steps=algorithm_config.eps_decay_steps,
            emit_noise_vector=False,
        ).to(device)
    else:
        actor = FRSParticleTiltActor(
            ensemble,
            num_actions=config.anchors.count,
            eps_start=algorithm_config.eps_start,
            eps_end=algorithm_config.eps_end,
            eps_decay_steps=algorithm_config.eps_decay_steps,
            num_particles=algorithm_config.particle_count,
            particle_sigma=algorithm_config.particle_sigma,
            particle_temperature=algorithm_config.particle_temperature,
            mode=algorithm_config.particle_mode,
            include_center=algorithm_config.particle_include_center,
            adaptive_beta_from_sigma_q=algorithm_config.adaptive_beta_from_sigma_q,
            adaptive_beta_sigma_floor=algorithm_config.adaptive_beta_sigma_floor,
            adaptive_sigma_from_sigma_q=(
                algorithm_config.adaptive_sigma_from_sigma_q
            ),
            sigma_min=algorithm_config.sigma_min,
            sigma_max=algorithm_config.sigma_max,
        ).to(device)
    buffer = PrioritizedReplayBuffer(
        capacity=algorithm_config.buffer_capacity,
        n_step=algorithm_config.n_step,
        gamma=algorithm_config.gamma,
        alpha=algorithm_config.prior_alpha,
    )
    action_space = gym.spaces.Discrete(config.anchors.count)
    shared_config = FRSCandidateQConfig(
        action_space=action_space,
        actor=actor,
        critics=ensemble,
        buffer=buffer,
        logger=logger,
        learning_rate=algorithm_config.learning_rate,
        batch_size=algorithm_config.batch_size,
        gamma=algorithm_config.gamma,
        tau=algorithm_config.tau,
        learning_starts=algorithm_config.learning_starts,
        n_step=algorithm_config.n_step,
        prior_alpha=algorithm_config.prior_alpha,
        prior_beta_start=algorithm_config.prior_beta_start,
        prior_beta_end=algorithm_config.prior_beta_end,
        prior_beta_anneal_steps=algorithm_config.prior_beta_anneal_steps,
        num_critics=algorithm_config.num_critics,
        n_critics_to_sample=algorithm_config.n_critics_to_sample,
        target_critic_reduction=algorithm_config.target_critic_reduction,
        critic_reduction=algorithm_config.critic_reduction,
        pooled_critic_features=algorithm_config.pooled_critic_features,
        obs_feature_dim=algorithm_config.obs_feature_dim,
        noise_feature_dim=algorithm_config.noise_feature_dim,
        hidden_dim=algorithm_config.hidden_dim,
        random_prior_functions=algorithm_config.random_prior_functions,
        rpf_prior_scale=algorithm_config.rpf_prior_scale,
        eps_start=algorithm_config.eps_start,
        eps_end=algorithm_config.eps_end,
        eps_decay_steps=algorithm_config.eps_decay_steps,
        candidate_noise_sigma=algorithm_config.candidate_noise_sigma,
        candidate_noise_target_samples=0,
        particle_mode=algorithm_config.particle_mode,
        particle_count=algorithm_config.particle_count,
        particle_sigma=algorithm_config.particle_sigma,
        particle_temperature=algorithm_config.particle_temperature,
        particle_include_center=algorithm_config.particle_include_center,
        particle_tilt_target=algorithm_config.particle_tilt_target,
        adaptive_beta_from_sigma_q=algorithm_config.adaptive_beta_from_sigma_q,
        adaptive_beta_sigma_floor=algorithm_config.adaptive_beta_sigma_floor,
        adaptive_sigma_from_sigma_q=(
            algorithm_config.adaptive_sigma_from_sigma_q
        ),
        sigma_min=algorithm_config.sigma_min,
        sigma_max=algorithm_config.sigma_max,
    )
    algorithm = FRSCandidateQ(shared_config)
    if step_tracker is not None:
        algorithm.set_step_tracker(step_tracker)
    return algorithm, actor, buffer


def _target_contract(algorithm_config: CandidateQConfig) -> str:
    """Describe the bootstrap target for run_metadata.json."""
    return (
        f"random {algorithm_config.n_critics_to_sample} of "
        f"{algorithm_config.num_critics} target critics, then "
        f"{algorithm_config.target_critic_reduction} (REDQ-style)"
    )


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _libero_episode_metrics(
    completed_rewards: list[float],
    completed_successes: list[bool],
    *,
    window_size: int,
    total_chunk_steps: int,
    total_env_steps: int,
) -> dict[str, float | int]:
    """Match ``EpisodeTracker.get_metrics`` for benchmark-local rollouts."""
    if not completed_rewards:
        return {}
    recent_rewards = completed_rewards[-window_size:]
    recent_successes = completed_successes[-window_size:]
    return {
        "ep_avg_reward": float(np.mean(recent_rewards)),
        "ep_min_reward": float(np.min(recent_rewards)),
        "ep_max_reward": float(np.max(recent_rewards)),
        "success_rate": float(np.mean(recent_successes)),
        "ep_overall_success_rate": float(np.mean(completed_successes)),
        "ep_overall_reward": float(np.mean(completed_rewards)),
        "num_episodes": len(completed_rewards),
        "total_steps": int(total_chunk_steps),
        "total_env_steps": int(total_env_steps),
    }


def _libero_metric_prefixes(*, can_train: bool) -> tuple[str, str]:
    """Mirror SerialRunner's warmup/train metric namespace split."""
    if can_train:
        return "train", "buffer"
    return "warmup/train", "warmup/buffer"


def _algorithm_update_count(algorithm) -> int:
    """Return the learner's completed optimizer-step count."""
    if not hasattr(algorithm, "_n_updates"):
        raise RuntimeError(
            f"{type(algorithm).__name__} does not expose LIBERO's _n_updates counter"
        )
    value = algorithm._n_updates
    if hasattr(value, "item"):
        value = value.item()
    count = int(value)
    if count < 0:
        raise RuntimeError(f"Algorithm reported a negative update count: {count}")
    return count


def _run_candidate_q_evaluation(
    *,
    config: RLTrainingConfig,
    protocol,
    task_spec,
    robotwin_root: str | Path,
    policy,
    anchor_mapper,
    actor,
    observation_encoder,
    device,
    evaluation_round: int,
    video_dir: str | Path | None = None,
    environment_factory=None,
    vector_environment_factory=None,
) -> tuple[dict[str, float | int], list[dict[str, Any]], dict[str, float | int]]:
    """Run held-out deterministic episodes without mutating training state."""
    if (
        config.rollout.backend == NATIVE_VECTOR_BACKEND
        and environment_factory is None
    ):
        from .native_vector_evaluation import (
            run_native_vector_candidate_q_evaluation,
        )

        return run_native_vector_candidate_q_evaluation(
            config=config,
            protocol=protocol,
            task_spec=task_spec,
            robotwin_root=robotwin_root,
            policy=policy,
            anchor_mapper=anchor_mapper,
            actor=actor,
            observation_encoder=observation_encoder,
            device=device,
            evaluation_round=evaluation_round,
            video_dir=video_dir,
            vector_environment_factory=vector_environment_factory,
        )

    import torch

    execution_horizon = resolve_execution_horizon(config, protocol)
    step_limit = protocol.simulator.resolve_step_limit(task_spec.step_limit)
    factory = environment_factory or RoboTwinEnvironment
    env = factory(
        robotwin_root=robotwin_root,
        task_name=task_spec.name,
        task_config=protocol.simulator.task_config,
        step_limit=step_limit,
        native_step_limit=task_spec.step_limit,
        robotwin_eval_mode=protocol.simulator.robotwin_eval_mode,
        instructions=protocol.instructions,
        instruction_seed_offset=protocol.seeds.instruction_seed_offset,
    )
    torch_device = torch.device(device)
    cuda_devices: list[int] = []
    if torch_device.type == "cuda":
        cuda_devices.append(
            torch_device.index
            if torch_device.index is not None
            else torch.cuda.current_device()
        )

    actor_training = bool(getattr(actor, "training", False))
    actor_step = getattr(actor, "_act_step", None)
    actor_step_snapshot = (
        actor_step.detach().clone()
        if torch.is_tensor(actor_step)
        else None
    )
    actor_diagnostics = getattr(actor, "_last_diagnostics", None)
    actor_diagnostics_snapshot = (
        dict(actor_diagnostics)
        if isinstance(actor_diagnostics, dict)
        else actor_diagnostics
    )
    if hasattr(actor, "eval"):
        actor.eval()

    rewards: list[float] = []
    successes: list[bool] = []
    policy_decision_counts: list[int] = []
    simulator_step_counts: list[int] = []
    episode_records: list[dict[str, Any]] = []
    candidate_bank_seconds = 0.0
    observation_seconds = 0.0
    inference_seconds = 0.0
    simulator_seconds = 0.0
    policy_decisions = 0
    evaluation_started = time.perf_counter()
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            for episode_index in range(config.evaluation.num_episodes):
                seed = config.evaluation.environment_seed_start + episode_index
                torch.manual_seed(seed)
                if torch_device.type == "cuda":
                    torch.cuda.manual_seed(seed)
                rng = np.random.default_rng(seed)
                policy.reset()
                observation = env.reset(
                    seed=seed,
                    episode_index=episode_index,
                )
                video_path = None
                if (
                    config.evaluation.record_video
                    and episode_index < config.evaluation.video_episodes
                ):
                    if video_dir is None:
                        raise RLConfigurationError(
                            "evaluation video recording requires video_dir"
                        )
                    video_path = (
                        Path(video_dir)
                        / f"round_{evaluation_round:04d}"
                        / f"episode_{episode_index:03d}.mp4"
                    )
                episode_started = time.perf_counter()
                episode_return = 0.0
                simulator_steps = 0
                episode_decisions = 0
                success = False
                finished = False

                with VideoRecorder(
                    video_path,
                    fps=config.evaluation.video_fps,
                ) as recorder:
                    recorder.add(observation.images["head_camera"])
                    while simulator_steps < step_limit and not finished:
                        candidate_started = time.perf_counter()
                        reference_batch = map_cartesian_joint_references(
                            anchor_mapper,
                            [observation],
                            action_horizon=policy.action_chunk_size,
                        )
                        candidate_bank = make_cartesian_candidate_banks(
                            policy,
                            [observation],
                            reference_batch.actions,
                            rng,
                            reverse_flow_steps=config.anchors.reverse_flow_steps,
                        )[0]
                        candidate_bank_seconds += (
                            time.perf_counter() - candidate_started
                        )
                        observation_started = time.perf_counter()
                        critic_observation = make_critic_observation(
                            observation,
                            candidate_bank,
                            observation_encoder=observation_encoder,
                        )
                        observation_seconds += (
                            time.perf_counter() - observation_started
                        )

                        with torch.inference_mode():
                            tensor_observation = _tensor_observation(
                                critic_observation,
                                torch_device,
                            )
                            actor_output, _ = actor.act(
                                tensor_observation,
                                deterministic=True,
                            )
                            selected_noise, _, _ = _decode_candidate_actor_output(
                                actor_output,
                                tensor_observation[CANDIDATE_BANK_KEY],
                            )
                        inference_started = time.perf_counter()
                        action_chunk = policy.predict_chunk(
                            observation,
                            noise=np.ascontiguousarray(
                                selected_noise[0].detach().cpu().numpy(),
                                dtype=np.float32,
                            ),
                        )
                        inference_seconds += (
                            time.perf_counter() - inference_started
                        )

                        simulator_started = time.perf_counter()
                        transition, simulator_steps = execute_action_chunk(
                            env,
                            action_chunk,
                            execution_horizon,
                            frame_callback=recorder.add,
                        )
                        simulator_seconds += (
                            time.perf_counter() - simulator_started
                        )
                        episode_decisions += 1
                        policy_decisions += 1
                        success = bool(transition.success)
                        episode_return += float(success)
                        finished = bool(
                            transition.success
                            or transition.terminated
                            or transition.truncated
                        )
                        observation = transition.observation

                rewards.append(episode_return)
                successes.append(success)
                policy_decision_counts.append(episode_decisions)
                simulator_step_counts.append(simulator_steps)
                episode_records.append(
                    {
                        "evaluation_round": evaluation_round,
                        "episode_index": episode_index,
                        "environment_seed": seed,
                        "success": success,
                        "return": episode_return,
                        "policy_decisions": episode_decisions,
                        "simulator_steps": simulator_steps,
                        "elapsed_seconds": (
                            time.perf_counter() - episode_started
                        ),
                        "video_path": (
                            str(video_path) if video_path is not None else None
                        ),
                    }
                )
                clear_cache = (
                    (episode_index + 1)
                    % protocol.simulator.clear_cache_frequency
                    == 0
                )
                env.close(clear_cache=clear_cache)
    finally:
        env.close(clear_cache=True)
        policy.reset()
        if actor_step_snapshot is not None:
            actor_step.copy_(actor_step_snapshot)
        if hasattr(actor, "_last_diagnostics"):
            actor._last_diagnostics = actor_diagnostics_snapshot
        if hasattr(actor, "train"):
            actor.train(actor_training)

    elapsed_seconds = time.perf_counter() - evaluation_started
    metrics: dict[str, float | int] = {
        "avg_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "min_reward": float(np.min(rewards)),
        "max_reward": float(np.max(rewards)),
        "avg_steps": float(np.mean(policy_decision_counts)),
        "success_rate": float(np.mean(successes)),
        "num_eval_episodes": len(rewards),
    }
    timing: dict[str, float | int] = {
        "evaluation_round": evaluation_round,
        "elapsed_seconds": elapsed_seconds,
        "candidate_bank_seconds": candidate_bank_seconds,
        "observation_seconds": observation_seconds,
        "policy_inference_seconds": inference_seconds,
        "simulator_seconds": simulator_seconds,
        "policy_decisions": policy_decisions,
        "simulator_steps": int(sum(simulator_step_counts)),
    }
    return metrics, episode_records, timing


def _save_checkpoint(
    path: Path,
    *,
    algorithm,
    actor,
    outer_step: int,
    episodes_completed: int,
) -> None:
    import torch

    path.mkdir(parents=True, exist_ok=True)
    algorithm.save(str(path))
    torch.save(actor.state_dict(), path / "actor_state.pt")
    _write_json(
        path / "run_state.json",
        {
            "outer_step": outer_step,
            "episodes_completed": episodes_completed,
        },
    )


def run_frs_candidate_q_training(
    *,
    config: RLTrainingConfig,
    protocol,
    task_spec,
    runtime_lock: dict[str, Any],
    robotwin_root: str | Path,
    checkpoint: str | None,
    device: str,
    output_root: str | Path,
    total_outer_steps: int | None = None,
) -> Path:
    """Run RoboTwin Candidate-Q training with the configured rollout backend."""
    if config.rollout.backend == NATIVE_VECTOR_BACKEND:
        from .native_vector_training import run_native_vector_frs_candidate_q_training

        return run_native_vector_frs_candidate_q_training(
            config=config,
            protocol=protocol,
            task_spec=task_spec,
            runtime_lock=runtime_lock,
            robotwin_root=robotwin_root,
            checkpoint=checkpoint,
            device=device,
            output_root=output_root,
            total_outer_steps=total_outer_steps,
        )

    import torch

    if config.task != task_spec.name:
        raise RLConfigurationError(
            f"Training config task {config.task!r} does not match requested task {task_spec.name!r}"
        )
    outer_budget = config.total_outer_steps if total_outer_steps is None else int(total_outer_steps)
    if outer_budget <= 0:
        raise RLConfigurationError("total_outer_steps override must be positive")
    execution_horizon = resolve_execution_horizon(config, protocol)

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    model_id = checkpoint or protocol.policy.model_id
    tokenizer = tokenizer_from_lock(runtime_lock)
    tokenizer_path = default_tokenizer_path()
    policy = LeRobotPi05Policy(
        model_id=model_id,
        revision=protocol.revisions.checkpoint,
        device=device,
        action_chunk_size=protocol.policy.action_chunk_size,
        inference_steps=protocol.policy.inference_steps,
        compile_model=protocol.policy.compile_model,
        expected_files=checkpoint_files_from_lock(runtime_lock),
        tokenizer_path=tokenizer_path,
        expected_tokenizer=tokenizer["file"],
    )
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
        max_num_envs=1,
        translation_step_m=config.anchors.translation_step_m,
        num_seeds=config.anchors.ik_num_seeds,
        position_threshold_m=config.anchors.ik_position_threshold_m,
        rotation_threshold=config.anchors.ik_rotation_threshold,
    )
    step_limit = protocol.simulator.resolve_step_limit(task_spec.step_limit)
    env = RoboTwinEnvironment(
        robotwin_root=robotwin_root,
        task_name=task_spec.name,
        task_config=protocol.simulator.task_config,
        step_limit=step_limit,
        native_step_limit=task_spec.step_limit,
        robotwin_eval_mode=protocol.simulator.robotwin_eval_mode,
        instructions=protocol.instructions,
        instruction_seed_offset=protocol.seeds.instruction_seed_offset,
    )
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
        transition_budget=outer_budget,
        rollout_backend=config.rollout.backend,
        num_envs=1,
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
        max(0, outer_budget - config.algorithm.learning_starts)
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
            "observation_contract": observation_encoder.metadata(),
            "anchor_contract": {
                "mode": config.anchors.mode,
                "count": config.anchors.count,
                "labels": CANDIDATE_LABELS,
                "shape": [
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
            "outer_budget": outer_budget,
            "actions_per_decision": execution_horizon,
            "nominal_low_level_action_budget": (
                outer_budget * execution_horizon
            ),
            "expected_gradient_updates": expected_gradient_updates,
            "wandb": wandb_run.metadata,
            "started_at": datetime.now(UTC).isoformat(),
        },
    )

    rng = np.random.default_rng(config.seed)
    completed_episodes = 0
    completed_successes = 0
    completed_episode_rewards: list[float] = []
    completed_episode_successes: list[bool] = []
    total_simulator_steps = 0
    current_raw_observation: RobotObservation | None = None
    current_critic_observation: dict[str, np.ndarray] | None = None
    episode_id = 0
    episode_decision = 0
    episode_return = 0.0
    episode_simulator_steps = 0
    episode_started = 0.0
    run_started = time.perf_counter()
    steps_path = output_dir / "steps.jsonl"
    episodes_path = output_dir / "episodes.jsonl"
    evaluations_path = output_dir / "evaluations.jsonl"
    evaluation_episodes_path = output_dir / "evaluation_episodes.jsonl"
    evaluation_round = 0
    next_evaluation_step = (
        config.evaluation.frequency
        if config.evaluation.frequency > 0
        else None
    )

    try:
        with (
            steps_path.open("a", encoding="utf-8", buffering=1) as step_stream,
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
            for outer_index in range(outer_budget):
                # Match SerialRunner exactly: can_train is computed before
                # collection. The first learning_starts transitions seed replay;
                # transition learning_starts + 1 is the first trained step.
                can_train = outer_index >= config.algorithm.learning_starts
                if current_raw_observation is None:
                    policy.reset()
                    environment_seed = config.environment_seed_start + episode_id
                    current_raw_observation = env.reset(
                        seed=environment_seed,
                        episode_index=episode_id,
                    )
                    reference_batch = map_cartesian_joint_references(
                        anchor_mapper,
                        [current_raw_observation],
                        action_horizon=policy.action_chunk_size,
                    )
                    candidate_bank = make_cartesian_candidate_banks(
                        policy,
                        [current_raw_observation],
                        reference_batch.actions,
                        rng,
                        reverse_flow_steps=config.anchors.reverse_flow_steps,
                    )[0]
                    current_critic_observation = make_critic_observation(
                        current_raw_observation,
                        candidate_bank,
                        observation_encoder=observation_encoder,
                    )
                    episode_decision = 0
                    episode_return = 0.0
                    episode_simulator_steps = 0
                    episode_started = time.perf_counter()

                decision_started = time.perf_counter()
                tensor_observation = _tensor_observation(
                    current_critic_observation,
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
                    selected_noise[0].detach().cpu().numpy(),
                    dtype=np.float32,
                )
                replay_action_np = np.ascontiguousarray(
                    replay_actions[0].detach().cpu().numpy()
                )

                inference_started = time.perf_counter()
                action_chunk = policy.predict_chunk(
                    current_raw_observation,
                    noise=selected_noise_np,
                )
                inference_seconds = time.perf_counter() - inference_started

                simulator_started = time.perf_counter()
                transition, simulator_steps = execute_action_chunk(
                    env,
                    action_chunk,
                    execution_horizon,
                )
                simulator_seconds = time.perf_counter() - simulator_started
                chunk_len_executed = max(
                    0,
                    int(simulator_steps) - int(episode_simulator_steps),
                )
                episode_simulator_steps = int(simulator_steps)
                total_simulator_steps += chunk_len_executed
                env_reward = float(transition.reward)
                critic_reward = training_reward(bool(transition.success))
                finished = bool(
                    transition.success
                    or transition.terminated
                    or transition.truncated
                )

                candidate_bank_started = time.perf_counter()
                next_reference_batch = map_cartesian_joint_references(
                    anchor_mapper,
                    [transition.observation],
                    action_horizon=policy.action_chunk_size,
                )
                next_candidate_bank = make_cartesian_candidate_banks(
                    policy,
                    [transition.observation],
                    next_reference_batch.actions,
                    rng,
                    reverse_flow_steps=config.anchors.reverse_flow_steps,
                )[0]
                candidate_bank_seconds = (
                    time.perf_counter() - candidate_bank_started
                )
                observation_started = time.perf_counter()
                next_critic_observation = make_critic_observation(
                    transition.observation,
                    next_candidate_bank,
                    observation_encoder=observation_encoder,
                )
                observation_seconds = time.perf_counter() - observation_started
                buffer.add(
                    obs=current_critic_observation,
                    action=replay_action_np,
                    reward=critic_reward,
                    next_obs=next_critic_observation,
                    done=bellman_done(
                        success=bool(transition.success),
                        terminated=bool(transition.terminated),
                    ),
                    truncated=bool(transition.truncated),
                    episode_id=episode_id,
                    step_in_episode=episode_decision,
                    info={"chunk_len_executed": chunk_len_executed},
                )
                if finished and transition.success:
                    _notify_episode_success(algorithm)

                wandb_run.set_step_counts(
                    total_env_steps=total_simulator_steps,
                    total_chunk_steps=outer_index + 1,
                )
                training_started = time.perf_counter()
                training_metrics: dict[str, Any] = {}
                completed_steps = outer_index + 1
                if can_train:
                    for _ in range(config.algorithm.updates_per_step):
                        training_metrics = algorithm.train_step(
                            logging_prefix="online/policy",
                            rollout_step=completed_steps,
                        )
                training_seconds = time.perf_counter() - training_started
                actor_metrics = {
                    **_actor_diagnostics(actor),
                    **selection_metrics,
                }

                episode_decision += 1
                episode_return += env_reward
                step_record = {
                    "outer_step": outer_index + 1,
                    "episode_id": episode_id,
                    "episode_decision": episode_decision,
                    "environment_seed": config.environment_seed_start + episode_id,
                    "reward": env_reward,
                    "training_reward": critic_reward,
                    "success": bool(transition.success),
                    "terminated": bool(transition.terminated),
                    "truncated": bool(transition.truncated),
                    "simulator_steps": simulator_steps,
                    "chunk_len_executed": chunk_len_executed,
                    "total_simulator_steps": total_simulator_steps,
                    "buffer_size": len(buffer),
                    "inference_seconds": inference_seconds,
                    "simulator_seconds": simulator_seconds,
                    "candidate_bank_seconds": candidate_bank_seconds,
                    "observation_seconds": observation_seconds,
                    "training_seconds": training_seconds,
                    "decision_seconds": time.perf_counter() - decision_started,
                    "epsilon": float(actor.current_epsilon()),
                    **next_reference_batch.diagnostics(),
                    **actor_metrics,
                    **training_metrics,
                }
                if torch.cuda.is_available():
                    step_record["cuda_memory_allocated_gb"] = (
                        torch.cuda.memory_allocated(torch_device) / 1024**3
                    )
                step_stream.write(json.dumps(_jsonable(step_record), sort_keys=True) + "\n")
                print(json.dumps(_jsonable(step_record), sort_keys=True), flush=True)
                wandb_run.log_robotwin_diagnostics(
                    perf={
                        "transitions_per_second": (
                            1.0 / step_record["decision_seconds"]
                            if step_record["decision_seconds"]
                            else 0.0
                        ),
                        "cuda_memory_allocated_gb": step_record.get(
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

                current_raw_observation = transition.observation
                current_critic_observation = next_critic_observation
                if finished:
                    completed_episodes += 1
                    completed_successes += int(transition.success)
                    completed_episode_rewards.append(float(episode_return))
                    completed_episode_successes.append(bool(transition.success))
                    episode_record = {
                        "episode_id": episode_id,
                        "environment_seed": config.environment_seed_start + episode_id,
                        "success": bool(transition.success),
                        "return": episode_return,
                        "outer_decisions": episode_decision,
                        "simulator_steps": simulator_steps,
                        "elapsed_seconds": time.perf_counter() - episode_started,
                        "terminated": bool(transition.terminated),
                        "truncated": bool(transition.truncated),
                    }
                    episode_stream.write(
                        json.dumps(_jsonable(episode_record), sort_keys=True) + "\n"
                    )
                    train_prefix, buffer_prefix = _libero_metric_prefixes(
                        can_train=can_train
                    )
                    wandb_run.log(
                        _libero_episode_metrics(
                            completed_episode_rewards,
                            completed_episode_successes,
                            window_size=1,
                            total_chunk_steps=outer_index + 1,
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
                    clear_cache = (
                        completed_episodes % protocol.simulator.clear_cache_frequency == 0
                    )
                    env.close(clear_cache=clear_cache)
                    episode_id += 1
                    current_raw_observation = None
                    current_critic_observation = None

                if (
                    next_evaluation_step is not None
                    and can_train
                    and completed_steps >= next_evaluation_step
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
                        "outer_step": completed_steps,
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
                                        "outer_step": completed_steps,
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
                        completed_steps + config.evaluation.frequency
                    )

                if completed_steps % config.output.checkpoint_every == 0:
                    _save_checkpoint(
                        checkpoints_dir / f"step_{completed_steps:06d}",
                        algorithm=algorithm,
                        actor=actor,
                        outer_step=completed_steps,
                        episodes_completed=completed_episodes,
                    )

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
            outer_step=outer_budget,
            episodes_completed=completed_episodes,
        )
        summary = {
            "status": "completed",
            "task": task_spec.name,
            "outer_steps": outer_budget,
            "nominal_low_level_action_steps": (
                outer_budget * execution_horizon
            ),
            "total_simulator_steps": total_simulator_steps,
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
            "elapsed_seconds": time.perf_counter() - run_started,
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
            "gradient_updates": int(getattr(algorithm, "_n_updates", 0)),
            "total_simulator_steps": total_simulator_steps,
            "elapsed_seconds": time.perf_counter() - run_started,
        }
        _write_json(output_dir / "failure.json", failure)
        wandb_run.finish(summary=failure, exit_code=1)
        raise
    finally:
        env.close(clear_cache=True)
