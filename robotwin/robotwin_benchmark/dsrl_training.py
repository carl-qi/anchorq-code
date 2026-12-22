"""RoboTwin-specific DSRL training contracts.

The reusable SAC, MLP actor, and MLP critic live in the ``anchorq`` package.
This module owns the RoboTwin observation, PI0.5 noise-broadcast, evaluation,
and configuration contracts.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .env_adapter import RoboTwinEnvironment
from .evaluator import VideoRecorder
from .native_vector_env import NATIVE_VECTOR_BACKEND
from .observation_encoder import (
    DINO_EMBEDDING_DIM,
    DINO_EMBEDDING_KEY,
    DINO_MODEL_ID,
    DINO_MODEL_REVISION,
    ROBOT_STATE_NORMALIZATION,
)
from .rl_training import (
    EvaluationConfig,
    ObservationConfig,
    OutputConfig,
    RolloutConfig,
    _field_names,
    _integer,
    _mapping,
    _positive_float,
    _probability,
    _reject_unknown_keys,
    execute_action_chunk,
)
from .types import ACTION_DIM, RobotObservation

DSRL_NOISE_MODE = "repeat_single_noise_across_horizon"


class DSRLConfigurationError(ValueError):
    """Raised when the RoboTwin DSRL configuration is inconsistent."""


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise DSRLConfigurationError(f"{name} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise DSRLConfigurationError(f"{name} must be numeric") from exc
    if not np.isfinite(result):
        raise DSRLConfigurationError(f"{name} must be finite")
    return result


def _integer_tuple(value: Any, name: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise DSRLConfigurationError(f"{name} must be a non-empty list")
    return tuple(
        _integer(item, f"{name}[{index}]", minimum=1)
        for index, item in enumerate(value)
    )


@dataclass(frozen=True)
class DSRLNoiseConfig:
    mode: str
    dimension: int
    action_bound: float


@dataclass(frozen=True)
class DSRLAlgorithmConfig:
    buffer_capacity: int
    batch_size: int
    learning_starts: int
    actor_updates_per_transition: int
    critic_updates_per_actor_update: int
    gamma: float
    tau: float
    target_update_interval: int
    num_critics: int
    n_critics_to_sample: int
    critic_reduction: str
    pooled_critic_features: bool
    observation_featurizer_dim: int
    actor_hidden_dims: tuple[int, ...]
    actor_activation: str
    actor_use_layer_norm: bool
    actor_dropout_rate: float
    use_tanh_output: bool
    log_std_init: float
    log_std_min: float
    log_std_max: float
    critic_hidden_dims: tuple[int, ...]
    critic_activation: str
    critic_use_layer_norm: bool
    critic_dropout_rate: float
    ent_coef: str | float
    target_entropy: float
    train_actor_with_entropy: bool
    train_critic_with_entropy: bool
    train_actor_with_kl_divergence: bool
    gaussian_kl_reg: float
    actor_optimizer_lr: float
    actor_optimizer_eps: float
    actor_optimizer_weight_decay: float
    critic_optimizer_lr: float
    critic_optimizer_betas: tuple[float, float]
    critic_optimizer_eps: float
    critic_optimizer_weight_decay: float
    ent_coef_lr: float
    bc_weight: float
    bc_batch_size: int
    bc_decay_per_success: float
    bc_weight_min: float
    clip_grad_norm: float | None


@dataclass(frozen=True)
class DSRLTrainingConfig:
    schema_version: int
    name: str
    task: str
    seed: int
    environment_seed_start: int
    total_outer_steps: int
    noise: DSRLNoiseConfig
    observation: ObservationConfig
    rollout: RolloutConfig
    evaluation: EvaluationConfig
    algorithm: DSRLAlgorithmConfig
    output: OutputConfig
    source_path: Path


def load_dsrl_training_config(path: str | Path) -> DSRLTrainingConfig:
    source = Path(path).resolve()
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    root = _mapping(raw, "training config")
    if root.get("schema_version") != 1:
        raise DSRLConfigurationError("training config schema_version must be 1")
    _reject_unknown_keys(
        root,
        _field_names(DSRLTrainingConfig, exclude=("source_path",)),
        "training config",
        error=DSRLConfigurationError,
    )

    noise = _mapping(root.get("noise"), "noise")
    observation = _mapping(root.get("observation"), "observation")
    dinov2_model = str(observation.get("dinov2_model", "")).strip()
    if dinov2_model != DINO_MODEL_ID:
        raise DSRLConfigurationError(
            f"observation.dinov2_model must be {DINO_MODEL_ID!r}"
        )
    dinov2_revision = str(observation.get("dinov2_revision", "")).strip()
    if dinov2_revision != DINO_MODEL_REVISION:
        raise DSRLConfigurationError(
            "observation.dinov2_revision must be the pinned revision "
            f"{DINO_MODEL_REVISION}"
        )
    robot_state_normalization = str(
        observation.get("robot_state_normalization", "")
    ).strip()
    if robot_state_normalization != ROBOT_STATE_NORMALIZATION:
        raise DSRLConfigurationError(
            "observation.robot_state_normalization must be "
            f"{ROBOT_STATE_NORMALIZATION!r}"
        )
    rollout = _mapping(root.get("rollout"), "rollout")
    evaluation = _mapping(root.get("evaluation"), "evaluation")
    algorithm = _mapping(root.get("algorithm"), "algorithm")
    output = _mapping(root.get("output"), "output")
    for section, schema, section_name in (
        (noise, DSRLNoiseConfig, "noise"),
        (observation, ObservationConfig, "observation"),
        (rollout, RolloutConfig, "rollout"),
        (evaluation, EvaluationConfig, "evaluation"),
        (algorithm, DSRLAlgorithmConfig, "algorithm"),
        (output, OutputConfig, "output"),
    ):
        _reject_unknown_keys(
            section,
            _field_names(schema),
            section_name,
            error=DSRLConfigurationError,
        )

    noise_mode = str(noise.get("mode", "")).strip()
    if noise_mode != DSRL_NOISE_MODE:
        raise DSRLConfigurationError(
            f"noise.mode must be {DSRL_NOISE_MODE!r}"
        )
    rollout_backend = str(rollout.get("backend", "")).strip().lower()
    if rollout_backend != NATIVE_VECTOR_BACKEND:
        raise DSRLConfigurationError(
            "RoboTwin DSRL currently requires rollout.backend="
            f"{NATIVE_VECTOR_BACKEND!r}"
        )
    rollout_num_envs = _integer(
        rollout.get("num_envs"),
        "rollout.num_envs",
        minimum=1,
    )

    num_critics = _integer(
        algorithm.get("num_critics"),
        "algorithm.num_critics",
        minimum=2,
    )
    n_critics_to_sample = _integer(
        algorithm.get("n_critics_to_sample"),
        "algorithm.n_critics_to_sample",
        minimum=1,
    )
    if n_critics_to_sample > num_critics:
        raise DSRLConfigurationError(
            "algorithm.n_critics_to_sample cannot exceed num_critics"
        )
    critic_reduction = str(algorithm.get("critic_reduction", "")).lower()
    if critic_reduction not in {"mean", "min"}:
        raise DSRLConfigurationError(
            "algorithm.critic_reduction must be 'mean' or 'min'"
        )
    ent_coef_raw = algorithm.get("ent_coef")
    if isinstance(ent_coef_raw, str):
        ent_coef: str | float = ent_coef_raw.strip().lower()
        if ent_coef != "auto":
            raise DSRLConfigurationError(
                "algorithm.ent_coef must be numeric or 'auto'"
            )
    else:
        ent_coef = _positive_float(
            ent_coef_raw,
            "algorithm.ent_coef",
            allow_zero=True,
        )
    critic_betas_raw = algorithm.get("critic_optimizer_betas")
    if not isinstance(critic_betas_raw, list) or len(critic_betas_raw) != 2:
        raise DSRLConfigurationError(
            "algorithm.critic_optimizer_betas must contain two values"
        )
    critic_betas = tuple(
        _probability(value, f"algorithm.critic_optimizer_betas[{index}]")
        for index, value in enumerate(critic_betas_raw)
    )
    clip_grad_norm_raw = algorithm.get("clip_grad_norm")
    clip_grad_norm = (
        None
        if clip_grad_norm_raw is None
        else _positive_float(
            clip_grad_norm_raw,
            "algorithm.clip_grad_norm",
        )
    )
    log_std_min = _number(
        algorithm.get("log_std_min"),
        "algorithm.log_std_min",
    )
    log_std_max = _number(
        algorithm.get("log_std_max"),
        "algorithm.log_std_max",
    )
    if log_std_min >= log_std_max:
        raise DSRLConfigurationError(
            "algorithm.log_std_min must be below log_std_max"
        )
    bc_weight = _positive_float(
        algorithm.get("bc_weight"),
        "algorithm.bc_weight",
        allow_zero=True,
    )
    if bc_weight != 0.0:
        raise DSRLConfigurationError(
            "RoboTwin DSRL has no warmstart-noise demo contract; "
            "algorithm.bc_weight must be 0"
        )
    total_outer_steps = _integer(
        root.get("total_outer_steps"),
        "total_outer_steps",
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
        raise DSRLConfigurationError("evaluation.frequency must be non-negative")
    checkpoint_every = _integer(
        output.get("checkpoint_every"),
        "output.checkpoint_every",
        minimum=1,
    )
    if rollout_backend == NATIVE_VECTOR_BACKEND:
        if total_outer_steps % rollout_num_envs:
            raise DSRLConfigurationError(
                "total_outer_steps must be divisible by rollout.num_envs for "
                "native vector training"
            )
        if learning_starts % rollout_num_envs:
            raise DSRLConfigurationError(
                "algorithm.learning_starts must be divisible by rollout.num_envs "
                "so the first vector batch cannot straddle the LIBERO collection "
                "boundary"
            )
        if evaluation_frequency and evaluation_frequency % rollout_num_envs:
            raise DSRLConfigurationError(
                "evaluation.frequency must be divisible by rollout.num_envs "
                "for exact transition-based evaluation cadence"
            )
        if checkpoint_every % rollout_num_envs:
            raise DSRLConfigurationError(
                "output.checkpoint_every must be divisible by rollout.num_envs "
                "for exact transition-based checkpoint cadence"
            )

    return DSRLTrainingConfig(
        schema_version=1,
        name=str(root.get("name", "")).strip(),
        task=str(root.get("task", "")).strip(),
        seed=_integer(root.get("seed"), "seed"),
        environment_seed_start=_integer(
            root.get("environment_seed_start"),
            "environment_seed_start",
        ),
        total_outer_steps=total_outer_steps,
        noise=DSRLNoiseConfig(
            mode=noise_mode,
            dimension=_integer(
                noise.get("dimension"),
                "noise.dimension",
                minimum=1,
            ),
            action_bound=_positive_float(
                noise.get("action_bound"),
                "noise.action_bound",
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
        algorithm=DSRLAlgorithmConfig(
            buffer_capacity=_integer(
                algorithm.get("buffer_capacity"),
                "algorithm.buffer_capacity",
                minimum=1,
            ),
            batch_size=_integer(
                algorithm.get("batch_size"),
                "algorithm.batch_size",
                minimum=1,
            ),
            learning_starts=learning_starts,
            actor_updates_per_transition=_integer(
                algorithm.get("actor_updates_per_transition"),
                "algorithm.actor_updates_per_transition",
                minimum=1,
            ),
            critic_updates_per_actor_update=_integer(
                algorithm.get("critic_updates_per_actor_update"),
                "algorithm.critic_updates_per_actor_update",
                minimum=1,
            ),
            gamma=_probability(algorithm.get("gamma"), "algorithm.gamma"),
            tau=_probability(algorithm.get("tau"), "algorithm.tau"),
            target_update_interval=_integer(
                algorithm.get("target_update_interval"),
                "algorithm.target_update_interval",
                minimum=1,
            ),
            num_critics=num_critics,
            n_critics_to_sample=n_critics_to_sample,
            critic_reduction=critic_reduction,
            pooled_critic_features=bool(
                algorithm.get("pooled_critic_features")
            ),
            observation_featurizer_dim=_integer(
                algorithm.get("observation_featurizer_dim"),
                "algorithm.observation_featurizer_dim",
                minimum=1,
            ),
            actor_hidden_dims=_integer_tuple(
                algorithm.get("actor_hidden_dims"),
                "algorithm.actor_hidden_dims",
            ),
            actor_activation=str(
                algorithm.get("actor_activation", "relu")
            ).strip(),
            actor_use_layer_norm=bool(
                algorithm.get("actor_use_layer_norm")
            ),
            actor_dropout_rate=_probability(
                algorithm.get("actor_dropout_rate"),
                "algorithm.actor_dropout_rate",
            ),
            use_tanh_output=bool(algorithm.get("use_tanh_output")),
            log_std_init=_number(
                algorithm.get("log_std_init"),
                "algorithm.log_std_init",
            ),
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            critic_hidden_dims=_integer_tuple(
                algorithm.get("critic_hidden_dims"),
                "algorithm.critic_hidden_dims",
            ),
            critic_activation=str(
                algorithm.get("critic_activation", "relu")
            ).strip(),
            critic_use_layer_norm=bool(
                algorithm.get("critic_use_layer_norm")
            ),
            critic_dropout_rate=_probability(
                algorithm.get("critic_dropout_rate"),
                "algorithm.critic_dropout_rate",
            ),
            ent_coef=ent_coef,
            target_entropy=_number(
                algorithm.get("target_entropy"),
                "algorithm.target_entropy",
            ),
            train_actor_with_entropy=bool(
                algorithm.get("train_actor_with_entropy")
            ),
            train_critic_with_entropy=bool(
                algorithm.get("train_critic_with_entropy")
            ),
            train_actor_with_kl_divergence=bool(
                algorithm.get("train_actor_with_kl_divergence")
            ),
            gaussian_kl_reg=_positive_float(
                algorithm.get("gaussian_kl_reg"),
                "algorithm.gaussian_kl_reg",
                allow_zero=True,
            ),
            actor_optimizer_lr=_positive_float(
                algorithm.get("actor_optimizer_lr"),
                "algorithm.actor_optimizer_lr",
            ),
            actor_optimizer_eps=_positive_float(
                algorithm.get("actor_optimizer_eps"),
                "algorithm.actor_optimizer_eps",
            ),
            actor_optimizer_weight_decay=_positive_float(
                algorithm.get("actor_optimizer_weight_decay"),
                "algorithm.actor_optimizer_weight_decay",
                allow_zero=True,
            ),
            critic_optimizer_lr=_positive_float(
                algorithm.get("critic_optimizer_lr"),
                "algorithm.critic_optimizer_lr",
            ),
            critic_optimizer_betas=critic_betas,
            critic_optimizer_eps=_positive_float(
                algorithm.get("critic_optimizer_eps"),
                "algorithm.critic_optimizer_eps",
            ),
            critic_optimizer_weight_decay=_positive_float(
                algorithm.get("critic_optimizer_weight_decay"),
                "algorithm.critic_optimizer_weight_decay",
                allow_zero=True,
            ),
            ent_coef_lr=_positive_float(
                algorithm.get("ent_coef_lr"),
                "algorithm.ent_coef_lr",
            ),
            bc_weight=bc_weight,
            bc_batch_size=_integer(
                algorithm.get("bc_batch_size"),
                "algorithm.bc_batch_size",
                minimum=1,
            ),
            bc_decay_per_success=_probability(
                algorithm.get("bc_decay_per_success"),
                "algorithm.bc_decay_per_success",
            ),
            bc_weight_min=_positive_float(
                algorithm.get("bc_weight_min"),
                "algorithm.bc_weight_min",
                allow_zero=True,
            ),
            clip_grad_norm=clip_grad_norm,
        ),
        output=OutputConfig(checkpoint_every=checkpoint_every),
        source_path=source,
    )


def make_dsrl_observations(
    observations: Sequence[RobotObservation],
    *,
    observation_encoder,
) -> list[dict[str, np.ndarray]]:
    """Build batched observations shared with the Candidate-Q critic."""
    return observation_encoder.encode(observations)


def make_dsrl_observation(
    observation: RobotObservation,
    *,
    observation_encoder,
) -> dict[str, np.ndarray]:
    return make_dsrl_observations(
        [observation],
        observation_encoder=observation_encoder,
    )[0]


def expand_dsrl_noise(
    noise: np.ndarray,
    *,
    action_horizon: int,
    noise_dim: int,
) -> np.ndarray:
    """Repeat one DSRL noise vector across PI0.5's action horizon.

    This is the same conversion used by
    ``anchorq.utils.pi0_integration.pi0_infer_with_noise``.
    """
    array = np.asarray(noise, dtype=np.float32)
    if array.ndim == 1:
        array = array[None, :]
    expected = (array.shape[0], noise_dim)
    if array.shape != expected:
        raise ValueError(f"DSRL noise must have shape {expected}, got {array.shape}")
    if action_horizon <= 0:
        raise ValueError("action_horizon must be positive")
    if not np.isfinite(array).all():
        raise ValueError("DSRL noise contains non-finite values")
    return np.ascontiguousarray(
        np.repeat(array[:, None, :], action_horizon, axis=1),
        dtype=np.float32,
    )


def _tensor_observation(
    observation: dict[str, np.ndarray],
    device,
) -> dict[str, Any]:
    import torch

    return {
        key: torch.as_tensor(value, device=device).unsqueeze(0)
        for key, value in observation.items()
    }


def _build_dsrl(
    config: DSRLTrainingConfig,
    *,
    device,
    logger=None,
    step_tracker=None,
):
    """Instantiate the shared LIBERO MLP/SAC implementation."""
    import gymnasium as gym
    from anchorq.algorithms.sac import SAC, SACConfig
    from anchorq.buffers.replay_buffer import ReplayBuffer
    from anchorq.modules.mlp import (
        MLPActor,
        MLPActorConfig,
        MLPCritic,
        MLPCriticConfig,
    )

    algorithm_config = config.algorithm
    observation_space = gym.spaces.Dict(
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
    action_space = gym.spaces.Box(
        low=-config.noise.action_bound,
        high=config.noise.action_bound,
        shape=(config.noise.dimension,),
        dtype=np.float32,
    )
    featurizer = {
        key: [algorithm_config.observation_featurizer_dim]
        for key in observation_space.spaces
    }
    actor = MLPActor(
        MLPActorConfig(
            observation_space=observation_space,
            action_space=action_space,
            hidden_dims=algorithm_config.actor_hidden_dims,
            activation=algorithm_config.actor_activation,
            use_layer_norm=algorithm_config.actor_use_layer_norm,
            dropout_rate=algorithm_config.actor_dropout_rate,
            use_tanh_output=algorithm_config.use_tanh_output,
            log_std_init=algorithm_config.log_std_init,
            log_std_min=algorithm_config.log_std_min,
            log_std_max=algorithm_config.log_std_max,
            deterministic=False,
            featurizer=featurizer,
        )
    ).to(device)
    critic = MLPCritic(
        MLPCriticConfig(
            observation_space=observation_space,
            action_space=action_space,
            hidden_dims=algorithm_config.critic_hidden_dims,
            activation=algorithm_config.critic_activation,
            use_layer_norm=algorithm_config.critic_use_layer_norm,
            dropout_rate=algorithm_config.critic_dropout_rate,
            featurizer=featurizer,
            use_action=True,
        )
    ).to(device)
    buffer = ReplayBuffer(capacity=algorithm_config.buffer_capacity)
    shared_config = SACConfig(
        action_space=action_space,
        actor=actor,
        critic=critic,
        buffer=buffer,
        logger=logger,
        learning_starts=algorithm_config.learning_starts,
        ent_coef=algorithm_config.ent_coef,
        target_entropy=algorithm_config.target_entropy,
        target_update_interval=algorithm_config.target_update_interval,
        gamma=algorithm_config.gamma,
        compute_chunked_gamma=False,
        tau=algorithm_config.tau,
        pooled_critic_features=algorithm_config.pooled_critic_features,
        batch_size=algorithm_config.batch_size,
        n_critics_to_sample=algorithm_config.n_critics_to_sample,
        num_critics=algorithm_config.num_critics,
        critic_reduction=algorithm_config.critic_reduction,
        num_critic_updates_per_actor_update=(
            algorithm_config.critic_updates_per_actor_update
        ),
        num_updates_per_train_step=1,
        train_critic_with_entropy=(
            algorithm_config.train_critic_with_entropy
        ),
        train_actor_with_entropy=algorithm_config.train_actor_with_entropy,
        train_actor_with_kl_divergence=(
            algorithm_config.train_actor_with_kl_divergence
        ),
        actor_optimizer_lr=algorithm_config.actor_optimizer_lr,
        actor_optimizer_eps=algorithm_config.actor_optimizer_eps,
        actor_optimizer_weight_decay=(
            algorithm_config.actor_optimizer_weight_decay
        ),
        critic_optimizer_lr=algorithm_config.critic_optimizer_lr,
        critic_optimizer_betas=algorithm_config.critic_optimizer_betas,
        critic_optimizer_eps=algorithm_config.critic_optimizer_eps,
        critic_optimizer_weight_decay=(
            algorithm_config.critic_optimizer_weight_decay
        ),
        ent_coef_lr=algorithm_config.ent_coef_lr,
        clip_grad_norm=algorithm_config.clip_grad_norm,
        bc_weight=algorithm_config.bc_weight,
        bc_batch_size=algorithm_config.bc_batch_size,
        bc_decay_per_success=algorithm_config.bc_decay_per_success,
        bc_weight_min=algorithm_config.bc_weight_min,
        gaussian_kl_reg=algorithm_config.gaussian_kl_reg,
    )
    algorithm = SAC(shared_config)
    if step_tracker is not None:
        algorithm.set_step_tracker(step_tracker)
    return algorithm, actor, buffer


def _run_dsrl_evaluation(
    *,
    config: DSRLTrainingConfig,
    protocol,
    task_spec,
    robotwin_root: str | Path,
    policy,
    actor,
    observation_encoder,
    device,
    evaluation_round: int,
    video_dir: str | Path | None = None,
    environment_factory=None,
    vector_environment_factory=None,
) -> tuple[dict[str, float | int], list[dict[str, Any]], dict[str, float | int]]:
    """Run held-out deterministic DSRL episodes."""
    if (
        config.rollout.backend == NATIVE_VECTOR_BACKEND
        and environment_factory is None
    ):
        from .native_vector_evaluation import run_native_vector_dsrl_evaluation

        return run_native_vector_dsrl_evaluation(
            config=config,
            protocol=protocol,
            task_spec=task_spec,
            robotwin_root=robotwin_root,
            policy=policy,
            actor=actor,
            observation_encoder=observation_encoder,
            device=device,
            evaluation_round=evaluation_round,
            video_dir=video_dir,
            vector_environment_factory=vector_environment_factory,
        )

    import torch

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
    actor_training = bool(actor.training)
    actor.eval()

    rewards: list[float] = []
    successes: list[bool] = []
    policy_decision_counts: list[int] = []
    simulator_step_counts: list[int] = []
    episode_records: list[dict[str, Any]] = []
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
                        raise DSRLConfigurationError(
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
                        observation_started = time.perf_counter()
                        dsrl_observation = make_dsrl_observation(
                            observation,
                            observation_encoder=observation_encoder,
                        )
                        observation_seconds += (
                            time.perf_counter() - observation_started
                        )
                        with torch.inference_mode():
                            noise, _ = actor.act(
                                _tensor_observation(
                                    dsrl_observation,
                                    torch_device,
                                ),
                                deterministic=True,
                            )
                        expanded_noise = expand_dsrl_noise(
                            noise.detach().cpu().numpy(),
                            action_horizon=policy.action_chunk_size,
                            noise_dim=config.noise.dimension,
                        )[0]
                        inference_started = time.perf_counter()
                        action_chunk = policy.predict_chunk(
                            observation,
                            noise=expanded_noise,
                        )
                        inference_seconds += (
                            time.perf_counter() - inference_started
                        )
                        simulator_started = time.perf_counter()
                        transition, simulator_steps = execute_action_chunk(
                            env,
                            action_chunk,
                            protocol.policy.execution_horizon,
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
        actor.train(actor_training)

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
        "elapsed_seconds": time.perf_counter() - evaluation_started,
        "observation_seconds": observation_seconds,
        "policy_inference_seconds": inference_seconds,
        "simulator_seconds": simulator_seconds,
        "policy_decisions": policy_decisions,
        "simulator_steps": int(sum(simulator_step_counts)),
    }
    return metrics, episode_records, timing


def run_dsrl_training(
    *,
    config: DSRLTrainingConfig,
    protocol,
    task_spec,
    runtime_lock: dict[str, Any],
    robotwin_root: str | Path,
    checkpoint: str | None,
    device: str,
    output_root: str | Path,
    total_outer_steps: int | None = None,
) -> Path:
    """Run RoboTwin DSRL using the native vector backend."""
    if config.rollout.backend != NATIVE_VECTOR_BACKEND:
        raise DSRLConfigurationError(
            "RoboTwin DSRL currently supports only the native vector backend"
        )
    from .native_vector_dsrl_training import run_native_vector_dsrl_training

    return run_native_vector_dsrl_training(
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
