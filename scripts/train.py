#!/usr/bin/env python3
"""Train AnchorQ (code name: FRS candidate-Q) online on LIBERO.

Usage (from the repository root)::

    python scripts/train.py \\
        env.task_id=13 \\
        training.seed=0 \\
        logging.wandb_group=<group> \\
        logging.wandb_name=<run>_seed0

The default config is ``anchorq/configs/libero_online_rl_frs_candidate_q.yaml``.
Its ``online_algorithm`` section (``anchorq/configs/algorithm/frs_candidate_q.yaml``)
is the base candidate-Q configuration, not the paper's AnchorQ settings: the
paper presets in ``anchorq/configs/experiment/`` override it (particle tilting,
random prior functions, adaptive beta/sigma, ...). Apply one with
``+experiment=<preset>``; the anchorq_* presets run with this script::

    python scripts/train.py +experiment=anchorq_libero15 env.task_id=79 training.seed=0

Only ``alg.online_alg_name=frs_candidate_q`` is supported. DSRL is trained
with ``scripts/train_dsrl.py``.
"""

import copy
import os
import sys

# Configure headless rendering for MuJoCo before any simulator import.
if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"
# pi0.5 runs on JAX next to the torch critics and DINOv2; do not let JAX
# preallocate most of the GPU.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import torch
from hydra import main as hydra_main
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from rich import print as rprint

# Process-wide torch numerics of the paper runs: the training entry point
# enabled cuDNN autotuning and TF32 float32 matmuls at import time. The DINOv2
# embeddings, the critics and therefore the selected candidates depend on
# these settings, so keep them to reproduce the paper numerics.
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

from anchorq.algorithms.frs_candidate_q import (
    FRSCandidateQ,
    FRSCandidateQConfig,
)
from anchorq.buffers.prioritized_replay_buffer import PrioritizedReplayBuffer
from anchorq.envs.discrete_action_wrapper import FRS_CANDIDATE_BANK_KEY
from anchorq.modules.frs_candidate_q import (
    FRSCandidateActor,
    FRSCandidateCritic,
    FRSCandidateCriticEnsemble,
    FRSParticleTiltActor,
)
from anchorq.rollouts.rollout_worker import RolloutWorker
from anchorq.runners.serial_runner import SerialRunner
from anchorq.utils.training_utils import load_checkpoint, save_checkpoint, setup_training

SUPPORTED_ONLINE_ALGORITHM = "frs_candidate_q"
# Value of the overrides a paper preset (anchorq/configs/experiment/) leaves to
# the command line: env.task_id, training.seed and the hard-10 demo stem.
# Hydra's ??? cannot mark them: merging ??? over a base-config value keeps it.
REQUIRED = "REQUIRED"


def _check_preset_overrides(cfg: DictConfig) -> None:
    """Fail fast on a DSRL preset, on a required value the command line did not
    set, and on a warm-start demo that does not exist (the loader would skip
    it with a warning)."""
    choices = HydraConfig.get().runtime.choices if HydraConfig.initialized() else {}
    preset = choices.get("experiment")
    if preset is not None and str(preset).startswith("dsrl_"):
        raise ValueError(
            f"+experiment={preset} is a DSRL preset: run it with scripts/train_dsrl.py "
            "(scripts/train.py runs the anchorq_* presets)."
        )

    def required(node, prefix=""):
        if isinstance(node, dict):
            for key, value in node.items():
                yield from required(value, f"{prefix}{key}.")
        elif node == REQUIRED:
            yield prefix[:-1]

    unset = sorted(set(required(OmegaConf.to_container(cfg))) | OmegaConf.missing_keys(cfg))
    if unset:
        raise ValueError(
            f"required config values are not set: {', '.join(unset)}. Pass them as "
            "overrides, e.g. env.task_id=79 training.seed=0; training.warmstart_demo_path "
            "is the stem of a demo recorded with scripts/frs_libero_mwe.py --record-demo "
            "(e.g. outputs/frs_mwe/demos/task3_ep0)."
        )
    stem = OmegaConf.select(cfg, "training.warmstart_demo_path", default=None)
    if stem:
        # The same two candidates SerialRunner._load_warmstart_demo tries.
        stem = str(stem)
        if not any(os.path.exists(p) for p in (stem + "_raw.npz", stem.replace("_noise.npz", "_raw.npz"))):
            raise FileNotFoundError(
                f"training.warmstart_demo_path={stem}: {stem}_raw.npz does not exist. Demos "
                "are read from local disk; pass the stem of one recorded with "
                "scripts/frs_libero_mwe.py --record-demo."
            )


def _validate_config(cfg: DictConfig) -> None:
    """Reject unsupported settings before the expensive setup (pi0.5, DINOv2,
    simulator) starts."""
    online_alg_name = str(
        OmegaConf.select(cfg, "alg.online_alg_name", default="")
    ).lower()
    if online_alg_name != SUPPORTED_ONLINE_ALGORITHM:
        raise ValueError(
            "scripts/train.py only trains AnchorQ "
            f"(alg.online_alg_name={SUPPORTED_ONLINE_ALGORITHM}); got "
            f"{online_alg_name!r}. Use scripts/train_dsrl.py for DSRL."
        )
    if OmegaConf.select(cfg, "offline_algorithm", default=None) is not None:
        raise ValueError("Offline pretraining is not supported with FRSCandidateQ.")
    if int(cfg.training.num_rollouts) <= 0:
        raise ValueError(
            "training.num_rollouts must be > 0. To evaluate a checkpoint, use "
            "scripts/eval_frs_candidate_q.py."
        )
    online_algorithm_cfg = OmegaConf.select(cfg, "online_algorithm", default=None)
    if online_algorithm_cfg is None:
        raise ValueError("online_algorithm config is required when num_rollouts > 0")


@hydra_main(
    version_base=None,
    config_path="../anchorq/configs",
    config_name="libero_online_rl_frs_candidate_q",
)
def main(cfg: DictConfig):
    """Main training function."""

    _check_preset_overrides(cfg)
    OmegaConf.resolve(cfg)
    _validate_config(cfg)

    # Setup all training components
    components = setup_training(cfg)

    # Extract components for easier access
    cfg = components.cfg
    device = components.device
    env = components.env
    eval_env = components.eval_env
    remove_obs_keys = components.remove_obs_keys
    success_bonus_fn = components.success_bonus_fn
    save_dir = components.save_dir
    logger = components.logger
    wandb_logger = components.wandb_logger

    logger.info(f"Success bonus function: {success_bonus_fn}")

    online_algorithm_cfg = OmegaConf.select(cfg, "online_algorithm", default=None)
    online_algo_dict = OmegaConf.to_container(online_algorithm_cfg)
    online_algo_config = FRSCandidateQConfig(**online_algo_dict)

    # ------------------------------------------------------------------
    # FRS candidate-Q. The environment publishes one full reversed-noise
    # trajectory (anchor) per coarse action. The critic ensemble scores
    # Q(s, z_c); the actor explores over the coarse candidate indices, and the
    # particle actor additionally tilts the executed noise around the anchors.
    # ------------------------------------------------------------------

    # Warmstart demos store a coarse discrete_idx rather than the
    # state-conditioned FRS candidate bank. SerialRunner rebuilds the bank by
    # replaying each demo observation through the env wrapper's own
    # reverse_flow path, then selects the demonstrated row as the executed noise
    # trajectory (see ``SerialRunner._rebuild_demo_candidate_banks``).
    warmstart_path = OmegaConf.select(
        cfg, "training.warmstart_demo_path", default=None
    )

    single_obs_space = (
        env.single_observation_space
        if hasattr(env, "single_observation_space")
        else env.observation_space
    )
    single_action_space = (
        env.single_action_space
        if hasattr(env, "single_action_space")
        else env.action_space
    )
    if not hasattr(single_action_space, "n"):
        raise TypeError("FRSCandidateQ requires a discrete action space.")
    num_actions = int(single_action_space.n)
    if FRS_CANDIDATE_BANK_KEY not in single_obs_space.spaces:
        raise ValueError(
            "FRSCandidateQ requires env.frs_candidate_bank=true so each "
            "observation contains the aligned reversed-noise candidates."
        )
    if FRS_CANDIDATE_BANK_KEY in remove_obs_keys:
        raise ValueError(
            f"Do not include {FRS_CANDIDATE_BANK_KEY!r} in extra_keys_to_drop."
        )
    candidate_space = single_obs_space.spaces[FRS_CANDIDATE_BANK_KEY]
    if len(candidate_space.shape) != 3:
        raise ValueError(
            "FRS candidate bank must have shape (actions, horizon, latent), "
            f"got {candidate_space.shape}."
        )
    if int(candidate_space.shape[0]) != num_actions:
        raise ValueError(
            "Candidate bank/action-space mismatch: "
            f"{candidate_space.shape[0]} rows vs {num_actions} actions."
        )
    candidate_shape = tuple(int(v) for v in candidate_space.shape[1:])

    critic_obs_space = copy.deepcopy(single_obs_space)
    critic_obs_space.spaces.pop(FRS_CANDIDATE_BANK_KEY)
    for key in list(critic_obs_space.spaces.keys()):
        space = critic_obs_space.spaces[key]
        if key in remove_obs_keys or getattr(space, "shape", None) is None:
            critic_obs_space.spaces.pop(key, None)
    if not critic_obs_space.spaces:
        raise ValueError("FRSCandidateQ critic has no observation inputs.")

    feature_dim = int(online_algo_config.obs_feature_dim)
    featurizer = {
        key: [feature_dim] for key in critic_obs_space.spaces.keys()
    }
    image_encoder_type = OmegaConf.select(
        cfg, "model.image_encoder_type", default=None
    )
    critic_kwargs = {
        "observation_space": critic_obs_space,
        "candidate_shape": candidate_shape,
        "obs_feature_dim": feature_dim,
        "noise_feature_dim": int(online_algo_config.noise_feature_dim),
        "hidden_dim": int(online_algo_config.hidden_dim),
        "featurizer": featurizer,
        "image_encoder_type": image_encoder_type,
        "impala_nn_scale": OmegaConf.select(
            cfg, "model.impala_nn_scale", default=1
        ),
        "impala_num_blocks_per_stack": OmegaConf.select(
            cfg, "model.impala_num_blocks_per_stack", default=2
        ),
    }
    # Random prior functions: one FROZEN random-init critic per head; the
    # ensemble adds rpf_prior_scale*prior_i to head i. Off -> prior_critics is
    # None. The priors are constructed BEFORE the trainable heads, which fixes
    # the order in which parameter initialization consumes the torch RNG.
    _rpf_on = bool(online_algo_config.random_prior_functions)
    prior_critics = None
    if _rpf_on:
        prior_critics = [
            FRSCandidateCritic(**critic_kwargs)
            for _ in range(int(online_algo_config.num_critics))
        ]
    critic_ensemble = FRSCandidateCriticEnsemble(
        [
            FRSCandidateCritic(**critic_kwargs)
            for _ in range(int(online_algo_config.num_critics))
        ],
        # Must be forwarded: FRSCandidateQ asserts the ensemble's
        # reduction matches the config, and pooled_critic_features
        # decides whether the heads share one trunk (DSRL default) or
        # are fully independent.
        reduction=online_algo_config.critic_reduction,
        pooled_critic_features=online_algo_config.pooled_critic_features,
        prior_critics=prior_critics,
        rpf_prior_scale=float(online_algo_config.rpf_prior_scale),
    ).to(device)
    particle_mode = str(online_algo_config.particle_mode).lower()
    # Gate on the sigma REACH = max(end, start), matching the actor's own
    # tilting_enabled logic, NOT just the end sigma: a reverse anneal
    # (start=0.3 -> end=0.0) must still construct the particle actor, or the
    # whole anneal would be silently inert.
    _sigma_reach = max(
        float(online_algo_config.particle_sigma),
        float(online_algo_config.particle_sigma_start),
    )
    use_particles = (
        particle_mode != "none"
        and int(online_algo_config.particle_count) > 0
        and _sigma_reach > 0.0
    )
    if not use_particles and particle_mode != "none":
        # The plain candidate actor ignores every tilt setting; make that visible.
        logger.warning(
            f"particle_mode={particle_mode!r} but particle_count or the sigma "
            "reach is 0 -> constructing the plain FRSCandidateActor (no tilting)."
        )
    if use_particles:
        # Coarse-to-fine: eps-greedy over cardinal directions, then a
        # Q-weighted barycenter of particles around the winning center.
        candidate_actor = FRSParticleTiltActor(
            critic_ensemble,
            num_actions=num_actions,
            eps_start=online_algo_config.eps_start,
            eps_end=online_algo_config.eps_end,
            eps_decay_steps=online_algo_config.eps_decay_steps,
            num_particles=int(online_algo_config.particle_count),
            particle_sigma=float(online_algo_config.particle_sigma),
            particle_temperature=float(online_algo_config.particle_temperature),
            mode=particle_mode,
            include_center=bool(online_algo_config.particle_include_center),
            particle_sigma_start=float(online_algo_config.particle_sigma_start),
            particle_sigma_anneal_steps=int(
                online_algo_config.particle_sigma_anneal_steps
            ),
            adaptive_beta_from_sigma_q=bool(
                online_algo_config.adaptive_beta_from_sigma_q
            ),
            adaptive_beta_sigma_floor=float(
                online_algo_config.adaptive_beta_sigma_floor
            ),
            adaptive_sigma_from_sigma_q=bool(
                online_algo_config.adaptive_sigma_from_sigma_q
            ),
            sigma_min=float(online_algo_config.sigma_min),
            sigma_max=float(online_algo_config.sigma_max),
        ).to(device)
    else:
        candidate_actor = FRSCandidateActor(
            critic_ensemble,
            num_actions=num_actions,
            eps_start=online_algo_config.eps_start,
            eps_end=online_algo_config.eps_end,
            eps_decay_steps=online_algo_config.eps_decay_steps,
        ).to(device)
    buffer = PrioritizedReplayBuffer(
        capacity=cfg.buffer.capacity,
        n_step=online_algo_config.n_step,
        gamma=online_algo_config.gamma,
        alpha=online_algo_config.prior_alpha,
        remove_obs_keys=remove_obs_keys,
        post_transforms=(
            [success_bonus_fn] if success_bonus_fn is not None else []
        ),
    )

    online_algo_config.env = env
    online_algo_config.actor = candidate_actor
    online_algo_config.critics = critic_ensemble
    online_algo_config.buffer = buffer
    online_algo_config.action_space = single_action_space
    online_algo_config.logger = wandb_logger
    algorithm = FRSCandidateQ(online_algo_config)
    logger.info(
        "FRSCandidateQ: "
        f"actions={num_actions}, candidate_shape={candidate_shape}, "
        f"critics={online_algo_config.num_critics}, device={device}, "
        f"noise_sigma={online_algo_config.candidate_noise_sigma}, "
        f"particles={particle_mode}"
        + (
            f"(M={online_algo_config.particle_count},"
            f"sigma={online_algo_config.particle_sigma},"
            f"T={online_algo_config.particle_temperature})"
            if use_particles
            else ""
        )
    )

    if cfg.training.load_dir is not None:
        logger.info(f"Loading checkpoint from {cfg.training.load_dir}")
        load_checkpoint(algorithm, cfg.training.load_dir)

    rollout_worker = RolloutWorker(
        env=env,
        buffer=buffer,
        num_rollouts=1,
        actor=candidate_actor,
        device=device,
        count_by="step",
        num_envs=cfg.training.num_envs,
    )
    runner = SerialRunner(
        env=env,
        eval_env=eval_env,
        algorithm=algorithm,
        buffer=buffer,
        actor=candidate_actor,
        rollout_worker=rollout_worker,
        num_rollouts=cfg.training.num_rollouts,
        eval_freq=(
            cfg.eval.eval_freq
            if cfg.eval.eval_freq is not None
            else cfg.training.num_rollouts // 100
        ),
        eval_kwargs={
            "num_episodes": cfg.eval.eval_num_episodes,
            "record_video": cfg.eval.eval_record_video,
        },
        logger=wandb_logger,
        eval_on_first_step=cfg.eval.eval_on_first_step,
        warmstart_demo_path=warmstart_path,
        warmstart_rebuild_candidate_bank=True,
        warmstart_reward_offset=OmegaConf.select(
            cfg, "training.warmstart_reward_offset", default=None
        ),
        dinov2_model=components.dinov2_model,
        dinov2_processor=components.dinov2_processor,
        dino_image_keys=components.dino_image_keys,
        # Periodic checkpointing. BaseAlgorithm.save() writes
        # critics/target_critics/optimizer + step_counter every
        # save_interval outer decisions to save_dir=<output>/checkpoints/<step>/.
        # Without these two kwargs the runner's _save_checkpoint guard is
        # False, so NOTHING is saved during training (only the final /
        # KeyboardInterrupt saves fire). NOTE: the replay buffer and the
        # actor's _act_step (eps + sigma-anneal schedules) are NOT part of
        # the checkpoint, so a resume restores weights/optimizer/step but
        # restarts data collection and resets those schedules.
        save_dir=save_dir,
        save_interval=int(cfg.training.save_interval),
        # One row per evaluation, for scripts/export_local_curves.py.
        evaluations_path=os.path.join(os.path.dirname(save_dir), "evaluations.csv"),
        # Also upload every saved checkpoint (~0.2 GB) to W&B; off by default.
        log_checkpoint_artifacts=bool(
            OmegaConf.select(cfg, "logging.log_checkpoint_artifacts", default=False)
        ),
        # Replay-buffer checkpointing. Writes ONE rolling buffer_latest.npz
        # (overwritten -> does NOT accumulate, ~1x buffer size) under the run's
        # output dir, next to the weight checkpoints. save_buffer_every=0
        # disables periodic saves (on_exit still fires at final/KeyboardInterrupt).
        save_buffer_dir=os.path.join(
            os.path.dirname(save_dir), "replay_buffer"
        ),
        save_buffer_on_exit=bool(
            OmegaConf.select(cfg, "training.save_buffer_on_exit", default=True)
        ),
        save_buffer_every=int(
            OmegaConf.select(cfg, "training.save_buffer_every", default=0)
        ),
    )
    rprint(
        f"Starting FRSCandidateQ training for "
        f"{cfg.training.num_rollouts} outer decisions..."
    )
    rprint("=" * 50)
    interrupted = False
    try:
        runner.run()
        rprint("\n" + "=" * 50)
        rprint("Training completed successfully!")
        rprint(f"Final buffer size: {len(buffer)}")
        save_checkpoint(algorithm, save_dir, "final")
    except KeyboardInterrupt:
        rprint("\n" + "=" * 50)
        rprint("Training interrupted by user")
        save_checkpoint(algorithm, save_dir, "interrupted")
        interrupted = True
    except Exception as exc:
        rprint(f"Training failed with error: {exc}")
        try:
            wandb_logger.finish()
        except Exception:
            pass
        raise
    env.close()
    eval_env.close()
    try:
        wandb_logger.finish()
    except Exception:
        pass
    if interrupted:
        # 128 + SIGINT, as a shell reports Ctrl-C: an interrupted run must not
        # look finished (scripts/reproduce/launch.py marks exit status 0 DONE).
        sys.exit(130)


if __name__ == "__main__":
    main()
