#!/usr/bin/env python3
"""
DSRL training on LIBERO: SAC over the initial noise of a frozen pi0 / pi0.5 policy.

The SAC actor predicts the flow-matching noise, pi0 decodes it into an action
chunk, and the first ``dsrl.action_exec_len`` actions are executed in LIBERO.
One replay transition is stored per outer decision (executed chunk). Training
runs serially through ``SerialRunner``: collect, update, and evaluate every
``eval.eval_freq`` outer decisions.

The default config is the KL-based DSRL preset
(``anchorq/configs/dsrl_libero_config_kl_e32.yaml``). Example (50000 outer
decisions with ``dsrl.action_exec_len=10`` is 500k env steps):

    python scripts/train_dsrl.py \\
        env.task_id=1 \\
        env.use_gt_rewards=true \\
        training.num_rollouts=50000 \\
        dsrl.action_exec_len=10 \\
        training.seed=0 \\
        training.warmstart_demo_path=outputs/frs_mwe/demos/task1_ep0 \\
        logging.wandb_name=dsrl_task1_seed0

The paper's DSRL runs are the dsrl_* presets in ``anchorq/configs/experiment/``::

    python scripts/train_dsrl.py +experiment=dsrl_libero15 env.task_id=79 training.seed=0
"""

import os
import sys


# Prevent JAX from preallocating all GPU memory (needed when using PyTorch + JAX together)
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

# Disable TensorFlow GPU to avoid conflicts with JAX
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_MODULE_LOADING"] = "LAZY"

# Initialize JAX early before any other GPU libraries to ensure it gets a clean GPU context
import jax

jax.devices()  # Forces JAX initialization
del jax  # Clean up namespace, will be re-imported when needed

from dataclasses import asdict, dataclass
from typing import Any

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

from datetime import datetime

import torch
from hydra import main as hydra_main
from hydra.core.hydra_config import HydraConfig
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from transformers import AutoModel, AutoImageProcessor
from rich import print as rprint

from anchorq.runners.serial_runner import SerialRunner

from anchorq.buffers.samplers import RandomSampler
from anchorq.algorithms.sac import SAC, SACConfig
from anchorq.rollouts.dsrl_rollout_worker import DSRLRolloutWorker
from anchorq.rollouts.dsrl_evaluation_worker import DSRLEvaluationWorker
from anchorq.loggers.wandb_logger import WandbLogger
from anchorq.utils.config_utils import display_config, convert_hydra_to_dataclass
from anchorq.utils.logging_utils import setup_loguru_logging
from anchorq.utils.training_utils import (
    apply_warmstart_demo_overrides,
    build_actor_critic_models,
    create_buffer,
    load_checkpoint,
    save_checkpoint,
    start_run_record,
)
from anchorq.configs.register import register_configs
from anchorq.configs.configs import DSRLConfig

# Register the structured config schemas with Hydra before main() is called
register_configs()
from anchorq.utils.transitions_transforms import SuccessBonusTransform

from anchorq.envs.dsrl_env_wrappers import setup_libero_env, DummyDSRLEnv

from anchorq.utils.pi0_integration import Pi0Wrapper

# Success bonus added to ground-truth rewards (0 = LIBERO's sparse reward as is).
GT_REW_SUCCESS_BONUS = 0
# Value of the overrides a paper preset (anchorq/configs/experiment/) leaves to
# the command line: env.task_id, training.seed and the hard-10 demo stem.
# Hydra's ??? cannot mark them: merging ??? over a base-config value keeps it.
REQUIRED = "REQUIRED"


def _check_preset_overrides(cfg: DictConfig) -> None:
    """Fail fast on an AnchorQ preset, on a required value the command line did
    not set, and on a warm-start demo that does not exist (the loader would skip
    it with a warning)."""
    choices = HydraConfig.get().runtime.choices if HydraConfig.initialized() else {}
    preset = choices.get("experiment")
    if preset is not None and str(preset).startswith("anchorq_"):
        raise ValueError(
            f"+experiment={preset} is an AnchorQ preset: run it with scripts/train.py "
            "(scripts/train_dsrl.py runs the dsrl_* presets)."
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
        if not any(os.path.exists(p) for p in (stem + "_noise.npz", stem.replace("_raw.npz", "_noise.npz"))):
            raise FileNotFoundError(
                f"training.warmstart_demo_path={stem}: {stem}_noise.npz does not exist. Demos "
                "are read from local disk; pass the stem of one recorded with "
                "scripts/frs_libero_mwe.py --record-demo."
            )


@dataclass
class DSRLTrainingComponents:
    """Holds all components needed for DSRL training."""

    # Core
    cfg: DictConfig
    device: torch.device

    # Models
    dinov2_model: Any
    dinov2_processor: Any
    pi0_wrapper: Any

    # Environments
    env: Any
    eval_env: Any
    remove_obs_keys: list
    dummy_dsrl_env: Any

    # Actor/Critic
    actor: Any
    critic: Any

    # Algorithm
    algorithm: Any
    buffer: Any

    # Logging
    wandb_logger: Any
    save_dir: str
    save_interval: int

    # Computed values
    gamma: float = 0.99


def setup_dsrl_env(cfg: DictConfig, dinov2_model, dinov2_processor, device):
    """
    Setup the LIBERO train and eval environments for DSRL.
    Returns env, eval_env, remove_obs_keys.
    """
    if "libero" not in cfg.env.env_name:
        raise ValueError(
            f"scripts/train_dsrl.py supports LIBERO suites only (got env.env_name={cfg.env.env_name!r})"
        )

    extra_keys_to_drop = cfg.env.get("extra_keys_to_drop", [])

    env, remove_obs_keys = setup_libero_env(
        task_suite_name=cfg.env.env_name,
        task_id=cfg.env.task_id,
        n_envs=cfg.training.num_envs,
        dinov2_model=dinov2_model,
        dinov2_processor=dinov2_processor,
        device=device,
        seed=cfg.training.seed,
        max_episode_steps=cfg.env.max_episode_steps,
        image_keys=cfg.env.image_keys,
        extra_keys_to_drop=extra_keys_to_drop,
        pin_init_state_idx=cfg.env.get("pin_init_state_idx", None),
        pin_init_num_steps_wait=cfg.env.get("pin_init_num_steps_wait", 10),
        vector_backend=str(
            OmegaConf.select(cfg, "training.vector_backend", default="sync")
        ),
        action_chunk_length=cfg.dsrl.action_exec_len,
    )

    # Evaluation always uses a single synchronous LIBERO env.
    eval_env, _ = setup_libero_env(
        task_suite_name=cfg.env.env_name,
        task_id=cfg.env.task_id,
        n_envs=1,
        dinov2_model=dinov2_model,
        dinov2_processor=dinov2_processor,
        device=device,
        seed=cfg.training.seed,
        max_episode_steps=cfg.env.max_episode_steps,
        image_keys=cfg.env.image_keys,
        extra_keys_to_drop=extra_keys_to_drop,
        pin_init_state_idx=cfg.env.get("pin_init_state_idx", None),
        pin_init_num_steps_wait=cfg.env.get("pin_init_num_steps_wait", 10),
        vector_backend="sync",
    )

    return env, eval_env, remove_obs_keys


def setup_dsrl_training(cfg: DictConfig, wandb_prefix: str = "offline") -> DSRLTrainingComponents:
    """
    Setup for DSRL training: pi0, logger, DINO, environments, actor/critic,
    replay buffer and the SAC algorithm.

    Args:
        cfg: Hydra config
        wandb_prefix: Prefix for wandb logging

    Returns:
        DSRLTrainingComponents with all initialized components
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load Pi0
    logger.info(f"Loading Pi0 from {cfg.dsrl.pi0_checkpoint}")
    pi0_wrapper = Pi0Wrapper(cfg.dsrl.pi0_checkpoint, device=str(device))

    # Get Hydra output directory
    hydra_cfg = HydraConfig.get()
    output_dir = os.path.abspath(hydra_cfg.runtime.output_dir)

    # Setup wandb logger
    string_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    exp_name = f"{cfg.logging.wandb_name}_{string_time}"
    wandb_logger = WandbLogger(
        exp_name=exp_name,
        offline=cfg.logging.wandb_offline,
        project=cfg.logging.wandb_project,
        entity=cfg.logging.wandb_entity,
        group=OmegaConf.select(cfg, "logging.wandb_group", default=None),
        # As in scripts/train.py: one directory per run, also for a restarted run.
        log_dir=f"{cfg.logging.wandb_log_dir_base}/{exp_name}",
        prefix=wandb_prefix,
    )
    # removes date and time from the output_dir (preserve absolute path)
    output_path = os.path.abspath(output_dir)
    output_dir = os.path.join(os.path.dirname(os.path.dirname(output_path)), exp_name)

    save_dir = f"{output_dir}/checkpoints"
    save_interval = cfg.training.save_interval
    os.makedirs(save_dir, exist_ok=True)

    # Setup loguru logging
    log_level = cfg.logging.log_level if hasattr(cfg, "logging") and hasattr(cfg.logging, "log_level") else "INFO"
    setup_loguru_logging(log_level=log_level, output_dir=output_dir)

    # Setup DINO model
    dinov2_model, dinov2_processor = None, None
    if cfg.model.dinov2_model:
        dinov2_model = AutoModel.from_pretrained(cfg.model.dinov2_model).to(device).eval()
        dinov2_processor = AutoImageProcessor.from_pretrained(cfg.model.dinov2_model)

    # Rewards come from the environment (LIBERO's sparse success reward).
    use_gt_rewards = cfg.env.use_gt_rewards
    use_relative_rewards = False
    logger.info("Using ground truth rewards")

    # Setup environments
    vector_backend = str(
        OmegaConf.select(cfg, "training.vector_backend", default="sync")
    )
    if cfg.training.num_envs > 1 and (
        "libero" not in cfg.env.env_name.lower() or vector_backend != "subproc"
    ):
        raise ValueError(
            "DSRL num_envs>1 requires a LIBERO env and training.vector_backend=subproc"
        )

    env, eval_env, remove_obs_keys = setup_dsrl_env(cfg, dinov2_model, dinov2_processor, device)

    # Get observation and action spaces
    if hasattr(env, "single_observation_space"):
        observation_space = env.single_observation_space
    else:
        observation_space = env.observation_space

    if hasattr(env, "single_action_space"):
        action_space = env.single_action_space
    else:
        action_space = env.action_space

    # Create dummy DSRL env
    dummy_dsrl_env = DummyDSRLEnv(
        observation_space,
        action_space,
        pi0_wrapper,
        noise_dim=cfg.dsrl.noise_dim,
        chunk_size=cfg.training.chunk_size,
        action_bound=cfg.dsrl.noise_action_bound,
        use_vlm_features=cfg.dsrl.get("use_vlm_features", True),
    )
    dsrl_observation_space = dummy_dsrl_env.observation_space
    dsrl_action_space = dummy_dsrl_env.action_space

    # Build models (build_actor_critic_models also builds an unused V-network;
    # only the actor and critic are needed for SAC).
    actor, critic, *_ = build_actor_critic_models(
        dsrl_observation_space, dsrl_action_space, cfg, device, remove_obs_keys
    )
    logger.info(f"Actor: {actor.__class__.__name__}")
    logger.info(f"Critic: {critic.__class__.__name__}")

    # Define success bonus
    success_bonus_fn = SuccessBonusTransform(GT_REW_SUCCESS_BONUS)

    sampler = RandomSampler()
    logger.info("Using RandomSampler")

    # Get success/failure buffer config
    use_success_fail_buffer = OmegaConf.select(cfg.buffer, "use_success_fail_buffer", default=False)
    success_fail_sample_ratio = OmegaConf.select(cfg.buffer, "success_fail_sample_ratio", default=0.5)

    # Create buffer
    buffer = create_buffer(
        sampler=sampler,
        use_gt_rewards=use_gt_rewards,
        use_relative_rewards=use_relative_rewards,
        capacity=cfg.buffer.capacity,
        remove_obs_keys=remove_obs_keys,
        post_transforms=[success_bonus_fn],
        use_success_fail_buffer=use_success_fail_buffer,
        success_fail_sample_ratio=success_fail_sample_ratio,
    )

    if use_success_fail_buffer:
        logger.info(f"✓ SuccessFailureReplayBuffer created (sample_ratio={success_fail_sample_ratio})")
    else:
        logger.info(f"✓ Standard buffer created (capacity={cfg.buffer.capacity})")

    # Create algorithm
    if cfg.online_algorithm is None:
        raise ValueError(
            "online_algorithm config is required but is None. "
            "Make sure the config file has 'algorithm@online_algorithm: libero_dsrl_sac' (or similar) in defaults."
        )
    online_algo_dict = OmegaConf.to_container(cfg.online_algorithm, resolve=True)
    if cfg.alg.online_alg_name.lower() == "sac":
        online_algo_config = SACConfig(**online_algo_dict)
    else:
        raise ValueError(f"Unknown online algorithm: {cfg.alg.online_alg_name}")

    # Compute gamma with action_exec_len
    online_algo_config.env = dummy_dsrl_env
    online_algo_config.actor = actor
    online_algo_config.critic = critic
    online_algo_config.buffer = buffer
    online_algo_config.action_space = dsrl_action_space
    online_algo_config.logger = wandb_logger
    online_algo_config.compute_chunked_gamma = False
    logger.info("Disabling chunked gamma computation for DSRL on purpose as it uses 1-step rewards")
    online_algo_config.gamma = online_algo_config.gamma**cfg.dsrl.action_exec_len
    logger.info("Overriding DSRL gamma based on horizon of the task")
    logger.info(f"Online algorithm modified gamma^action_exec_len: {online_algo_config.gamma}")

    algorithm = SAC(online_algo_config)

    # Load checkpoint if specified
    if cfg.training.load_dir is not None:
        logger.info(f"Loading checkpoint from {cfg.training.load_dir}")
        load_checkpoint(algorithm, cfg.training.load_dir)
        logger.info("Resumed from checkpoint")

    logger.info(f"Algorithm: {algorithm.__class__.__name__}")

    # Log config
    rprint(OmegaConf.to_container(cfg))
    wandb_logger.log_hparams(OmegaConf.to_container(cfg, resolve=True))
    start_run_record(cfg, output_dir)

    return DSRLTrainingComponents(
        cfg=cfg,
        device=device,
        dinov2_model=dinov2_model,
        dinov2_processor=dinov2_processor,
        pi0_wrapper=pi0_wrapper,
        env=env,
        eval_env=eval_env,
        remove_obs_keys=remove_obs_keys,
        dummy_dsrl_env=dummy_dsrl_env,
        actor=actor,
        critic=critic,
        algorithm=algorithm,
        buffer=buffer,
        wandb_logger=wandb_logger,
        save_dir=save_dir,
        save_interval=save_interval,
        gamma=online_algo_config.gamma,
    )


def run_serial_dsrl(cfg: DictConfig):
    """Serial DSRL training loop."""
    components = setup_dsrl_training(cfg, wandb_prefix="offline")

    # Extract what we need
    env = components.env
    eval_env = components.eval_env
    actor = components.actor
    buffer = components.buffer
    algorithm = components.algorithm
    wandb_logger = components.wandb_logger
    save_dir = components.save_dir
    save_interval = components.save_interval
    pi0_wrapper = components.pi0_wrapper
    dummy_dsrl_env = components.dummy_dsrl_env
    device = components.device
    dinov2_model = components.dinov2_model
    dinov2_processor = components.dinov2_processor

    # Log additional details
    rprint(f"Actor: {actor}")
    rprint(f"Critic: {components.critic}")

    train_after_episode = OmegaConf.select(cfg.training, "train_after_episode", default=False)

    rollout_worker = DSRLRolloutWorker(
        env=env,
        buffer=buffer,
        num_rollouts=1,
        actor=actor,
        device=device,
        count_by="step",
        num_envs=cfg.training.num_envs,
        pi0_wrapper=pi0_wrapper,
        gamma=algorithm.gamma,
        action_exec_len=cfg.dsrl.action_exec_len,
        dummy_dsrl_env=dummy_dsrl_env,
    )
    logger.info(f"Rollout worker: {rollout_worker.num_envs} environments")

    # Create and run serial runner
    eval_freq = cfg.eval.eval_freq if cfg.eval.eval_freq is not None else cfg.training.num_rollouts // 100

    # If the eval env were the training env, only evaluate at episode boundaries
    # to avoid interrupting ongoing trajectories (LIBERO uses a separate eval env).
    eval_at_episode_boundary = (eval_env is env) or OmegaConf.select(
        cfg.eval, "eval_at_episode_boundary", default=False
    )

    # Option to evaluate on the first step (before any training)
    eval_on_first_step = OmegaConf.select(cfg.eval, "eval_on_first_step", default=False)

    # Buffer saving options
    save_buffer_on_exit = OmegaConf.select(cfg.buffer, "save_buffer_on_exit", default=False)
    save_buffer_every = OmegaConf.select(cfg.buffer, "save_buffer_every", default=0)
    save_buffer_images = OmegaConf.select(cfg.buffer, "save_buffer_images", default=False)
    save_buffer_image_keys = OmegaConf.select(cfg.buffer, "save_buffer_image_keys", default=["image"])
    # Use output_dir (parent of save_dir) as prefix for replay buffer directory
    output_dir = os.path.dirname(save_dir)  # save_dir is {output_dir}/checkpoints
    save_buffer_subdir = OmegaConf.select(cfg.buffer, "save_buffer_dir", default="replay_buffers")
    save_buffer_dir = os.path.join(output_dir, save_buffer_subdir)

    runner = SerialRunner(
        env=env,
        eval_env=eval_env,
        algorithm=algorithm,
        buffer=buffer,
        actor=actor,
        rollout_worker=rollout_worker,
        num_rollouts=cfg.training.num_rollouts,
        eval_freq=eval_freq,
        eval_kwargs={
            "num_episodes": cfg.eval.eval_num_episodes,
            "record_video": cfg.eval.eval_record_video,
            "action_exec_len": cfg.dsrl.action_exec_len,
            "pi0_wrapper": pi0_wrapper,
            "gamma": algorithm.gamma,
        },
        logger=wandb_logger,
        evaluation_worker_class=DSRLEvaluationWorker,
        eval_at_episode_boundary=eval_at_episode_boundary,
        eval_on_first_step=eval_on_first_step,
        save_dir=save_dir,
        save_interval=save_interval,
        # Also upload every saved checkpoint (~0.2 GB) to W&B; off by default.
        log_checkpoint_artifacts=bool(OmegaConf.select(cfg, "logging.log_checkpoint_artifacts", default=False)),
        # One row per evaluation, for scripts/export_local_curves.py.
        evaluations_path=os.path.join(os.path.dirname(save_dir), "evaluations.csv"),
        # Buffer saving options
        save_buffer_on_exit=save_buffer_on_exit,
        save_buffer_every=save_buffer_every,
        save_buffer_images=save_buffer_images,
        save_buffer_image_keys=save_buffer_image_keys,
        save_buffer_dir=save_buffer_dir,
        train_after_episode=train_after_episode,
        # Warmstart demo (FRS teleop success): SerialRunner loads <stem>_noise.npz
        # and embeds its images with the same DINO model / pi0 VLM features as
        # the online observations.
        warmstart_demo_path=OmegaConf.select(cfg, "training.warmstart_demo_path", default=None),
        warmstart_reward_offset=OmegaConf.select(cfg, "training.warmstart_reward_offset", default=None),
        dinov2_model=dinov2_model,
        dinov2_processor=dinov2_processor,
        dino_image_keys=OmegaConf.select(cfg.env, "image_keys", default=["observation/image"]),
        pi0_wrapper=pi0_wrapper,
    )

    # Register signal handler to save buffer on SIGINT/SIGTERM (Ctrl+C or kill)
    if save_buffer_on_exit:
        import signal

        def signal_handler(signum, frame):
            sig_name = signal.Signals(signum).name
            logger.warning(f"Received {sig_name}, saving buffer before exit...")
            runner.save_buffer_on_signal()
            logger.info("Buffer saved. Exiting...")
            # Re-raise the signal to allow normal cleanup
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        logger.info("Registered signal handlers for buffer saving on SIGINT/SIGTERM")

    rprint(f"Starting training for {cfg.training.num_rollouts} rollouts...")
    rprint("=" * 50)

    interrupted = False
    try:
        runner.run()
        rprint("\n" + "=" * 50)
        rprint("Training completed successfully!")
        rprint(f"Final buffer size: {len(buffer)}")

        # Save final checkpoint
        save_checkpoint(algorithm, save_dir, "final")

    except KeyboardInterrupt:
        rprint("\n" + "=" * 50)
        rprint("Training interrupted by user")
        rprint(f"Buffer size at interruption: {len(buffer)}")

        # Save checkpoint on interruption
        save_checkpoint(algorithm, save_dir, "interrupted")
        interrupted = True

    except Exception as e:
        rprint("\n" + "=" * 50)
        rprint(f"Training failed with error: {e}")
        # ensure wandb run is properly closed on failure
        try:
            wandb_logger.finish()
        except Exception:
            pass
        raise

    # clean up
    env.close()
    eval_env.close()
    # finalize logger/run
    try:
        wandb_logger.finish()
    except Exception:
        pass
    if interrupted:
        # 128 + SIGINT, as a shell reports Ctrl-C: an interrupted run must not
        # look finished (scripts/reproduce/launch.py marks exit status 0 DONE).
        sys.exit(130)


@hydra_main(version_base=None, config_path="../anchorq/configs", config_name="dsrl_libero_config_kl_e32")
def main(cfg: DictConfig):
    """Validate the composed config against ``DSRLConfig`` and run serial DSRL training."""
    _check_preset_overrides(cfg)
    # Preserve online_algorithm before conversion (Hydra group config)
    # These are lost when converting to dataclass and back
    # Use OmegaConf.select() which handles missing keys gracefully
    original_online_algorithm = OmegaConf.select(cfg, "online_algorithm")

    logger.info(f"Loaded online_algorithm config: {original_online_algorithm is not None}")
    if original_online_algorithm is not None:
        logger.info(f"online_algorithm keys: {list(original_online_algorithm.keys())[:5]}")

    # Convert Hydra config to dataclass to validate it and fill in schema defaults.
    # The conversion resolves all interpolations via OmegaConf.to_container(cfg, resolve=True).
    cfg_dc = convert_hydra_to_dataclass(cfg, DSRLConfig)

    # Display configuration
    display_config(cfg_dc)

    cfg = OmegaConf.create(asdict(cfg_dc))
    # Restore online_algorithm (Hydra group config is lost in dataclass conversion)
    if original_online_algorithm is not None:
        cfg.online_algorithm = original_online_algorithm
    OmegaConf.set_struct(cfg, False)
    # Align cfg to any warmstart-demo metadata before it's consumed.
    apply_warmstart_demo_overrides(cfg)

    logger.info("Starting DSRL training")
    run_serial_dsrl(cfg)


if __name__ == "__main__":
    main()
