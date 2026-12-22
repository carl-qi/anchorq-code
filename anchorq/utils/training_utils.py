"""Training utility functions shared by the AnchorQ and DSRL entry points."""

import os
import copy
import torch
import dataclasses
from dataclasses import dataclass
from typing import Any
from omegaconf import DictConfig, OmegaConf

from anchorq.modules.mlp import MLPActor, MLPActorConfig, MLPCritic, MLPCriticConfig

from anchorq.buffers.replay_buffer import ReplayBuffer
from anchorq.buffers.success_failure_replay_buffer import SuccessFailureReplayBuffer

# Setup imports
from transformers import AutoModel, AutoImageProcessor
from anchorq.utils.env_utils import make_env
from anchorq.utils.transitions_transforms import SuccessBonusTransform
from rich import print as rprint
from anchorq.utils.logging_utils import setup_loguru_logging, get_logger
from datetime import datetime
from hydra.core.hydra_config import HydraConfig
from anchorq.loggers.wandb_logger import WandbLogger

logger = get_logger()


def save_checkpoint(algorithm, save_dir, step):
    """Save model checkpoint."""
    checkpoint_dir = os.path.join(save_dir, str(step))
    # Create the base save directory
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    algorithm.save(checkpoint_dir)


# The local record of a run, next to its checkpoints/: the resolved config and
# the evaluations that SerialRunner appends (scripts/export_local_curves.py).
RUN_RECORD_FILES = ("config.yaml", "evaluations.csv")
PREVIOUS_ATTEMPTS_DIR = "previous_attempts"


def _has_data_rows(path) -> bool:
    """Whether a CSV file exists and has a row after its header."""
    try:
        with open(path) as handle:
            return sum(1 for line in handle if line.strip()) > 1
    except OSError:
        return False


def start_run_record(cfg, output_dir) -> str:
    """Start the local record of a run in ``output_dir`` and return the path of its
    ``config.yaml``, the resolved config that W&B logs as the run config.

    A run started again in the same directory (the launcher restarts an unfinished
    AnchorQ run in place) first moves the record of the earlier attempt, if it has
    an evaluation, to ``previous_attempts/<n>/``: the local export then sees both
    attempts, as W&B does."""
    if _has_data_rows(os.path.join(output_dir, "evaluations.csv")):
        n = 1
        while os.path.exists(os.path.join(output_dir, PREVIOUS_ATTEMPTS_DIR, str(n))):
            n += 1
        archive = os.path.join(output_dir, PREVIOUS_ATTEMPTS_DIR, str(n))
        os.makedirs(archive)
        for name in RUN_RECORD_FILES:
            if os.path.exists(os.path.join(output_dir, name)):
                os.replace(os.path.join(output_dir, name), os.path.join(archive, name))
        logger.info(f"Moved the record of the earlier attempt in {output_dir} to {archive}")
    path = os.path.join(output_dir, "config.yaml")
    with open(path, "w") as handle:
        handle.write(OmegaConf.to_yaml(cfg, resolve=True))
    return path


def load_checkpoint(algorithm, load_dir):
    """Load model checkpoint."""
    # Use the algorithm's built-in load method
    algorithm.load(load_dir)

    return algorithm.step_counter


def build_actor_critic_models(observation_space, action_space, cfg, device, remove_obs_keys=None):
    """Build actor, critic, and v_net models based on configuration."""

    new_observation_space = copy.deepcopy(observation_space)
    if remove_obs_keys is not None:
        for key in remove_obs_keys:
            new_observation_space.spaces.pop(key, None)

    print("----- New observation space -----")
    print(new_observation_space)
    print("----- Removed observation keys -----")
    print(remove_obs_keys)

    # Build featurizer config - ObservationFeaturizer will handle IMPALA if configured
    # Default: use MLP featurizers for all keys
    FEATURIZER_DIM = 384
    featurizer = {}
    for key in new_observation_space.spaces:
        featurizer[key] = [FEATURIZER_DIM]

    # Extract IMPALA config if present
    image_encoder_type = OmegaConf.select(cfg, "model.image_encoder_type", default=None)
    impala_config = {}
    if image_encoder_type == "impala":
        impala_config = {
            "image_encoder_type": image_encoder_type,
            "impala_nn_scale": OmegaConf.select(cfg, "model.impala_nn_scale", default=1),
            "impala_num_blocks_per_stack": OmegaConf.select(cfg, "model.impala_num_blocks_per_stack", default=2),
            "impala_use_smaller": OmegaConf.select(cfg, "model.impala_use_smaller", default=False),
            "impala_output_dim": FEATURIZER_DIM,
        }

    if cfg.training.chunk_size is None:
        # MLP architecture
        policy_cfg = cfg.policy
        value_cfg = cfg.value_function

        # Extract policy config fields for unpacking
        policy_kwargs = OmegaConf.to_container(policy_cfg.mlp, resolve=True)
        policy_kwargs["hidden_dims"] = tuple(policy_kwargs["hidden_dims"])
        # Add top-level policy config fields
        policy_kwargs.update(
            {
                "use_tanh_output": policy_cfg.use_tanh_output,
                "deterministic": policy_cfg.deterministic,
                "log_std_init": policy_cfg.log_std_init,
                "log_std_min": policy_cfg.log_std_min,
                "log_std_max": policy_cfg.log_std_max,
            }
        )

        actor_config = MLPActorConfig(
            observation_space=new_observation_space,
            action_space=action_space,
            preprocess_obs_transform=None,
            featurizer=featurizer,
            remove_obs_keys=remove_obs_keys,
            **policy_kwargs,
            **impala_config,
        )
        actor = MLPActor(actor_config)

        value_kwargs = OmegaConf.to_container(value_cfg.mlp, resolve=True)
        value_kwargs["hidden_dims"] = tuple(value_kwargs["hidden_dims"])

        critic_config = MLPCriticConfig(
            observation_space=new_observation_space,
            action_space=action_space,
            preprocess_obs_transform=None,
            featurizer=featurizer,
            use_action=True,
            remove_obs_keys=remove_obs_keys,
            **value_kwargs,
            **impala_config,
        )
        critic = MLPCritic(critic_config)
        v_net_config = dataclasses.replace(critic_config)
        v_net_config.use_action = False
        v_net_config.use_layer_norm = False
        v_net = MLPCritic(v_net_config)
    else:
        # Chunked (RNN / Transformer) actor-critic models are not part of this
        # release; the AnchorQ and DSRL configs use training.chunk_size=null.
        raise NotImplementedError(
            "training.chunk_size must be null: only MLP actor/critic models are "
            "included in this release."
        )

    actor = actor.to(device)
    critic = critic.to(device)
    v_net = v_net.to(device)

    # Log model info
    logger.info(f"Actor: {actor.__class__.__name__}")
    rprint(actor)
    logger.info(f"Critic: {critic.__class__.__name__}")
    rprint(critic)
    logger.info(f"V-Net: {v_net.__class__.__name__}")
    rprint(v_net)

    return actor, critic, v_net


@dataclass
class TrainingComponents:
    """Holds all components needed for RL training."""

    # Core
    cfg: DictConfig
    device: torch.device

    # Models
    dinov2_model: Any
    dinov2_processor: Any

    # Environments
    env: Any
    eval_env: Any
    remove_obs_keys: list
    dino_image_keys: list

    # Actor/Critic
    actor: Any
    critic: Any
    v_net: Any

    # Logging
    logger: Any = None
    wandb_logger: Any = None
    save_dir: str = ""

    # Success bonus
    success_bonus_fn: Any = None


def create_buffer(
    sampler: Any,
    use_gt_rewards: bool,
    use_relative_rewards: bool,
    capacity: int,
    remove_obs_keys: list,
    post_transforms: list,
    use_success_fail_buffer: bool = False,
    success_fail_sample_ratio: float = 0.5,
) -> Any:
    """
    Create an in-memory replay buffer for online training with environment rewards.

    Args:
        sampler: Sampler for the buffer
        use_gt_rewards: Unused (environment rewards are always stored as-is)
        use_relative_rewards: Unused (only meaningful with a learned reward model)
        capacity: Buffer capacity
        remove_obs_keys: Keys to remove from observations
        post_transforms: Post-transforms to apply
        use_success_fail_buffer: If True, create a SuccessFailureReplayBuffer made of two
            ReplayBuffers of ``capacity`` each
        success_fail_sample_ratio: Ratio for sampling from success vs failure buffer (default 0.5)

    Returns:
        Configured replay buffer
    """

    def _create_single_buffer():
        """Helper to create a single in-memory buffer instance."""
        return ReplayBuffer(
            capacity=capacity,
            remove_obs_keys=remove_obs_keys,
            post_transforms=post_transforms,
            sampler=sampler,
        )

    if not use_success_fail_buffer:
        # Standard single buffer
        logger.info(f"Creating standard buffer (capacity={capacity})")
        return _create_single_buffer()
    else:
        # Success/Failure buffer with two underlying buffers
        logger.info(f"Creating SuccessFailureReplayBuffer with sample_ratio={success_fail_sample_ratio}")
        logger.info(f"  Success buffer capacity: {capacity}")
        logger.info(f"  Failure buffer capacity: {capacity}")
        success_buffer = _create_single_buffer()
        failure_buffer = _create_single_buffer()

        return SuccessFailureReplayBuffer(
            success_buffer=success_buffer,
            failure_buffer=failure_buffer,
            sample_ratio=success_fail_sample_ratio,
            remove_obs_keys=remove_obs_keys,
            sampler=sampler,
        )


def apply_warmstart_demo_overrides(cfg: DictConfig) -> None:
    """If ``training.warmstart_demo_path`` is set, read metadata from the demo
    file and override the matching env/dsrl config knobs in-place.

    Ensures the online loop replays the demo at the same axis magnitude and
    chunk length that produced it. Called before ``setup_training`` consumes
    the fields, so all wrappers observe the demo-derived values.

    Recognized metadata keys in the .npz (stamped by ``scripts/frs_libero_mwe.py::_save_demo``):
      - ``step_scale``   (float) -> cfg.env.discrete_step_scale
      - ``replan_steps`` (int)   -> cfg.env.pi0_replan_steps AND cfg.dsrl.action_exec_len
                                    (both name the same quantity: env-substeps per outer decision)

    Missing keys are ignored.
    Warns if the demo path is set but no artifact is found.
    """
    import numpy as _np
    import os as _os
    from omegaconf import open_dict as _open_dict

    stem = OmegaConf.select(cfg, "training.warmstart_demo_path", default=None)
    if not stem:
        return

    stem = str(stem)
    # Demos are read from local disk only. A remote (s3://) stem would never match
    # os.path.exists, and the demo-derived overrides (e.g. dsrl.action_exec_len <-
    # replan_steps) would be silently skipped, so fail loudly instead.
    if stem.startswith("s3://"):
        raise ValueError(
            f"training.warmstart_demo_path={stem!r} is a remote s3:// path, which is not "
            "supported. Download the demo artifacts (<stem>_raw.npz and <stem>_noise.npz) "
            "to local disk and set training.warmstart_demo_path to the local stem."
        )

    # Prefer _raw.npz (both artifacts carry the same metadata; raw is smaller).
    candidates = [
        stem + "_raw.npz",
        stem + "_noise.npz",
        stem,  # user may have passed a full path
    ]
    path = next((p for p in candidates if _os.path.exists(p)), None)
    if path is None:
        logger.warning(f"warmstart_demo_path={stem} but no artifact found; skipping metadata overrides.")
        return

    data = _np.load(path, allow_pickle=True)
    step_scale = float(data["step_scale"]) if "step_scale" in data.files else None
    replan_steps = int(data["replan_steps"]) if "replan_steps" in data.files else None
    raw_teleop = bool(data["raw_teleop"]) if "raw_teleop" in data.files else None
    episode_idx = int(data["episode_idx"]) if "episode_idx" in data.files else None
    num_steps_wait = int(data["num_steps_wait"]) if "num_steps_wait" in data.files else None
    logger.info(
        f"warmstart demo metadata from {path}: "
        f"step_scale={step_scale} replan_steps={replan_steps} raw_teleop={raw_teleop} "
        f"episode_idx={episode_idx} num_steps_wait={num_steps_wait}"
    )

    # Mutate cfg in place. Both env.discrete_step_scale (AnchorQ) and
    # cfg.dsrl.action_exec_len (DSRL) may not exist depending on the config
    # tree, so guard each write.
    with _open_dict(cfg):
        env = cfg.get("env", None) if hasattr(cfg, "get") else None
        if step_scale is not None and env is not None and "discrete_step_scale" in env:
            old = float(env.discrete_step_scale)
            if old != step_scale:
                logger.info(f"  overriding env.discrete_step_scale: {old} -> {step_scale}")
                env.discrete_step_scale = step_scale
        if replan_steps is not None and env is not None:
            if "pi0_replan_steps" in env:
                old = int(env.pi0_replan_steps)
                if old != replan_steps:
                    logger.info(f"  overriding env.pi0_replan_steps: {old} -> {replan_steps}")
                    env.pi0_replan_steps = replan_steps
        dsrl = cfg.get("dsrl", None) if hasattr(cfg, "get") else None
        if replan_steps is not None and dsrl is not None and "action_exec_len" in dsrl:
            old = int(dsrl.action_exec_len)
            if old != replan_steps:
                logger.info(f"  overriding dsrl.action_exec_len: {old} -> {replan_steps}")
                dsrl.action_exec_len = replan_steps
        # Do NOT auto-pin env.pin_init_state_idx from demo metadata by default;
        # random init states are the default for training. To reproduce the
        # demo's exact scene, pass env.pin_init_state_idx=<idx> explicitly at
        # the CLI. num_steps_wait is still filled in from the demo when set
        # (so if the user does pin, the sim-settle count matches the demo).
        if env is not None and num_steps_wait is not None:
            existing_ns = env.get("pin_init_num_steps_wait", None) if hasattr(env, "get") else None
            if existing_ns is None:
                env.pin_init_num_steps_wait = num_steps_wait


def setup_training(
    cfg: DictConfig,
) -> TrainingComponents:
    """
    Args:
        cfg: Hydra config

    Returns:
        TrainingComponents with all initialized components
    """
    # Get Hydra output directory
    hydra_cfg = HydraConfig.get()
    output_dir = hydra_cfg.runtime.output_dir

    # Setup loguru logging
    log_level = cfg.log_level if hasattr(cfg, "log_level") else "INFO"
    setup_loguru_logging(log_level=log_level, output_dir=output_dir)

    # Setup wandb logger
    string_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    exp_name = f"{cfg.logging.wandb_name}_{string_time}"
    wandb_logger = WandbLogger(
        exp_name=exp_name,
        offline=cfg.logging.wandb_offline,
        project=cfg.logging.wandb_project,
        entity=cfg.logging.wandb_entity,
        group=getattr(cfg.logging, "wandb_group", None),
        # The run name keeps runs that start in the same second (e.g. several GPUs
        # of one launcher invocation) out of each other's directory.
        log_dir=f"{cfg.logging.wandb_log_dir_base}/{exp_name}",
        prefix="offline",
    )

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # If a teleop demo will be preloaded, align env config to the demo's
    # metadata (step_scale, replan_steps) BEFORE building any wrappers.
    apply_warmstart_demo_overrides(cfg)

    # Setup models
    logger.info("Setting up models")
    dino_image_keys = cfg.env.get("dino_image_keys", ["image"])
    remove_obs_keys = cfg.env.get("extra_keys_to_drop", [])
    if cfg.model.dinov2_model is not None:
        dinov2_model = AutoModel.from_pretrained(cfg.model.dinov2_model).to(device).eval()
        dinov2_processor = AutoImageProcessor.from_pretrained(cfg.model.dinov2_model)
        remove_obs_keys += dino_image_keys # remove image keys since we use the dino embedding wrapper
    else:
        dinov2_model = None
        dinov2_processor = None

    if "libero" in cfg.env.env_name:
        # setup so we can parse make_env properly
        env_name = cfg.env.env_name + "/" + str(cfg.env.task_id)
    else:
        env_name = cfg.env.env_name

    # Setup environments
    logger.info("Setting up environments")
    use_discrete_actions = getattr(cfg.env, "use_discrete_actions", False)
    discrete_step_scale = getattr(cfg.env, "discrete_step_scale", 0.5)
    coarse_action_space = str(getattr(cfg.env, "coarse_action_space", "cardinal"))
    discrete_small_step_ratio = float(getattr(cfg.env, "discrete_small_step_ratio", 0.5))
    _rotation_scale = getattr(cfg.env, "discrete_rotation_step_scale", None)
    discrete_rotation_step_scale = None if _rotation_scale is None else float(_rotation_scale)
    include_pi0_action = bool(getattr(cfg.env, "include_pi0_action", True))
    override_gripper = bool(getattr(cfg.env, "override_gripper", True))
    frs_candidate_bank = bool(getattr(cfg.env, "frs_candidate_bank", False))

    # Pi0 drives FRS reverse-flow steering and, when enabled, the selectable
    # defer-to-base-policy action. See DiscreteCardinalActionWrapper.
    pi0_checkpoint = getattr(cfg.env, "pi0_checkpoint", None)
    pi0_replan_steps = int(getattr(cfg.env, "pi0_replan_steps", 10))
    pi0_flow_steps = int(getattr(cfg.env, "pi0_flow_steps", 10))
    # FRS flow-solver ("euler" default / "heun") + executed-latent shrink (1.0
    # default = no-op). Opt-in; threaded like pi0_flow_steps.
    frs_solver = str(getattr(cfg.env, "frs_solver", "euler"))
    latent_shrink = float(getattr(cfg.env, "latent_shrink", 1.0))
    # FRS App. C.3 / Eq. 1 Gaussian-noise perturbation on the recovered noise.
    frs_noise_sigma = float(getattr(cfg.env, "frs_noise_sigma", 0.0))
    if frs_candidate_bank:
        if not use_discrete_actions:
            raise ValueError("env.frs_candidate_bank=true requires use_discrete_actions=true.")
        if override_gripper:
            raise ValueError("env.frs_candidate_bank=true requires override_gripper=false.")
        if not pi0_checkpoint:
            raise ValueError("env.frs_candidate_bank=true requires env.pi0_checkpoint.")
        if frs_noise_sigma != 0.0:
            raise ValueError("env.frs_candidate_bank=true requires env.frs_noise_sigma=0.")
        if str(OmegaConf.select(cfg, "alg.online_alg_name", default="")).lower() != "frs_candidate_q":
            raise ValueError(
                "env.frs_candidate_bank=true is reserved for alg.online_alg_name="
                "frs_candidate_q."
            )
    # Optional pinned init state (env.reset() -> set_init_state(init_states[idx])).
    _pin = getattr(cfg.env, "pin_init_state_idx", None)
    pin_init_state_idx = None if _pin is None else int(_pin)
    pin_init_num_steps_wait = int(getattr(cfg.env, "pin_init_num_steps_wait", 10))
    pi0_wrapper = None
    if pi0_checkpoint:
        from anchorq.utils.pi0_integration import Pi0Wrapper
        logger.info(f"Loading pi0 base policy from {pi0_checkpoint} (device={device})")
        pi0_wrapper = Pi0Wrapper(pi0_checkpoint, device=str(device))

    env, eval_env = make_env(
        env_name=env_name,
        num_envs=cfg.training.num_envs,
        max_episode_steps=cfg.env.max_episode_steps,
        dinov2_model=dinov2_model,
        dinov2_processor=dinov2_processor,
        dino_image_keys=dino_image_keys,
        device=device,
        seed=cfg.training.seed,
        use_discrete_actions=use_discrete_actions,
        discrete_step_scale=discrete_step_scale,
        coarse_action_space=coarse_action_space,
        discrete_small_step_ratio=discrete_small_step_ratio,
        discrete_rotation_step_scale=discrete_rotation_step_scale,
        include_pi0_action=include_pi0_action,
        override_gripper=override_gripper,
        pi0_wrapper=pi0_wrapper,
        pi0_replan_steps=pi0_replan_steps,
        pi0_flow_steps=pi0_flow_steps,
        frs_noise_sigma=frs_noise_sigma,
        frs_candidate_bank=frs_candidate_bank,
        frs_solver=frs_solver,
        latent_shrink=latent_shrink,
        pin_init_state_idx=pin_init_state_idx,
        pin_init_num_steps_wait=pin_init_num_steps_wait,
        vector_backend=str(
            OmegaConf.select(cfg, "training.vector_backend", default="sync")
        ),
    )

    # Get action and observation spaces
    if hasattr(env, "single_action_space"):
        action_space = env.single_action_space
    else:
        action_space = env.action_space

    if hasattr(env, "single_observation_space"):
        observation_space = env.single_observation_space
    else:
        observation_space = env.observation_space

    # Log environment info
    logger.info(f"Observation space: {env.observation_space if hasattr(env, 'observation_space') else 'N/A'}")
    logger.info(f"Action space: {env.action_space if hasattr(env, 'action_space') else 'N/A'}")

    # Reset the training env once before the models are built. This reset
    # advances the environment and NumPy RNG streams (e.g. the defer row of the
    # FRS candidate bank), so it is kept to reproduce the paper runs exactly.
    env.reset()

    # Build models. FRS Candidate-Q (AnchorQ) builds its own critic ensemble in
    # scripts/train.py, so the MLP actor/critic constructors are skipped here.
    online_alg_name = OmegaConf.select(cfg, "alg.online_alg_name", default="").lower()
    if online_alg_name == "frs_candidate_q":
        logger.info(f"Skipping build_actor_critic_models ({online_alg_name} builds its own network)")
        actor, critic, v_net = None, None, None
    else:
        logger.info("Building actor, critic, and v_net models")
        actor, critic, v_net = build_actor_critic_models(observation_space, action_space, cfg, device, remove_obs_keys)

    logger.info("Config:")
    rprint(OmegaConf.to_container(cfg))
    if wandb_logger:
        wandb_logger.log_hparams(OmegaConf.to_container(cfg, resolve=True))

    # Define success bonus
    success_bonus_amount = cfg.env.success_bonus_amount
    if success_bonus_amount > 0:
        success_bonus_fn = SuccessBonusTransform(success_bonus_amount)
    else:
        success_bonus_fn = None

    save_dir = f"{output_dir}/checkpoints"
    os.makedirs(save_dir, exist_ok=True)
    start_run_record(cfg, output_dir)

    return TrainingComponents(
        cfg=cfg,
        device=device,
        dinov2_model=dinov2_model,
        dinov2_processor=dinov2_processor,
        env=env,
        eval_env=eval_env,
        remove_obs_keys=remove_obs_keys,
        dino_image_keys=dino_image_keys,
        actor=actor,
        critic=critic,
        v_net=v_net,
        logger=logger,
        wandb_logger=wandb_logger,
        save_dir=save_dir,
        success_bonus_fn=success_bonus_fn,
    )
