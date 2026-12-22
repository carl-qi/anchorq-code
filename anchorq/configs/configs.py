"""Structured (dataclass) schema for ``scripts/train_dsrl.py``.

``train_dsrl.py`` composes a Hydra config (``dsrl_libero_config_kl_e32.yaml`` by
default), converts it to :class:`DSRLConfig` to validate it and fill in
defaults, and converts it back to an OmegaConf ``DictConfig``. Every field
below therefore appears in the effective DSRL config even when the YAML does
not set it, and every key the YAML sets must be declared here.
"""

from dataclasses import dataclass, field
from typing import Optional, Any, List


@dataclass
class EnvironmentConfig:
    """Configuration for environment settings."""

    env_name: str = field(default="libero_90", metadata={"help": "Environment name to use (LIBERO suite name)"})
    use_gt_rewards: bool = field(
        default=False,
        metadata={
            "help": "Informational only: the replay buffer always stores the environment's ground-truth "
            "reward, the only reward source in this codebase (the AnchorQ config and the DSRL "
            "presets set env.use_gt_rewards=true)."
        },
    )
    # LIBERO / DSRL env parameters
    task_id: int = field(default=0, metadata={"help": "Task ID within suite (e.g., LIBERO)"})
    max_episode_steps: int = field(default=400, metadata={"help": "Max episode steps (LIBERO)"})
    image_keys: Optional[List[str]] = field(
        default=None, metadata={"help": "Observation image keys used for DINO feature extraction (primary field)"}
    )
    dino_image_keys: Optional[List[str]] = field(
        default=None,
        metadata={"help": "Observation image keys used for DINO feature extraction (deprecated: use image_keys)"},
    )
    extra_keys_to_drop: List[str] = field(
        default_factory=list, metadata={"help": "Extra observation keys to drop beyond image_keys"}
    )
    # Optional: pin every env.reset() to init_states[<idx>] and settle. Never set
    # automatically (random init states are the default); pass it explicitly to
    # reproduce one demo scene. null disables.
    pin_init_state_idx: Optional[int] = field(default=None, metadata={"help": "LIBERO init_states index to pin resets to (None disables)"})
    pin_init_num_steps_wait: int = field(default=10, metadata={"help": "Sim-settle DUMMY_ACTION steps after pinned reset"})

    def __post_init__(self):
        """Sync image_keys and dino_image_keys for backward compatibility."""
        # Default value if neither is set
        default_image_keys = ["image"]

        # If both are None, set both to default
        if self.image_keys is None and self.dino_image_keys is None:
            self.image_keys = default_image_keys
            self.dino_image_keys = default_image_keys
        # If image_keys is set but dino_image_keys is not, sync them
        elif self.image_keys is not None and self.dino_image_keys is None:
            self.dino_image_keys = self.image_keys
        # If dino_image_keys is set but image_keys is not, sync them
        elif self.dino_image_keys is not None and self.image_keys is None:
            self.image_keys = self.dino_image_keys


@dataclass
class TrainingConfig:
    """Configuration for training settings."""

    num_envs: int = field(default=1, metadata={"help": "Number of parallel environments"})
    vector_backend: str = field(
        default="sync",
        metadata={"help": "Vector backend: sync (legacy) or subproc (LIBERO chunk workers)"},
    )
    num_rollouts: int = field(
        default=100_000,
        metadata={"help": "Training length, counted in outer decisions (one per executed action chunk), "
                          "not in env sub-steps"},
    )
    chunk_size: Optional[int] = field(default=None, metadata={"help": "Action chunking size (None for no chunking)"})
    seed: int = field(default=0, metadata={"help": "Random seed for training and environment initialization"})

    load_dir: Optional[str] = field(
        default=None, metadata={"help": "Directory to load RL models from (null for no loading)"}
    )
    save_interval: int = field(default=10000, metadata={"help": "Save interval in steps"})
    train_after_episode: bool = field(default=False, metadata={"help": "Train only after episode completion"})
    warmstart_demo_path: Optional[str] = field(
        default=None,
        metadata={"help": "Stem of a teleop demo dumped by frs_libero_mwe.py --record-demo. "
                          "SerialRunner appends '_raw.npz' (AnchorQ) or '_noise.npz' (DSRL) at load time."},
    )
    warmstart_reward_offset: Optional[float] = field(
        default=None,
        metadata={"help": "Additive offset for the warm-start demo rewards. None derives it from the "
                          "demo's reward_convention (recorded LIBERO rewards 0/+1 are shifted by -1 onto "
                          "the online {-1, 0} convention); a number is added to every demo reward as is."},
    )


@dataclass
class LoggingConfig:
    """Configuration for logging settings."""

    wandb_project: str = field(default="anchorq", metadata={"help": "WandB project name"})
    wandb_entity: Optional[str] = field(
        default=None, metadata={"help": "WandB entity (null uses the default entity of the logged-in account)"}
    )
    wandb_offline: bool = field(default=False, metadata={"help": "Run WandB in offline mode"})
    wandb_log_dir_base: str = field(default="logs/wandb", metadata={"help": "Base directory for WandB logs"})
    wandb_name: str = field(default="train_rl", metadata={"help": "WandB run name"})
    wandb_group: Optional[str] = field(default=None, metadata={"help": "WandB group for grouping runs (e.g. multi-seed sweeps)"})
    log_level: str = field(
        default="INFO",
        metadata={"help": "Logging level (TRACE, DEBUG2, DEBUG, INFO, WARNING, ERROR, CRITICAL)"},
    )
    log_checkpoint_artifacts: bool = field(
        default=False,
        metadata={"help": "Also upload every saved checkpoint (~0.2 GB each) to WandB as an artifact"},
    )


@dataclass
class EvaluationConfig:
    """Configuration for evaluation settings."""

    eval_freq: int = field(default=10000, metadata={"help": "Evaluation frequency in rollouts"})
    eval_num_episodes: int = field(default=25, metadata={"help": "Number of episodes for evaluation"})
    eval_record_video: bool = field(default=True, metadata={"help": "Whether to record videos during evaluation"})
    eval_on_first_step: bool = field(default=False, metadata={"help": "Evaluate on the first step before any training"})
    eval_at_episode_boundary: bool = field(
        default=False,
        metadata={"help": "Only evaluate at episode boundaries (avoids interrupting an in-progress training episode)"},
    )


@dataclass
class ModelConfig:
    """Configuration for model settings."""

    dinov2_model: Optional[str] = field(
        default="facebook/dinov2-base", metadata={"help": "DINOv2 model for video embeddings (None to disable)"}
    )
    image_encoder_type: Optional[str] = field(
        default=None,
        metadata={"help": "Image encoder type: 'impala' or None (no CNN encoder ships; use DINOv2 embeddings)."},
    )
    # IMPALA encoder parameters (used when image_encoder_type == "impala")
    impala_nn_scale: int = field(default=1, metadata={"help": "Scaling factor for IMPALA encoder channel sizes"})
    impala_num_blocks_per_stack: int = field(
        default=2, metadata={"help": "Number of residual blocks per stack in IMPALA encoder"}
    )
    impala_use_smaller: bool = field(
        default=False, metadata={"help": "Whether to use SmallerImpalaEncoder variant (fewer blocks)"}
    )


@dataclass
class AlgorithmConfig:
    """Configuration for algorithm settings."""

    online_alg_name: str = field(default="sac", metadata={"help": "Online algorithm name (sac)"})


@dataclass
class MLPConfig:
    """Configuration for MLP architecture."""

    hidden_dims: tuple = field(default=(256, 256), metadata={"help": "Hidden layer dimensions"})
    activation: str = field(default="relu", metadata={"help": "Activation function (relu, gelu, tanh, etc.)"})
    use_layer_norm: bool = field(default=False, metadata={"help": "Whether to use layer normalization"})
    dropout_rate: float = field(default=0.0, metadata={"help": "Dropout rate (0.0 means no dropout)"})


@dataclass
class PolicyConfig:
    """Configuration for policy (actor) network."""

    # MLP configuration (used when chunk_size is None)
    mlp: MLPConfig = field(
        default_factory=lambda: MLPConfig(hidden_dims=(512, 512), activation="relu", use_layer_norm=False)
    )

    # Policy-specific parameters
    use_tanh_output: bool = field(default=True, metadata={"help": "Whether to use tanh activation on output (for MLP)"})
    deterministic: bool = field(default=False, metadata={"help": "Whether this is a deterministic policy"})
    log_std_init: float = field(default=-0.5, metadata={"help": "Initial log std for stochastic policies"})
    log_std_min: float = field(default=-20.0, metadata={"help": "Minimum log std"})
    log_std_max: float = field(default=2.0, metadata={"help": "Maximum log std"})

    def __post_init__(self):
        """Convert dict sub-configs to proper dataclass instances."""
        if isinstance(self.mlp, dict):
            self.mlp = MLPConfig(**self.mlp)


@dataclass
class ValueFunctionConfig:
    """Configuration for value function (critic and v_net) networks."""

    mlp: MLPConfig = field(
        default_factory=lambda: MLPConfig(hidden_dims=(768, 512, 256), activation="relu", use_layer_norm=True)
    )

    def __post_init__(self):
        """Convert dict sub-configs to proper dataclass instances."""
        if isinstance(self.mlp, dict):
            self.mlp = MLPConfig(**self.mlp)


@dataclass
class ReplayBufferConfig:
    """Configuration for replay buffer settings."""

    capacity: int = field(default=1_000_000, metadata={"help": "Replay buffer capacity"})
    use_success_fail_buffer: bool = field(
        default=False, metadata={"help": "If True, create SuccessFailureReplayBuffer"}
    )
    success_fail_sample_ratio: float = field(
        default=0.5, metadata={"help": "Ratio for sampling from success vs failure buffer (default 0.5)"}
    )
    save_buffer_on_exit: bool = field(
        default=False, metadata={"help": "Whether to save buffer to npz file on training exit or kill (SIGINT/SIGTERM)"}
    )
    save_buffer_every: int = field(
        default=0, metadata={"help": "Save buffer every N env steps (0 to disable periodic saving)"}
    )
    save_buffer_images: bool = field(
        default=False, metadata={"help": "Whether to save raw image frames when saving buffer (can be large)"}
    )
    save_buffer_image_keys: List[str] = field(
        default_factory=lambda: ["image"],
        metadata={"help": "List of image keys to save (if save_buffer_images=True)"}
    )
    save_buffer_dir: str = field(
        default="replay_buffers", metadata={"help": "Directory to save buffer files"}
    )


@dataclass
class DSRLSectionConfig:
    """Configuration for DSRL-specific parameters (the ``dsrl:`` section of ``dsrl_libero_config.yaml``)."""

    noise_dim: int = field(default=32, metadata={"help": "Dimension of noise to predict"})
    noise_action_bound: float = field(default=1.0, metadata={"help": "Action bound for DSRL noise"})
    pi0_checkpoint: Optional[str] = field(default=None, metadata={"help": "Path to Pi0 checkpoint (REQUIRED)"})
    action_exec_len: int = field(default=20, metadata={"help": "How many actions to execute from chunk"})
    use_vlm_features: bool = field(default=True, metadata={"help": "Whether to use VLM features in DSRL env wrapper"})


@dataclass
class DSRLConfig:
    """
    Structured config for ``scripts/train_dsrl.py`` (``dsrl_libero_config.yaml`` and the
    ``dsrl_libero_config_kl_e32.yaml`` paper preset built on top of it).
    """

    # Hydra defaults will populate this group; type kept flexible on purpose.
    online_algorithm: Any = field(default_factory=dict)

    # Sub-configs (hierarchical)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    buffer: ReplayBufferConfig = field(default_factory=ReplayBufferConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    eval: EvaluationConfig = field(default_factory=EvaluationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    env: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    alg: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    dsrl: DSRLSectionConfig = field(default_factory=DSRLSectionConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    value_function: ValueFunctionConfig = field(default_factory=ValueFunctionConfig)

    def __post_init__(self):
        # Convert dict sub-configs to proper dataclass instances.
        if isinstance(self.training, dict):
            self.training = TrainingConfig(**self.training)
        if isinstance(self.buffer, dict):
            self.buffer = ReplayBufferConfig(**self.buffer)
        if isinstance(self.logging, dict):
            self.logging = LoggingConfig(**self.logging)
        if isinstance(self.eval, dict):
            self.eval = EvaluationConfig(**self.eval)
        if isinstance(self.model, dict):
            self.model = ModelConfig(**self.model)
        if isinstance(self.env, dict):
            self.env = EnvironmentConfig(**self.env)
        if isinstance(self.alg, dict):
            self.alg = AlgorithmConfig(**self.alg)
        if isinstance(self.dsrl, dict):
            self.dsrl = DSRLSectionConfig(**self.dsrl)
        if isinstance(self.policy, dict):
            self.policy = PolicyConfig(**self.policy)
        if isinstance(self.value_function, dict):
            self.value_function = ValueFunctionConfig(**self.value_function)
