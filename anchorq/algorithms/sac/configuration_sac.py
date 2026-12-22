from typing import Union, Any, Optional

from dataclasses import dataclass

from anchorq.algorithms.configuration_algorithm import BaseAlgorithmConfig


@dataclass
class SACConfig(BaseAlgorithmConfig):
    """
    A configuration for the SAC algorithm.
    """

    # Set up environment, actor, critic, and buffer (runtime fields - use Any to avoid Hydra validation)
    action_space: Optional[Any] = None  # Action space for target entropy calculation

    # Set up SAC parameters
    learning_starts: int = 1000
    ent_coef: Union[str, float] = "auto"
    target_entropy: Union[str, float] = "auto"
    target_update_interval: int = 1
    gamma: float = 0.99
    compute_chunked_gamma: bool = True  # if true, will use action chunk size to automatically discount gamma properly
    tau: float = 0.005
    pooled_critic_features: bool = True

    # Extra
    batch_size: int = 128
    n_critics_to_sample: int = 2
    num_critics: int = 2  # Number of critics in the ensemble
    critic_reduction: str = "min"  # "mean" or "min"
    num_critic_updates_per_actor_update: int = 4
    num_updates_per_train_step: int = 1
    train_critic_with_entropy: bool = False
    train_actor_with_entropy: bool = True

    # Training presets
    actor_optimizer_lr: float = 3e-4
    actor_optimizer_eps: float = 1e-8
    actor_optimizer_weight_decay: float = 1e-6

    critic_optimizer_lr: float = 3e-4
    critic_optimizer_betas: tuple = (0.95, 0.999)
    critic_optimizer_eps: float = 1e-8
    critic_optimizer_weight_decay: float = 1e-6

    ent_coef_lr: float = 3e-4

    train_actor_with_kl_divergence: bool = True

    # Optional gradient clipping for stability
    clip_grad_norm: Optional[float] = None  # Set to e.g. 1.0 to enable gradient clipping

    # BC-regularization coefficient. When > 0 and training.warmstart_demo_path is
    # set, each actor update samples an extra uniform batch of demo transitions
    # (episode_id == -1 in the replay buffer) and adds
    #     bc_weight * (-log pi(a_0 | o))
    # to the actor loss, per the FRS paper's "DSRL + FRS" formulation (Sec. 4).
    # The demo action is clipped to (-1+eps, 1-eps) to keep it in the squashed
    # Gaussian's support. Standard SAC when bc_weight == 0.
    bc_weight: float = 0.0
    bc_batch_size: int = 32

    # BC decay per online success (FRS App. E.3.2, Table 1: 0.5 in the KL-DSRL
    # column). Multiplied into ``self.bc_weight`` once at the end of every
    # rollout episode that succeeded, floored at ``bc_weight_min``. Standard
    # SAC when left at 1.0 (no decay). Motivation: on the hard task split the
    # buffer contains only one warmstart FRS success; heavy BC weight is
    # needed early to escape zero-signal training, but once the online
    # policy starts hitting successes on its own the anchor should relax so
    # the actor can improve past the demo.
    bc_decay_per_success: float = 1.0
    bc_weight_min: float = 0.0

    # KL-based DSRL (FRS App. E.3.2, p. 30). When > 0, add
    #     gaussian_kl_reg * KL( N(mu, sigma) || N(0, I) )
    # to the actor loss. Motivation: on hard tasks the paper drops the tanh
    # squash (set policy.use_tanh_output=false) so the noise policy can sample
    # outside [-1, 1] where a rare FRS-recovered warmstart action might live,
    # and adds this 0.1-weighted KL to keep the policy close to the standard
    # normal DSRL sampling distribution.
    #
    # Analytic diagonal-Gaussian KL to N(0, I) (per-sample, sum over dims):
    #     0.5 * sum_i ( mu_i^2 + sigma_i^2 - 1 - 2 log sigma_i )
    # Skipped when the actor is the SquashedDiagGaussianDistribution -- that
    # already bounds actions to [-1, 1] and the paper's motivation for this
    # term does not apply. Paper preset: 0.1 with use_tanh_output=false.
    gaussian_kl_reg: float = 0.0

    @property
    def algorithm_class(self):
        from anchorq.algorithms.sac import SAC

        return SAC
