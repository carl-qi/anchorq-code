"""Configuration for FRS candidate-Q learning (AnchorQ).

The dataclass defaults are NOT the values used for training: ``scripts/train.py``
builds this config from ``anchorq/configs/algorithm/frs_candidate_q.yaml`` (which sets
every field). The paper's AnchorQ settings are presets in
``anchorq/configs/experiment/`` that override that file.
"""

from dataclasses import dataclass
from typing import Any

from anchorq.algorithms.configuration_algorithm import (
    BaseAlgorithmConfig,
)


@dataclass
class FRSCandidateQConfig(BaseAlgorithmConfig):
    """Runtime and hyperparameters for candidate-constrained noise-space Q."""

    action_space: Any | None = None
    critics: Any | None = None

    learning_rate: float = 3e-4
    adam_betas: tuple[float, float] = (0.95, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 1e-6
    batch_size: int = 32
    max_grad_norm: float | None = None

    gamma: float = 0.99
    tau: float = 0.005
    target_update_interval: int = 1
    learning_starts: int = 5_000
    num_updates_per_train_step: int = 1

    # Prioritized replay + n-step returns. ``train.py`` builds a
    # ``PrioritizedReplayBuffer`` for this algorithm, so these are not optional:
    # ``n_step``/``prior_alpha`` are read at buffer construction, and the buffer
    # stores a per-row ``n_step_gamma`` that ``train_step`` must discount by
    # (a constant ``gamma`` would mis-discount every n>1 transition).
    n_step: int = 3
    prior_alpha: float = 0.5
    prior_beta_start: float = 0.4
    prior_beta_end: float = 1.0
    prior_beta_anneal_steps: int = 100_000
    # How to collapse the per-critic |TD| into one priority per transition.
    priority_reduction: str = "max"

    num_critics: int = 2
    n_critics_to_sample: int = 2
    # Reduction over the random target-critic subset. ``min`` is REDQ's
    # pessimistic clipped target; ``mean`` averages the sampled heads (the
    # paper's LIBERO runs used ``mean``).
    target_critic_reduction: str = "mean"
    critic_reduction: str = "mean"
    pooled_critic_features: bool = True
    obs_feature_dim: int = 256
    noise_feature_dim: int = 256
    hidden_dim: int = 256
    # Random prior functions: Q_i = trainable_i + rpf_prior_scale * prior_i,
    # where prior_i is a frozen random critic (one per head). The frozen priors
    # keep the heads apart where there is no data, so sigma_Q = Std_i Q_i is a
    # persistent epistemic-uncertainty signal. Requires
    # pooled_critic_features=false. Default false: no priors.
    random_prior_functions: bool = False
    rpf_prior_scale: float = 5.0
    # Adaptive beta = 1 / sigma_Q for the tilt: tilt only beyond the critic's
    # own noise. Uses the per-state median sigma_Q over the particle cloud
    # (calibrated by the random priors). Default false: fixed
    # beta = 1/particle_temperature.
    adaptive_beta_from_sigma_q: bool = False
    adaptive_beta_sigma_floor: float = 1e-3
    # Adaptive sigma(s): the cloud reach tracks epistemic sigma_Q. Probe a cloud
    # at sigma_max, take the per-state median sigma_Q, clip it to u in [0, 1]
    # and build the cloud at sigma(s) = sigma_min + (sigma_max - sigma_min) * u.
    # Needs a calibrated sigma_Q (random_prior_functions). Default false: fixed
    # reach (current_sigma()).
    adaptive_sigma_from_sigma_q: bool = False
    sigma_min: float = 0.05
    sigma_max: float = 0.3

    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 10_000

    # ------------------------------------------------------------------ noise
    # Gaussian augmentation of the candidate rows during critic training.
    #
    # Without this the critic only ever evaluates the |A| exact reversed-noise
    # centers the env publishes, so Q is pinned at |A| isolated points and is
    # unconstrained everywhere between them.
    #
    # With sigma > 0 each sampled transition perturbs its executed row by
    # z <- z + sigma * eps, eps ~ N(0, I), turning every center into a ball and
    # giving the critic a locally valid gradient in noise space. The FRS paper's
    # own Eq. 1 perturbation (env.frs_noise_sigma) is the same idea applied at
    # execution time; this one is train-time only, so the executed action is
    # still exactly the row that was recorded.
    #
    # sigma=1.0 matches the scale of the pi0 noise prior N(0, I) itself. The
    # paper's LIBERO runs used 0.0.
    candidate_noise_sigma: float = 1.0
    # Extra perturbed copies scored per transition on the TARGET side, i.e. the
    # bootstrap becomes max over {each next-candidate row + its perturbations}.
    # 0 keeps the target a plain over-rows max and only augments the regression
    # input, which is the cheap default.
    candidate_noise_target_samples: int = 0

    # --------------------------------------------------------------- particles
    # Coarse-to-fine particle tilting. Keeps the no-actor procedure exactly as
    # is -- eps-greedy over the |A| cardinal directions, no policy network, no
    # policy gradient -- and refines the EXECUTED noise within each direction.
    #
    # Per decision, for each cardinal center z_c we draw ``particle_count``
    # perturbations at scale ``particle_sigma``, score the whole cloud with the
    # critic we already have, and execute a softmax(Q/T) weighted barycenter of
    # the winning direction's cloud. This buys sub-cardinal resolution (an
    # off-axis or part-way steer) without introducing a second network.
    #
    # The executed barycenter is recorded as a vector action, so the critic
    # trains on exactly what ran, which keeps behavior and training consistent.
    #
    # particle_mode:
    #   "none"   -> disabled; identical to the plain candidate actor.
    #   "tilt"   -> softmax(Q/T) weighted AVERAGE of the cloud (a synthetic
    #               barycenter no critic scored; can fall between good particles).
    #   "select" -> zero-temperature argmax over the cloud (one real particle,
    #               deterministic; no temperature knob).
    particle_mode: str = "none"
    particle_count: int = 8
    # Perturbation scale around each center. Kept below candidate_noise_sigma
    # (=1.0, the ball the critic is actually supervised on) so particles stay in
    # the trained region and stay recognizably "the +x steer" rather than
    # drifting into another direction's basin. With adaptive_sigma_from_sigma_q
    # the cloud is built at sigma(s) instead, and particle_sigma only has to be
    # > 0 for tilting to be enabled.
    #
    # 0.5 = half the critic's ball. In the 320-D noise space that is an offset of
    # 0.5*sqrt(320) ~ 8.9 against a typical ||z|| ~ 17.9, i.e. ~50%: large enough
    # that the critic can separate particles (else the tilt is a no-op), small
    # enough to stay inside what it was trained on. Lower it if particle_drift
    # creeps toward ~18 or particle_ess collapses to 1.
    particle_sigma: float = 0.5
    # Sigma annealing (warmup -> tilt curriculum). particle_sigma above is the
    # END (final) reach; sigma anneals particle_sigma_start -> particle_sigma
    # over particle_sigma_anneal_steps act() calls. At sigma=0 every
    # perturbation collapses onto the anchor z_c, so behavior equals the plain
    # candidate actor; as sigma grows the tilt gains reach. DISABLED (fixed
    # particle_sigma) when start < 0 or anneal_steps <= 0. Warmup example:
    # start=0.0, anneal_steps=10000.
    particle_sigma_start: float = -1.0
    particle_sigma_anneal_steps: int = 0
    # Softmax temperature T on Q for the fixed-beta tilt (beta = 1/T). T -> 0
    # approaches "select"; T -> inf returns the untilted center, i.e. the
    # original behavior. Unused when adaptive_beta_from_sigma_q is on.
    particle_temperature: float = 1.0
    # Keep the exact FRS center as particle 0, so the cloud always contains the
    # unmodified reachable steer and tilting can only help under a good critic.
    particle_include_center: bool = True
    # Apply the same tilt inside the bootstrap, so the target maxes over tilted
    # next-state clouds instead of raw next-state rows. Keeps the value target
    # consistent with the policy actually being executed.
    particle_tilt_target: bool = True

    @property
    def algorithm_class(self):
        from .modeling_frs_candidate_q import FRSCandidateQ

        return FRSCandidateQ
