"""FRS candidate-Q (AnchorQ): critic learning over flow-reversed noise anchors."""

from __future__ import annotations

import copy

import torch

from anchorq.algorithms.frs_candidate_q.configuration_frs_candidate_q import (
    FRSCandidateQConfig,
)
from anchorq.algorithms.modeling_algorithm import BaseAlgorithm
from anchorq.buffers.prioritized_replay_buffer import (
    PrioritizedReplayBuffer,
)
from anchorq.envs.discrete_action_wrapper import (
    FRS_CANDIDATE_BANK_KEY,
)


def gather_candidates(
    candidate_bank: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    """Gather selected rows from a ``(B, C, H, D)`` candidate bank."""
    if candidate_bank.dim() != 4:
        raise ValueError(
            f"candidate_bank must have shape (B, C, H, D), got {tuple(candidate_bank.shape)}."
        )
    action_indices = actions.long().view(-1)
    if action_indices.shape[0] != candidate_bank.shape[0]:
        raise ValueError(
            f"Action/candidate batch mismatch: {action_indices.shape[0]} vs "
            f"{candidate_bank.shape[0]}."
        )
    if bool((action_indices < 0).any()) or bool(
        (action_indices >= candidate_bank.shape[1]).any()
    ):
        raise IndexError("Action index is outside the candidate-bank action axis.")
    batch_indices = torch.arange(candidate_bank.shape[0], device=candidate_bank.device)
    return candidate_bank[batch_indices, action_indices]


def candidate_q_target(
    rewards: torch.Tensor,
    discount: torch.Tensor,
    dones: torch.Tensor,
    next_q: torch.Tensor,
) -> torch.Tensor:
    """Done-only one-step Bellman target used by repository DSRL."""
    return rewards + discount * (1.0 - dones) * next_q


def reduce_target_critic_subset(
    target_q_values: torch.Tensor,
    reduction: str,
) -> torch.Tensor:
    """Reduce a sampled ``(M, B)`` target-critic subset."""
    if target_q_values.dim() != 2:
        raise ValueError(
            "target_q_values must have shape (sampled_critics, batch), got "
            f"{tuple(target_q_values.shape)}."
        )
    if reduction == "min":
        return target_q_values.min(dim=0).values
    if reduction == "mean":
        return target_q_values.mean(dim=0)
    raise ValueError("target critic reduction must be 'min' or 'mean'.")


def polyak_update(source: torch.nn.Module, target: torch.nn.Module, tau: float) -> None:
    with torch.no_grad():
        for source_param, target_param in zip(source.parameters(), target.parameters(), strict=True):
            target_param.data.mul_(1.0 - tau)
            target_param.data.add_(source_param.data, alpha=tau)


class FRSCandidateQ(BaseAlgorithm):
    """DSRL-style critic ensemble over one FRS center (anchor) per coarse action.

    This retains DSRL's critic ensemble and Polyak target machinery, but it has
    no continuous actor or entropy objective. The behavior policy is
    epsilon-greedy over the finite candidate bank, optionally refined by
    particle tilting (``FRSParticleTiltActor``).
    """

    def __init__(self, config: FRSCandidateQConfig):
        super().__init__(config)
        self.config = config
        self.actor = config.actor
        self.critics = config.critics
        if self.critics is None:
            raise ValueError("FRSCandidateQConfig.critics must be set at runtime.")
        self.device = next(self.critics.parameters()).device
        self.target_critics = copy.deepcopy(self.critics).to(self.device)
        self.target_critics.eval()
        for parameter in self.target_critics.parameters():
            parameter.requires_grad = False

        self.buffer = config.buffer
        # PrioritizedReplayBuffer, not just ReplayBuffer: train_step calls
        # sample_prioritized / update_priorities and reads n_step_gamma.
        if not isinstance(self.buffer, PrioritizedReplayBuffer):
            raise TypeError("FRSCandidateQ requires PrioritizedReplayBuffer.")
        self.optimizer = torch.optim.Adam(
            # Only trainable params: excludes the FROZEN random-prior critics under
            # random_prior_functions (requires_grad=False). No-op filter otherwise.
            [p for p in self.critics.parameters() if p.requires_grad],
            lr=float(config.learning_rate),
            betas=tuple(float(value) for value in config.adam_betas),
            eps=float(config.adam_eps),
            weight_decay=float(config.weight_decay),
        )
        self.component_names = ["critics", "target_critics", "optimizer"]

        self.batch_size = int(config.batch_size)
        self.learning_starts = int(config.learning_starts)
        self.max_grad_norm = (
            None
            if config.max_grad_norm is None
            else float(config.max_grad_norm)
        )
        self.gamma = float(config.gamma)
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}.")
        self.tau = float(config.tau)
        if not 0.0 < self.tau <= 1.0:
            raise ValueError(f"tau must be in (0, 1], got {self.tau}.")
        self.target_update_interval = max(1, int(config.target_update_interval))
        self.num_critics = int(config.num_critics)
        if self.critics.num_critics != self.num_critics:
            raise ValueError(
                f"Configured {self.num_critics} critics but built "
                f"{self.critics.num_critics}."
            )
        self.n_critics_to_sample = int(config.n_critics_to_sample)
        if not 1 <= self.n_critics_to_sample <= self.num_critics:
            raise ValueError(
                "n_critics_to_sample must be between 1 and num_critics."
            )
        self.target_critic_reduction = str(
            config.target_critic_reduction
        ).lower()
        if self.target_critic_reduction not in ("mean", "min"):
            raise ValueError(
                "target_critic_reduction must be 'mean' or 'min'."
            )
        self.critic_reduction = str(config.critic_reduction).lower()
        if self.critic_reduction not in ("mean", "min"):
            raise ValueError("critic_reduction must be 'mean' or 'min'.")
        if self.critics.reduction != self.critic_reduction:
            raise ValueError(
                "Critic ensemble reduction does not match the algorithm config: "
                f"ensemble={self.critics.reduction!r} vs "
                f"config={self.critic_reduction!r}."
            )
        self.prior_beta_start = float(config.prior_beta_start)
        self.prior_beta_end = float(config.prior_beta_end)
        self.prior_beta_anneal_steps = max(1, int(config.prior_beta_anneal_steps))
        self.priority_reduction = str(config.priority_reduction).lower()
        if self.priority_reduction not in ("max", "mean"):
            raise ValueError("priority_reduction must be 'max' or 'mean'.")

        self.candidate_noise_sigma = float(config.candidate_noise_sigma)
        if self.candidate_noise_sigma < 0.0:
            raise ValueError(
                f"candidate_noise_sigma must be >= 0, got {self.candidate_noise_sigma}."
            )
        self.candidate_noise_target_samples = int(
            config.candidate_noise_target_samples
        )
        if self.candidate_noise_target_samples < 0:
            raise ValueError("candidate_noise_target_samples must be >= 0.")

        # Particle tilting: rollout-time refinement lives on the actor, but the
        # bootstrap should evaluate the same tilted policy or the target
        # systematically under-values what is actually executed.
        self.particle_tilt_target = bool(config.particle_tilt_target)
        self._tilt_actor = (
            self.actor if hasattr(self.actor, "tilt") else None
        )

        self._n_updates = 0
        self._target_updates = 0

    def _current_beta(self) -> float:
        fraction = min(1.0, self._n_updates / self.prior_beta_anneal_steps)
        return self.prior_beta_start + fraction * (
            self.prior_beta_end - self.prior_beta_start
        )

    def load(self, load_dir: str):
        super().load(load_dir)
        # The candidate/particle actor scores with a reference to the ensemble;
        # rebind it to the freshly loaded critics.
        if hasattr(self.actor, "critics"):
            self.actor.critics = self.critics

    @torch.no_grad()
    def _best_perturbed_next_noise(
        self,
        next_obs: dict,
        next_candidate_bank: torch.Tensor,
        base_next_noise: torch.Tensor,
    ) -> torch.Tensor:
        """Widen the bootstrap max over a noise ball around every next row.

        The plain target maxes over the ``|A|`` next-state rows. This optionally
        maxes over ``rows x perturbations`` instead
        (``candidate_noise_target_samples > 0``), for policies whose reachable
        set is larger than the rows themselves.
        """
        batch_size, num_candidates = next_candidate_bank.shape[:2]
        k = self.candidate_noise_target_samples
        # (B, C, K, H, D): each row perturbed k times, plus the clean rows.
        perturbed = next_candidate_bank.unsqueeze(2).expand(
            batch_size, num_candidates, k, *self.critics.candidate_shape
        )
        perturbed = perturbed + self.candidate_noise_sigma * torch.randn_like(perturbed)
        flat = perturbed.reshape(
            batch_size, num_candidates * k, *self.critics.candidate_shape
        )
        pool = torch.cat([next_candidate_bank, flat], dim=1)
        scores = self.critics.reduce(
            self.critics.score_candidates_all(next_obs, pool)
        )
        best = scores.argmax(dim=-1)
        chosen = gather_candidates(pool, best)
        # Fall back to the clean argmax row wherever the pool somehow degenerates.
        return torch.where(
            torch.isfinite(chosen).all(dim=-1).all(dim=-1).view(-1, 1, 1),
            chosen,
            base_next_noise,
        )

    def train_step(
        self,
        logging_prefix: str = "online",
        rollout_step: int | None = None,
    ) -> dict:
        if rollout_step is not None and rollout_step < self.learning_starts:
            return {}
        if len(self.buffer) < max(self.batch_size, 2):
            return {}

        beta = self._current_beta()
        batch, indices, is_weights_np = self.buffer.sample_prioritized(
            self.batch_size,
            beta=beta,
            device=self.device,
        )
        if not batch:
            return {}

        obs = batch["obs"]
        next_obs = batch["next_obs"]
        if FRS_CANDIDATE_BANK_KEY not in obs or FRS_CANDIDATE_BANK_KEY not in next_obs:
            raise KeyError(
                "Replay observations must contain current and next FRS candidate banks."
            )
        candidate_bank = obs[FRS_CANDIDATE_BANK_KEY].float()
        next_candidate_bank = next_obs[FRS_CANDIDATE_BANK_KEY].float()
        raw_actions = batch["action"]
        rewards = batch["reward"].float().view(-1)
        dones = batch["done"].float().view(-1)
        # Per-row gamma^(effective horizon): the buffer emits partial-horizon
        # windows at episode ends, so this is not a constant.
        discount = torch.as_tensor(
            batch["n_step_gamma"],
            dtype=torch.float32,
            device=self.device,
        ).view(-1)
        is_weights = torch.as_tensor(
            is_weights_np,
            dtype=torch.float32,
            device=self.device,
        ).view(-1)

        # Two action encodings exist: a discrete bank index (the plain
        # eps-greedy candidate actor) and an explicit (H, D) noise vector (the
        # particle-tilt actor, which executes off-bank barycenters). Train on
        # whichever z was actually executed.
        candidate_shape = self.critics.candidate_shape
        if raw_actions.dim() >= 3 and tuple(raw_actions.shape[-2:]) == candidate_shape:
            selected_noise = raw_actions.float().view(-1, *candidate_shape)
        else:
            selected_noise = gather_candidates(
                candidate_bank, raw_actions.long().view(-1)
            )
        # Gaussian ball around the executed center. The recorded reward/next_obs
        # describe the UNPERTURBED row, so this is a smoothness prior on Q --
        # "nearby noise behaves alike" -- not a claim that the perturbed z would
        # have produced this transition. It supervises Q off the |A| centers.
        if self.candidate_noise_sigma > 0.0:
            selected_noise = selected_noise + self.candidate_noise_sigma * torch.randn_like(
                selected_noise
            )
        self.critics.train()
        q_all = self.critics.forward_all(obs, selected_noise)

        with torch.no_grad():
            # Double-Q style: online critics choose a row from the actual next
            # FRS bank; target critics evaluate that same row.
            #
            # Under particle tilting the executed action is a tilted barycenter,
            # not a raw row, so the bootstrap tilts the next-state clouds too and
            # selects among the resulting soft values. Otherwise the target would
            # evaluate the untilted policy and under-value every state.
            tilt_actor = self._tilt_actor
            if (
                self.particle_tilt_target
                and tilt_actor is not None
                and tilt_actor.tilting_enabled
            ):
                tilted_next, next_online, _ = tilt_actor.tilt(
                    next_obs, next_candidate_bank
                )
                next_actions = next_online.argmax(dim=-1)
                next_noise = gather_candidates(tilted_next, next_actions)
            else:
                next_online_all = self.critics.score_candidates_all(
                    next_obs,
                    next_candidate_bank,
                )
                next_online = self.critics.reduce(next_online_all)
                next_actions = next_online.argmax(dim=-1)
                next_noise = gather_candidates(next_candidate_bank, next_actions)
            if self.candidate_noise_target_samples > 0:
                next_noise = self._best_perturbed_next_noise(
                    next_obs,
                    next_candidate_bank,
                    next_noise,
                )
            next_target_all = self.target_critics.forward_all(next_obs, next_noise)
            critic_indices = torch.randperm(
                self.num_critics,
                device=self.device,
            )[: self.n_critics_to_sample]
            next_q = reduce_target_critic_subset(
                next_target_all[critic_indices],
                self.target_critic_reduction,
            )
            target = candidate_q_target(rewards, discount, dones, next_q)

        td_error = q_all - target.unsqueeze(0)
        critic_loss = (0.5 * td_error.square() * is_weights.unsqueeze(0)).mean()

        self.optimizer.zero_grad()
        critic_loss.backward()
        if self.max_grad_norm is not None and self.max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(
                self.critics.parameters(),
                self.max_grad_norm,
            )
        self.optimizer.step()

        abs_td = td_error.detach().abs()
        if self.priority_reduction == "max":
            priorities = abs_td.max(dim=0).values
        else:
            priorities = abs_td.mean(dim=0)
        self.buffer.update_priorities(indices, priorities.cpu().numpy())

        self._n_updates += 1
        self.step_counter = self._n_updates
        if self.step_tracker is not None:
            self.step_tracker.gradient_step = self._n_updates
        if self._n_updates % self.target_update_interval == 0:
            polyak_update(self.critics, self.target_critics, self.tau)
            self._target_updates += 1

        with torch.no_grad():
            q_reduced = self.critics.reduce(q_all)
            if next_online.shape[1] > 1:
                top_two = next_online.topk(k=2, dim=-1).values
                candidate_margin = (top_two[:, 0] - top_two[:, 1]).mean()
            else:
                candidate_margin = torch.zeros((), device=self.device)
            critic_disagreement = q_all.std(dim=0).mean()
            metrics = {
                "critic_loss": float(critic_loss.item()),
                "q_values_mean": float(q_reduced.mean().item()),
                "q_values_min": float(q_reduced.min().item()),
                "q_values_max": float(q_reduced.max().item()),
                "target_q_mean": float(target.mean().item()),
                "next_q_mean": float(next_q.mean().item()),
                "td_error_mean": float(abs_td.mean().item()),
                "critic_disagreement": float(critic_disagreement.item()),
                "candidate_margin": float(candidate_margin.item()),
                "reward_mean": float(rewards.mean().item()),
                "beta": float(beta),
                "target_updates": int(self._target_updates),
            }
            if hasattr(self.actor, "current_epsilon"):
                metrics["epsilon"] = float(self.actor.current_epsilon())
            if self.candidate_noise_sigma > 0.0:
                metrics["candidate_noise_sigma"] = self.candidate_noise_sigma
            # Particle-tilt health, from the most recent rollout decision:
            #   particle_drift  -- how far the barycenter moved off the FRS center
            #                      (0 = no tilt; large = leaving the trained ball)
            #   particle_ess    -- effective particle count; M+1 = critic
            #                      indifferent, 1 = collapsed onto one particle
            #   particle_q_spread -- max-min Q within a cloud; ~0 means the critic
            #                      cannot tell particles apart, so tilting is a no-op
            if hasattr(self.actor, "last_diagnostics"):
                metrics.update(self.actor.last_diagnostics())
        if self.logger is not None:
            self.logger.log(metrics, prefix=logging_prefix)
        return metrics
