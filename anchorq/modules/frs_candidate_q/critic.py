"""DSRL-style scalar critic ensemble over FRS candidate noise trajectories."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from anchorq.utils.featurizers import ObservationFeaturizer


class FRSCandidateCritic(nn.Module):
    """Scalar ``Q(s, z)`` over a full pi0 noise trajectory.

    The coarse action index is intentionally absent. It only identifies a row
    in the state-dependent candidate bank; the critic receives the selected
    noise trajectory itself.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        candidate_shape: tuple[int, int],
        obs_feature_dim: int = 256,
        noise_feature_dim: int = 256,
        hidden_dim: int = 256,
        featurizer: dict[str, list | int | nn.Module] | None = None,
        image_encoder_type: str | None = None,
        impala_nn_scale: int = 1,
        impala_num_blocks_per_stack: int = 2,
    ):
        super().__init__()
        if not isinstance(observation_space, gym.spaces.Dict):
            raise TypeError("FRSCandidateCritic requires a Dict observation space.")
        if len(candidate_shape) != 2 or min(candidate_shape) <= 0:
            raise ValueError(
                "candidate_shape must be (action_horizon, latent_dim), got "
                f"{candidate_shape}."
            )

        self.observation_space = observation_space
        self.obs_keys = tuple(observation_space.spaces.keys())
        self.candidate_shape = tuple(int(v) for v in candidate_shape)
        self.noise_dim = int(np.prod(self.candidate_shape))

        self.obs_featurizer = ObservationFeaturizer(
            observation_space=observation_space,
            featurizer_cfg=featurizer,
            activation="relu",
            use_layer_norm=False,
            dropout_rate=0.0,
            image_encoder_type=image_encoder_type,
            impala_nn_scale=impala_nn_scale,
            impala_num_blocks_per_stack=impala_num_blocks_per_stack,
            impala_output_dim=obs_feature_dim,
        )
        if self.obs_featurizer.output_dim <= 0:
            raise ValueError("Observation featurizer produced no numeric features.")

        self.obs_encoder = nn.Sequential(
            nn.Linear(self.obs_featurizer.output_dim, obs_feature_dim),
            nn.ReLU(),
            nn.Linear(obs_feature_dim, obs_feature_dim),
            nn.ReLU(),
        )
        self.noise_encoder = nn.Sequential(
            nn.Linear(self.noise_dim, noise_feature_dim),
            nn.ReLU(),
            nn.Linear(noise_feature_dim, noise_feature_dim),
            nn.ReLU(),
        )
        self.output_mlp = nn.Sequential(
            nn.Linear(obs_feature_dim + noise_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.value_head = nn.Linear(hidden_dim, 1)

    def _batched_obs(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        result = {}
        for key in self.obs_keys:
            if key not in obs:
                raise KeyError(f"Observation is missing critic input key {key!r}.")
            value = obs[key]
            expected_ndim = len(self.observation_space.spaces[key].shape)
            if value.dim() == expected_ndim:
                value = value.unsqueeze(0)
            result[key] = value
        return result

    def encode_obs(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        device = next(self.parameters()).device
        flat = self.obs_featurizer.flatten_obs(
            self._batched_obs(obs),
            device=device,
        )
        return self.obs_encoder(flat.float())

    def encode_noise(self, noise: torch.Tensor) -> torch.Tensor:
        if noise.dim() == len(self.candidate_shape):
            noise = noise.unsqueeze(0)
        if tuple(noise.shape[-2:]) != self.candidate_shape:
            raise ValueError(
                f"Expected noise shape (..., {self.candidate_shape}), got "
                f"{tuple(noise.shape)}."
            )
        return self.noise_encoder(noise.float().reshape(noise.shape[0], -1))

    def compute_pooled(
        self,
        obs: dict[str, torch.Tensor],
        noise: torch.Tensor,
    ) -> torch.Tensor:
        obs_feat = self.encode_obs(obs)
        noise_feat = self.encode_noise(noise)
        if obs_feat.shape[0] != noise_feat.shape[0]:
            raise ValueError(
                f"Observation/noise batch mismatch: {obs_feat.shape[0]} vs "
                f"{noise_feat.shape[0]}."
            )
        return self.output_mlp(torch.cat([obs_feat, noise_feat], dim=-1))

    def forward(self, obs: dict[str, torch.Tensor], noise: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.compute_pooled(obs, noise)).squeeze(-1)

    def compute_candidate_pooled(
        self,
        obs: dict[str, torch.Tensor],
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        """Score a ``(B, C, H, D)`` candidate bank as ``(B, C)``."""
        if candidates.dim() == 3:
            candidates = candidates.unsqueeze(0)
        if candidates.dim() != 4 or tuple(candidates.shape[-2:]) != self.candidate_shape:
            raise ValueError(
                "Candidate bank must have shape (B, C, H, D) with trailing "
                f"shape {self.candidate_shape}; got {tuple(candidates.shape)}."
            )
        batch_size, num_candidates = candidates.shape[:2]
        obs_feat = self.encode_obs(obs)
        if obs_feat.shape[0] != batch_size:
            raise ValueError(
                f"Observation/candidate batch mismatch: {obs_feat.shape[0]} vs "
                f"{batch_size}."
            )
        noise_feat = self.encode_noise(
            candidates.reshape(batch_size * num_candidates, *self.candidate_shape)
        )
        obs_feat = (
            obs_feat.unsqueeze(1)
            .expand(batch_size, num_candidates, -1)
            .reshape(batch_size * num_candidates, -1)
        )
        pooled = self.output_mlp(torch.cat([obs_feat, noise_feat], dim=-1))
        return pooled.view(batch_size, num_candidates, -1)

    def score_candidates(
        self,
        obs: dict[str, torch.Tensor],
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        return self.value_head(self.compute_candidate_pooled(obs, candidates)).squeeze(-1)


class FRSCandidateCriticEnsemble(nn.Module):
    """DSRL-style value heads over a shared pooled state/noise representation.

    ``pooled_critic_features=True`` (default) mirrors this repo's DSRL
    ensembles (``BaseAlgorithm._create_critic_ensemble`` shares
    ``obs_featurizer`` + ``output_mlp`` and keeps only ``value_head`` private).
    All members then share the entire trunk and differ only in their final
    linear head, so ``num_critics=10`` costs ten extra scalar heads rather than
    ten networks.

    The tradeoff is deliberate but worth stating: heads over a common trunk are
    far more correlated than independent critics, so the random-subset target
    reduction removes less overestimation bias than a fully decorrelated
    ensemble would. That is what DSRL does and what the FRS App. E.3.2 preset
    assumes, so it is the default here. Set ``pooled_critic_features=False`` for
    genuinely independent critics (N x the parameters and N trunk evaluations
    per batch) when testing whether trunk correlation is what caps performance.
    """

    def __init__(
        self,
        critics: list[FRSCandidateCritic],
        reduction: str = "mean",
        pooled_critic_features: bool = True,
        prior_critics: list[FRSCandidateCritic] | None = None,
        rpf_prior_scale: float = 0.0,
    ):
        super().__init__()
        if len(critics) < 2:
            raise ValueError("FRSCandidateCriticEnsemble requires at least two critics.")
        self.critics = nn.ModuleList(critics)
        self.candidate_shape = critics[0].candidate_shape
        if any(critic.candidate_shape != self.candidate_shape for critic in critics):
            raise ValueError("All critics must use the same candidate shape.")

        self.reduction = str(reduction).lower()
        if self.reduction not in ("mean", "min"):
            raise ValueError("reduction must be 'mean' or 'min'.")
        self.pooled_critic_features = bool(pooled_critic_features)

        if self.pooled_critic_features:
            shared = critics[0]
            for critic in critics[1:]:
                critic.obs_featurizer = shared.obs_featurizer
                critic.obs_encoder = shared.obs_encoder
                critic.noise_encoder = shared.noise_encoder
                critic.output_mlp = shared.output_mlp

        # RANDOM PRIOR FUNCTIONS: Q_i = trainable_i + kappa * prior_i, prior_i a
        # FROZEN random-init critic (one per head). The frozen priors keep heads
        # apart where there is no data -> sigma_Q = Std_i Q_i is a persistent,
        # calibrated epistemic uncertainty (large where under-trained, small
        # where learned). Default (prior_critics=None): no prior term added.
        self.random_prior_functions = prior_critics is not None
        self.rpf_prior_scale = float(rpf_prior_scale)
        if self.random_prior_functions:
            if self.pooled_critic_features:
                raise ValueError(
                    "random_prior_functions requires pooled_critic_features=False: a "
                    "shared trunk cannot compensate 10 distinct per-head priors, so the "
                    "priors would not induce head disagreement."
                )
            if len(prior_critics) != len(critics):
                raise ValueError(
                    f"need one prior per head: got {len(prior_critics)} priors for "
                    f"{len(critics)} critics."
                )
            for prior in prior_critics:
                for param in prior.parameters():
                    param.requires_grad_(False)
                prior.eval()
            # Registered as a submodule so it moves with .to()/deepcopy and persists in
            # the state_dict (the priors MUST stay fixed across save/load). Frozen params
            # (requires_grad=False) are excluded from the optimizer in modeling.
            self.prior_critics = nn.ModuleList(prior_critics)

    @property
    def num_critics(self) -> int:
        return len(self.critics)

    def forward_all(
        self,
        obs: dict[str, torch.Tensor],
        noise: torch.Tensor,
    ) -> torch.Tensor:
        if self.pooled_critic_features:
            pooled = self.critics[0].compute_pooled(obs, noise)
            return torch.stack(
                [critic.value_head(pooled).squeeze(-1) for critic in self.critics],
                dim=0,
            )
        base = torch.stack([critic(obs, noise) for critic in self.critics], dim=0)
        if self.random_prior_functions:
            with torch.no_grad():
                prior = torch.stack(
                    [p(obs, noise) for p in self.prior_critics], dim=0
                )
            base = base + self.rpf_prior_scale * prior
        return base

    def score_candidates_all(
        self,
        obs: dict[str, torch.Tensor],
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        if self.pooled_critic_features:
            pooled = self.critics[0].compute_candidate_pooled(obs, candidates)
            return torch.stack(
                [critic.value_head(pooled).squeeze(-1) for critic in self.critics],
                dim=0,
            )
        base = torch.stack(
            [critic.score_candidates(obs, candidates) for critic in self.critics],
            dim=0,
        )
        if self.random_prior_functions:
            with torch.no_grad():
                prior = torch.stack(
                    [p.score_candidates(obs, candidates) for p in self.prior_critics],
                    dim=0,
                )
            base = base + self.rpf_prior_scale * prior
        return base

    def reduce(self, values: torch.Tensor) -> torch.Tensor:
        if values.shape[0] != self.num_critics:
            raise ValueError(
                f"Expected {self.num_critics} critic rows, got {values.shape[0]}."
            )
        if self.reduction == "mean":
            return values.mean(dim=0)
        return values.min(dim=0).values

    def candidate_q_values(
        self,
        obs: dict[str, torch.Tensor],
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        return self.reduce(self.score_candidates_all(obs, candidates))
