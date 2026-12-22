"""Coarse-to-fine particle tilting over the FRS candidate bank.

The plain candidate actor is limited to the ``|A|`` exact reversed-noise centers
the env publishes: it can pick the best cardinal direction but cannot express
anything between two of them, or a slightly-off-axis version of one.

This module keeps that coarse structure -- no actor network, no policy gradient
-- and refines it with a particle step. Around each cardinal center ``z_c`` we
draw ``M`` perturbations, score them all with the existing critic, and combine
them by a softmax-in-Q weighted average:

    z_c^(m) = z_c + sigma * eps^(m),      eps^(m) ~ N(0, I),  z_c^(0) = z_c
    w_c^(m) = softmax_m( Q(s, z_c^(m)) / T )
    z_c*    = sum_m w_c^(m) z_c^(m)          <- the "tilted" center
    c*      = argmax_c  sum_m w_c^(m) Q(s, z_c^(m))   (soft value of the cloud)

so the executed noise is a Q-weighted barycenter of the cloud around the winning
direction, not one raw center. The tilt is what buys sub-cardinal resolution:
if the critic prefers particles on one side of ``z_c``, ``z_c*`` slides that way.

Two temperature limits are worth knowing:

* ``T -> 0``  reduces to argmax over all ``|A| * (M+1)`` particles, i.e. pure
  rejection sampling (the ``select`` mode below).
* ``T -> inf`` reduces to the plain center ``z_c`` in expectation, i.e. the
  original no-tilt behavior.

This is deliberately a *rollout-time* refinement. The critic is trained exactly
as before on whatever z was executed -- and because the executed z is recorded
as a vector, the tilted barycenter is what gets learned from, so training stays
consistent with behavior. With ``particle_tilt_target`` (the default) the
bootstrap target also tilts the next-state clouds, so it evaluates the same
tilted policy.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from anchorq.envs.discrete_action_wrapper import (
    FRS_CANDIDATE_BANK_KEY,
)
from anchorq.modules.frs_candidate_q.critic import (
    FRSCandidateCriticEnsemble,
)

PARTICLE_MODES = ("tilt", "select", "none")


class FRSParticleTiltActor(nn.Module):
    """Epsilon-greedy over cardinal directions, refined by Q-weighted particles.

    Emits a noise vector of shape ``(B, H, D)`` -- the tilted center -- which the
    wrapper denoises directly. Falls back to exactly the plain candidate actor
    when ``num_particles == 0`` or ``mode == "none"``.
    """

    normalize_actions: bool = False

    def __init__(
        self,
        critics: FRSCandidateCriticEnsemble,
        num_actions: int,
        candidate_key: str = FRS_CANDIDATE_BANK_KEY,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 50_000,
        num_particles: int = 8,
        particle_sigma: float = 0.3,
        particle_temperature: float = 1.0,
        mode: str = "tilt",
        include_center: bool = True,
        particle_sigma_start: float = -1.0,
        particle_sigma_anneal_steps: int = 0,
        adaptive_beta_from_sigma_q: bool = False,
        adaptive_beta_sigma_floor: float = 1e-3,
        adaptive_sigma_from_sigma_q: bool = False,
        sigma_min: float = 0.05,
        sigma_max: float = 0.3,
    ):
        super().__init__()
        # ADAPTIVE beta = 1/sigma_Q (Thompson/Boltzmann): replace the fixed tilt
        # beta=1/particle_temperature with a per-STATE beta = 1/max(median_cloud
        # sigma_Q, floor), so the tilt sharpness tracks how well the critic knows
        # the values here (needs a calibrated sigma_Q, i.e.
        # random_prior_functions). Default False: fixed 1/particle_temperature.
        self.adaptive_beta_from_sigma_q = bool(adaptive_beta_from_sigma_q)
        self.adaptive_beta_sigma_floor = float(adaptive_beta_sigma_floor)
        # ADAPTIVE sigma(s) = reach-where-uncertain: the cloud REACH tracks
        # epistemic sigma_Q. Per decision, probe a cloud at sigma_max, measure the
        # per-state median sigma_Q, clip it to u in [0,1] (_normalize_sigma_q),
        # and build the SELECTION cloud at sigma(s) = sigma_min + (sigma_max-sigma_min)*u.
        # Wide reach where the critic is unsure of its estimate, narrow where confident;
        # explore->exploit falls out of sigma_Q's decay. Needs a calibrated sigma_Q
        # (random_prior_functions). Default False: fixed reach (current_sigma()).
        self.adaptive_sigma_from_sigma_q = bool(adaptive_sigma_from_sigma_q)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.critics = critics
        self.num_actions = int(num_actions)
        self.candidate_key = str(candidate_key)
        self.eps_start = float(eps_start)
        self.eps_end = float(eps_end)
        self.eps_decay_steps = max(1, int(eps_decay_steps))
        self.register_buffer("_act_step", torch.zeros((), dtype=torch.long))

        self.num_particles = max(0, int(num_particles))
        self.particle_sigma = float(particle_sigma)   # END (final) sigma
        if self.particle_sigma < 0.0:
            raise ValueError(
                f"particle_sigma must be >= 0, got {self.particle_sigma}."
            )
        # SIGMA ANNEALING (warmup->tilt curriculum). sigma anneals
        # start -> particle_sigma(end) over anneal_steps act() calls. At sigma=0
        # every perturbation collapses onto the anchor z_c, so behavior equals
        # the plain candidate actor (a sample-efficient warmup); as sigma grows
        # the tilt gains reach into the noise ball. Disabled (fixed
        # particle_sigma) when start < 0 or anneal_steps <= 0.
        self.particle_sigma_start = float(particle_sigma_start)
        self.particle_sigma_anneal_steps = int(particle_sigma_anneal_steps)
        self.particle_temperature = float(particle_temperature)
        if self.particle_temperature <= 0.0:
            raise ValueError(
                "particle_temperature must be > 0 (use mode='select' for the "
                f"zero-temperature argmax); got {self.particle_temperature}."
            )
        self.mode = str(mode).lower()
        if self.mode not in PARTICLE_MODES:
            raise ValueError(
                f"mode must be one of {PARTICLE_MODES}; got {mode!r}."
            )
        self.include_center = bool(include_center)

    # ---------------------------------------------------------------- schedule
    def current_epsilon(self) -> float:
        step = int(self._act_step.item())
        fraction = min(1.0, step / self.eps_decay_steps)
        return self.eps_start + fraction * (self.eps_end - self.eps_start)

    def current_sigma(self) -> float:
        """Annealed particle_sigma (reach of the tilt). start -> particle_sigma
        over anneal_steps; fixed at particle_sigma when disabled."""
        if self.particle_sigma_start < 0.0 or self.particle_sigma_anneal_steps <= 0:
            return self.particle_sigma
        step = int(self._act_step.item())
        frac = min(1.0, step / self.particle_sigma_anneal_steps)
        return self.particle_sigma_start + frac * (
            self.particle_sigma - self.particle_sigma_start
        )

    @property
    def tilting_enabled(self) -> bool:
        if self.mode == "none" or self.num_particles <= 0:
            return False
        # Reach = the largest sigma this run will ever use. Fixed sigma -> that's
        # particle_sigma; under annealing it's max(start, end), so a REVERSE anneal
        # (start > end, e.g. 0.3 -> 0.0) still tilts early even though the END sigma
        # is 0 -- and it self-disables late because current_sigma() -> 0 collapses
        # the cloud onto the anchor. Fixed sigma / forward anneal are unchanged.
        annealing = (
            self.particle_sigma_start >= 0.0 and self.particle_sigma_anneal_steps > 0
        )
        reach = (
            max(self.particle_sigma, self.particle_sigma_start)
            if annealing
            else self.particle_sigma
        )
        return reach > 0.0

    # ---------------------------------------------------------------- particles
    def _build_cloud(self, candidates: torch.Tensor, sigma=None) -> torch.Tensor:
        """Expand ``(B, C, H, D)`` centers into ``(B, C, M+1, H, D)`` particles.

        Particle 0 is the untouched center whenever ``include_center`` is set, so
        the cloud always contains the exact FRS-reachable steer and the tilt can
        only improve on it under a well-calibrated critic.

        ``sigma``: reach. None (default) -> ``current_sigma()`` scalar. A float or
        a per-state tensor of shape ``(B,)`` (adaptive sigma(s)); a ``(B,)``
        tensor broadcasts over the (C, M+1, H, D) axes.
        """
        batch, num_c = candidates.shape[:2]
        trailing = candidates.shape[2:]
        m = self.num_particles
        if sigma is None:
            sigma = self.current_sigma()   # annealed reach (sigma=0 => vanilla)
        cloud = candidates.unsqueeze(2).expand(batch, num_c, m + 1, *trailing).clone()
        if torch.is_tensor(sigma):
            # per-state (B,) -> (B,1,1,1,1) broadcasts over (C, M, H, D).
            s_pert = sigma.view(batch, *([1] * (cloud[:, :, 1:].dim() - 1)))
        else:
            s_pert = sigma
        noise = torch.randn_like(cloud[:, :, 1:]) * s_pert
        cloud[:, :, 1:] = cloud[:, :, 1:] + noise
        if not self.include_center:
            # Perturb particle 0 too; the raw center is then not guaranteed present.
            if torch.is_tensor(sigma):
                s0 = sigma.view(batch, *([1] * (cloud[:, :, 0].dim() - 1)))
            else:
                s0 = sigma
            cloud[:, :, 0] = cloud[:, :, 0] + torch.randn_like(cloud[:, :, 0]) * s0
        return cloud

    def _normalize_sigma_q(self, sig_q: torch.Tensor) -> torch.Tensor:
        """Per-state σ_Q ``(B,)`` -> ``u in [0,1]`` by a FIXED clip (NO running average,
        no memory): ``u = clip(sigma_Q, 0, 1)``. The σ_Q scale is set by the RPF prior
        scale κ (rpf_prior_scale) -- the existing knob -- so there is no new normalization
        constant. u is a pure function of the current state's σ_Q, fresh every decision.
        """
        return sig_q.clamp(0.0, 1.0)

    def _state_adaptive_sigma(self, obs, candidates: torch.Tensor) -> torch.Tensor:
        """sigma(s) ``(B,)`` for adaptive reach: probe a cloud at ``sigma_max``, take
        THIS state's median sigma_Q (over the cloud), clip-normalize -> u, map to
        ``sigma_min + (sigma_max-sigma_min)*u``. Recomputed fresh from the live heads
        every decision -- NO average over states, no memory across time (state- and
        learning-time-adaptive). Probe is critic-only (no pi0 decode)."""
        probe = self._build_cloud(candidates, sigma=self.sigma_max)
        sig_q = self._cloud_sigma_q_median(obs, probe)          # (B,)
        u = self._normalize_sigma_q(sig_q)                       # (B,) in [0,1]
        return self.sigma_min + (self.sigma_max - self.sigma_min) * u

    def _score_cloud(
        self,
        obs: dict[str, torch.Tensor],
        cloud: torch.Tensor,
    ) -> torch.Tensor:
        """Score ``(B, C, M+1, H, D)`` -> ``(B, C, M+1)`` with one critic call."""
        batch, num_c, num_p = cloud.shape[:3]
        trailing = cloud.shape[3:]
        flat = cloud.reshape(batch, num_c * num_p, *trailing)
        q_flat = self.critics.candidate_q_values(obs, flat)
        return q_flat.view(batch, num_c, num_p)

    def _score_cloud_all(
        self,
        obs: dict[str, torch.Tensor],
        cloud: torch.Tensor,
    ) -> torch.Tensor:
        """Per-HEAD scores of ``(B,C,M+1,H,D)`` -> ``(E,B,C,M+1)`` (one critic call).

        Keeps the ensemble axis so callers can form the per-candidate std across
        heads (sigma_Q) used by adaptive beta and adaptive sigma.
        """
        batch, num_c, num_p = cloud.shape[:3]
        flat = cloud.reshape(batch, num_c * num_p, *cloud.shape[3:])
        q_all = self.critics.score_candidates_all(obs, flat)   # (E, B, N)
        return q_all.view(q_all.shape[0], batch, num_c, num_p)

    def _cloud_sigma_q_median(self, obs, cloud) -> torch.Tensor:
        """Per-state median over the cloud of sigma_Q = Std across critic heads -> (B,).
        The local epistemic-uncertainty summary used for adaptive beta = 1/sigma_Q."""
        q_all = self._score_cloud_all(obs, cloud)                # (E,B,C,M+1)
        sig = q_all.std(dim=0)                                   # (B,C,M+1)
        return sig.flatten(start_dim=1).median(dim=-1).values    # (B,)

    def tilt(
        self,
        obs: dict[str, torch.Tensor],
        candidates: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Return ``(tilted_centers (B,C,H,D), soft_values (B,C), diagnostics)``."""
        if self.adaptive_sigma_from_sigma_q:
            _sig_state = self._state_adaptive_sigma(obs, candidates)   # (B,)
            cloud = self._build_cloud(candidates, sigma=_sig_state)
        else:
            _sig_state = None
            cloud = self._build_cloud(candidates)
        q = self._score_cloud(obs, cloud)  # (B, C, M+1)
        # Adaptive beta = 1/sigma_Q (per-state, (B,1,1)) vs fixed
        # 1/particle_temperature. Kept as a separate branch so the fixed-beta
        # expression stays a division by the temperature.
        _adaptive = self.adaptive_beta_from_sigma_q
        _sigma_q_med = None
        if _adaptive:
            _sigma_q_med = self._cloud_sigma_q_median(obs, cloud)   # (B,)
            _inv_t = (
                1.0 / _sigma_q_med.clamp_min(self.adaptive_beta_sigma_floor)
            ).view(-1, 1, 1)

        if self.mode == "select":
            # Zero-temperature: pick the single best particle per direction.
            best = q.argmax(dim=-1)  # (B, C)
            idx = best[..., None, None, None].expand(
                *best.shape, 1, *cloud.shape[3:]
            )
            tilted = cloud.gather(2, idx).squeeze(2)
            values = q.max(dim=-1).values
            weights = torch.zeros_like(q).scatter_(-1, best.unsqueeze(-1), 1.0)
        else:
            weights = torch.softmax(
                q * _inv_t if _adaptive else q / self.particle_temperature, dim=-1
            )
            # Q-weighted barycenter of the cloud.
            tilted = (weights[..., None, None] * cloud).sum(dim=2)
            # Soft value of the cloud, i.e. how good this direction is once the
            # critic is allowed to reweight within it.
            values = (weights * q).sum(dim=-1)

        with torch.no_grad():
            drift = (tilted - candidates).flatten(start_dim=2).norm(dim=-1)
            # Effective number of particles carrying the weight: M+1 means the
            # critic is indifferent (no tilt), 1 means it collapsed onto one.
            ess = 1.0 / weights.square().sum(dim=-1).clamp_min(1e-12)
            diagnostics = {
                "particle_drift": float(drift.mean().item()),
                "particle_ess": float(ess.mean().item()),
                "particle_q_spread": float(
                    (q.max(dim=-1).values - q.min(dim=-1).values).mean().item()
                ),
            }
            if _sig_state is not None:
                diagnostics["sigma_state_mean"] = float(_sig_state.mean().item())
                # per-decision spread of sigma(s) across the batch of states -> confirms
                # sigma(s) is genuinely per-STATE (0 when batch=1; watch its time-series
                # range and this together to see cross-state variation).
                diagnostics["sigma_state_std"] = float(_sig_state.std(unbiased=False).item())
            if _adaptive and _sigma_q_med is not None:
                diagnostics["sigma_q_median"] = float(_sigma_q_med.mean().item())
                diagnostics["beta_eff"] = float(_inv_t.mean().item())
        return tilted, values, diagnostics

    # ---------------------------------------------------------------- rollout
    @torch.no_grad()
    def act(
        self,
        obs: dict[str, torch.Tensor],
        actor_state: Any = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, Any]:
        if self.candidate_key not in obs:
            raise KeyError(
                f"Observation is missing FRS candidate bank {self.candidate_key!r}."
            )
        candidates = obs[self.candidate_key].float()
        # The rollout worker keeps the env axis, so the bank arrives (B, C, H, D).
        # EvaluationWorker strips it (``_extract_env_data(obs, 0)``), so at eval
        # the bank is (C, H, D). Re-add the batch axis here rather than deeper in
        # the cloud reshape, which would otherwise read C as the batch and fold
        # the particle axis into H.
        squeezed_batch = candidates.dim() == 3
        if squeezed_batch:
            candidates = candidates.unsqueeze(0)
            obs = {
                key: (value.unsqueeze(0) if torch.is_tensor(value) else value)
                for key, value in obs.items()
            }
            obs[self.candidate_key] = candidates

        if self.tilting_enabled:
            executable, values, diag = self.tilt(obs, candidates)
            self._last_diagnostics = diag
        else:
            executable = candidates
            values = self.critics.candidate_q_values(obs, candidates)
            self._last_diagnostics = {}

        if values.shape[-1] != self.num_actions:
            raise ValueError(
                f"Expected {self.num_actions} candidate scores, got "
                f"shape {tuple(values.shape)}."
            )

        greedy = values.argmax(dim=-1)
        if deterministic:
            actions = greedy
        else:
            self._act_step += 1
            epsilon = self.current_epsilon()
            random_mask = torch.rand(greedy.shape[0], device=greedy.device) < epsilon
            random_actions = torch.randint(
                self.num_actions,
                size=greedy.shape,
                device=greedy.device,
            )
            actions = torch.where(random_mask, random_actions, greedy)

        # Always emit the executed noise vector: the tilted center is not a bank
        # row, so an index could not describe it, and the critic must train on
        # exactly what ran.
        batch_indices = torch.arange(executable.shape[0], device=executable.device)
        chosen = executable[batch_indices, actions].float()
        if squeezed_batch:
            # Mirror the caller's convention: eval passed an unbatched obs and
            # feeds our return straight to a 1-env vector env, which expects the
            # leading env axis back. Keeping (1, H, D) is what the wrapper's
            # _as_explicit_noise accepts, so do NOT drop to (H, D).
            chosen = chosen[:1]
        return chosen, actor_state

    def last_diagnostics(self) -> dict:
        return dict(getattr(self, "_last_diagnostics", {}) or {})

    def get_initial_state(self):
        return None
