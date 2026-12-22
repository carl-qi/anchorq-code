"""Inference-time policies for evaluating a frozen, trained critic ensemble.

* ``build_checkpoint_actor`` rebuilds the training actor (plain candidate or
  particle-tilt, including adaptive beta/sigma and the annealed sigma at a given
  rollout step) from a saved ``online_algorithm`` config.
* ``InferenceParticleActor`` is the tilt/select inference path. It uses the
  training actor's cloud construction and selection rule, including adaptive
  sigma, but reuses per-head scores for beta and defers diagnostic CPU copies.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping

import torch

from .actor import FRSCandidateActor
from .particle_actor import FRSParticleTiltActor


class InferenceParticleActor(FRSParticleTiltActor):
    """The tilt/select inference path without redundant critic evaluation."""

    def tilt(self, obs, candidates):
        sigma = (
            self._state_adaptive_sigma(obs, candidates)
            if self.adaptive_sigma_from_sigma_q
            else None
        )
        cloud = self._build_cloud(candidates, sigma=sigma)
        all_q = self._score_cloud_all(obs, cloud)
        q = self.critics.reduce(all_q)
        sigma_q = all_q.std(dim=0).flatten(start_dim=1).median(dim=-1).values
        beta = (
            sigma_q.clamp_min(self.adaptive_beta_sigma_floor).reciprocal()
            if self.adaptive_beta_from_sigma_q
            else q.new_full((q.shape[0],), 1.0 / self.particle_temperature)
        )
        if self.mode == "select":
            best = q.argmax(dim=-1)
            index = best[..., None, None, None].expand(
                *best.shape, 1, *cloud.shape[3:]
            )
            tilted = cloud.gather(2, index).squeeze(2)
            values = q.max(dim=-1).values
            weights = torch.zeros_like(q).scatter_(-1, best.unsqueeze(-1), 1.0)
        else:
            # Keep division for fixed T to match the reference rounding.
            logits = (
                q * beta[:, None, None]
                if self.adaptive_beta_from_sigma_q
                else q / self.particle_temperature
            )
            weights = logits.softmax(dim=-1)
            tilted = (weights[..., None, None] * cloud).sum(dim=2)
            values = (weights * q).sum(dim=-1)
        diagnostics = {
            "particle_drift": (tilted - candidates).flatten(2).norm(dim=-1).mean(),
            "particle_ess": weights.square().sum(-1).clamp_min(1e-12).reciprocal().mean(),
            "particle_q_spread": (q.max(-1).values - q.min(-1).values).mean(),
            "sigma_q_median": sigma_q.mean(),
            "selected_cloud_value": values.max(-1).values.mean(),
            "beta_eff": beta.mean(),
        }
        if sigma is not None:
            diagnostics["sigma_state_mean"] = sigma.mean()
            diagnostics["sigma_state_std"] = sigma.std(unbiased=False)
        return tilted, values, diagnostics

    def last_diagnostics(self):
        return {
            key: float(value.detach().cpu()) if torch.is_tensor(value) else value
            for key, value in super().last_diagnostics().items()
        }


def build_checkpoint_actor(
    critics,
    config: Mapping,
    num_actions: int,
    *,
    rollout_step: int = 0,
    optimized: bool = False,
):
    """Recover every supported actor setting from a resolved saved config.

    ``rollout_step`` is the outer decision count, not the optimizer's step
    counter saved in ``training_state.json``. This matters for annealed sigma.
    """
    mode = str(config.get("particle_mode", "none")).lower()
    if mode == "none" or int(config.get("particle_count", 0)) <= 0:
        return FRSCandidateActor(
            critics, num_actions=num_actions, emit_noise_vector=True
        )
    aliases = {
        "num_particles": "particle_count",
        "include_center": "particle_include_center",
    }
    kwargs = {}
    for name, parameter in inspect.signature(FRSParticleTiltActor.__init__).parameters.items():
        if name in ("self", "critics", "num_actions", "mode"):
            continue
        key = aliases.get(name, name)
        kwargs[name] = config.get(key, parameter.default)
    cls = InferenceParticleActor if optimized else FRSParticleTiltActor
    actor = cls(critics, num_actions=num_actions, mode=mode, **kwargs)
    actor._act_step.fill_(int(rollout_step))
    return actor
