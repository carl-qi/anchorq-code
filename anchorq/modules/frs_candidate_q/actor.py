"""Coarse epsilon-greedy actor over state-dependent FRS noise candidates."""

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


class FRSCandidateActor(nn.Module):
    """Select an FRS candidate index with DQN-style epsilon-greedy exploration."""

    normalize_actions: bool = False

    def __init__(
        self,
        critics: FRSCandidateCriticEnsemble,
        num_actions: int,
        candidate_key: str = FRS_CANDIDATE_BANK_KEY,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 50_000,
        emit_noise_vector: bool = False,
    ):
        super().__init__()
        self.critics = critics
        self.num_actions = int(num_actions)
        self.candidate_key = str(candidate_key)
        # Emit the SELECTED ROW's noise vector instead of its index. Behavior is
        # identical (same row, same denoise), but the recorded action then has
        # the (H, D) shape the particle-tilt actor produces.
        #
        # This matters because the replay buffer cannot hold mixed action shapes:
        # ``_convert_batch_to_tensors`` stacks them and raises on ragged input.
        # Checkpoint evaluation uses it so every evaluated policy executes an
        # explicit noise vector.
        self.emit_noise_vector = bool(emit_noise_vector)
        self.eps_start = float(eps_start)
        self.eps_end = float(eps_end)
        self.eps_decay_steps = max(1, int(eps_decay_steps))
        self.register_buffer("_act_step", torch.zeros((), dtype=torch.long))

    def current_epsilon(self) -> float:
        step = int(self._act_step.item())
        fraction = min(1.0, step / self.eps_decay_steps)
        return self.eps_start + fraction * (self.eps_end - self.eps_start)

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
        candidates = obs[self.candidate_key]
        # RolloutWorker keeps the env axis, while EvaluationWorker strips it.
        # Re-add it before scoring so explicit-noise behavior always returns
        # the wrapper-compatible shape (1, H, D) at eval.
        if candidates.dim() == 3:
            candidates = candidates.unsqueeze(0)
            obs = {
                key: (value.unsqueeze(0) if torch.is_tensor(value) else value)
                for key, value in obs.items()
            }
            obs[self.candidate_key] = candidates
        if candidates.dim() != 4:
            raise ValueError(
                "FRS candidate bank must have shape (B, C, H, D) or "
                f"(C, H, D), got {tuple(candidates.shape)}."
            )

        q_values = self.critics.candidate_q_values(obs, candidates)
        if q_values.shape[-1] != self.num_actions:
            raise ValueError(
                f"Expected {self.num_actions} candidate scores, got "
                f"shape {tuple(q_values.shape)}."
            )
        greedy = q_values.argmax(dim=-1)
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
        if self.emit_noise_vector:
            # Return the exact scored noise, shape (B, H, D), for explicit-noise
            # execution.
            batch_indices = torch.arange(
                candidates.shape[0], device=candidates.device
            )
            return candidates[batch_indices, actions].float(), actor_state
        return actions.unsqueeze(-1), actor_state

    def get_initial_state(self):
        return None
