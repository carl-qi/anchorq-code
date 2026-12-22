"""Shared step counters used to give every wandb log call a consistent set
of x-axes.

Three counters are tracked:
    - ``gradient_step``: number of optimizer updates taken by the algorithm.
    - ``total_env_steps``: real underlying MuJoCo env steps (i.e. the
      per-inner-step count, matching EpisodeTracker.total_env_steps).
    - ``total_chunk_steps``: number of outer decisions the runner has taken
      (one per chunk in the DiscreteCardinalActionWrapper / DSRL paths).

The runner owns the tracker, hands it to the logger, and attaches it to the
algorithm. Algorithms bump ``gradient_step``; the runner bumps the two env
counters after each rollout. On every log call, the wandb logger attaches
all three as scalars so wandb can plot any metric against any counter.
"""

from __future__ import annotations

from dataclasses import dataclass


GRADIENT_STEP_KEY = "train/gradient_step"
TOTAL_ENV_STEPS_KEY = "train/total_env_steps"
TOTAL_CHUNK_STEPS_KEY = "train/total_chunk_steps"


@dataclass
class StepTracker:
    gradient_step: int = 0
    total_env_steps: int = 0
    total_chunk_steps: int = 0

    def snapshot(self) -> dict:
        return {
            GRADIENT_STEP_KEY: int(self.gradient_step),
            TOTAL_ENV_STEPS_KEY: int(self.total_env_steps),
            TOTAL_CHUNK_STEPS_KEY: int(self.total_chunk_steps),
        }
