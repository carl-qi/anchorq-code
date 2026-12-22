"""Selection parity of the optimized checkpoint-evaluation actor with the training actor."""

from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pytest
import torch

from anchorq.envs import discrete_action_wrapper
from anchorq.modules.frs_candidate_q import (
    FRSCandidateCritic,
    FRSCandidateCriticEnsemble,
)
from anchorq.modules.frs_candidate_q.checkpoint_eval import build_checkpoint_actor


@pytest.fixture
def ensemble():
    torch.manual_seed(5)
    space = gym.spaces.Dict({"state": gym.spaces.Box(-1, 1, (4,), dtype=np.float32)})

    def make():
        return FRSCandidateCritic(
            space, (2, 3), obs_feature_dim=8, noise_feature_dim=8, hidden_dim=8
        )

    return FRSCandidateCriticEnsemble(
        [make() for _ in range(3)], pooled_critic_features=False,
        prior_critics=[make() for _ in range(3)], rpf_prior_scale=2,
    ).eval()


@pytest.mark.parametrize("mode", ["tilt", "select"])
@pytest.mark.parametrize("adaptive_beta,adaptive_sigma", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("batched", [False, True])
def test_optimized_selection_matches_training_actor(ensemble, mode, adaptive_beta, adaptive_sigma, batched):
    config = {
        "particle_count": 5, "particle_mode": mode,
        "particle_sigma": 0.3, "particle_sigma_start": 0.05,
        "particle_sigma_anneal_steps": 1000, "particle_temperature": 0.4,
        "adaptive_beta_from_sigma_q": adaptive_beta,
        "adaptive_sigma_from_sigma_q": adaptive_sigma,
        "sigma_min": 0.05, "sigma_max": 0.3,
    }
    reference = build_checkpoint_actor(ensemble, config, 7, rollout_step=500)
    optimized = build_checkpoint_actor(ensemble, config, 7, rollout_step=500, optimized=True)
    assert optimized.adaptive_beta_from_sigma_q == adaptive_beta
    assert optimized.adaptive_sigma_from_sigma_q == adaptive_sigma
    assert optimized.particle_temperature == 0.4
    assert optimized.current_sigma() == pytest.approx(0.175)
    obs = {
        "state": torch.randn(2, 4),
        discrete_action_wrapper.FRS_CANDIDATE_BANK_KEY: torch.randn(2, 7, 2, 3),
    }
    if not batched:
        obs = {key: value[0] for key, value in obs.items()}
    torch.manual_seed(71)
    expected, _ = reference.act(obs, deterministic=True)
    torch.manual_seed(71)
    with patch.object(ensemble, "score_candidates_all", wraps=ensemble.score_candidates_all) as score:
        actual, _ = optimized.act(obs, deterministic=True)
        assert score.call_count == 1 + int(adaptive_sigma)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
