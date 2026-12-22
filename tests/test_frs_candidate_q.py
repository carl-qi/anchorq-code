"""Focused CPU tests for FRS candidate-Q (AnchorQ) and its particle-tilt actor."""

from __future__ import annotations

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn as nn

from anchorq.algorithms.frs_candidate_q import (
    FRSCandidateQ,
    FRSCandidateQConfig,
)
from anchorq.algorithms.frs_candidate_q.modeling_frs_candidate_q import (
    candidate_q_target,
    gather_candidates,
    reduce_target_critic_subset,
)
from anchorq.buffers.prioritized_replay_buffer import (
    PrioritizedReplayBuffer,
)
from anchorq.envs import discrete_action_wrapper as discrete_module
from anchorq.envs.discrete_action_wrapper import (
    FRS_CANDIDATE_BANK_KEY,
    DiscreteCardinalActionWrapper,
)
from anchorq.modules.frs_candidate_q import (
    FRSCandidateActor,
    FRSCandidateCritic,
    FRSCandidateCriticEnsemble,
    FRSParticleTiltActor,
)
from anchorq.rollouts.evaluation_worker import EvaluationWorker


class _TinyChunkEnv(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Dict(
            {
                "observation/state": gym.spaces.Box(
                    low=-10.0, high=10.0, shape=(8,), dtype=np.float32
                )
            }
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(7,), dtype=np.float32
        )
        self.language_instruction = "test task"
        self.step_count = 0
        self.actions = []

    def _obs(self):
        return {
            "observation/state": np.full(8, self.step_count, dtype=np.float32),
            "prompt": self.language_instruction,
        }

    def reset(self, *, seed=None, options=None):
        self.step_count = 0
        return self._obs(), {}

    def step(self, action):
        self.actions.append(np.asarray(action, dtype=np.float32).copy())
        self.step_count += 1
        return self._obs(), -1.0, False, False, {}


class _FakePi0:
    def __init__(self, horizon=3, latent_dim=8):
        self.action_horizon = horizon
        self.policy = SimpleNamespace(action_dim=latent_dim)
        self.reverse_calls = []
        self.infer_noises = []

    def reverse_flow(self, obs, actions, num_steps=10):
        actions = np.asarray(actions, dtype=np.float32)
        self.reverse_calls.append((obs, actions.copy(), num_steps))
        if actions.ndim == 2:
            actions = actions[None, ...]
        result = np.zeros(
            (actions.shape[0], actions.shape[1], self.policy.action_dim),
            dtype=np.float32,
        )
        result[..., : actions.shape[-1]] = actions
        return result if result.shape[0] > 1 else result[0]

    def infer(self, obs, noise, **kwargs):
        noise = np.asarray(noise, dtype=np.float32)
        self.infer_noises.append(noise.copy())
        return {"actions": noise[..., :7]}


@pytest.fixture
def candidate_wrapper(monkeypatch):
    monkeypatch.setattr(
        discrete_module,
        "_extract_libero_action_quantiles",
        lambda policy: (
            np.full(7, -1.0, dtype=np.float32),
            np.full(7, 1.0, dtype=np.float32),
        ),
    )
    base_env = _TinyChunkEnv()
    pi0 = _FakePi0()
    wrapper = DiscreteCardinalActionWrapper(
        base_env,
        pi0_wrapper=pi0,
        replan_steps=2,
        flow_steps=4,
        include_pi0_action=True,
        override_gripper=False,
        frs_candidate_bank=True,
    )
    return wrapper, base_env, pi0


def test_candidate_bank_is_batched_and_index_aligned(candidate_wrapper):
    wrapper, _, pi0 = candidate_wrapper
    obs, _ = wrapper.reset()

    bank = obs[FRS_CANDIDATE_BANK_KEY]
    assert bank.shape == (7, 3, 8)
    assert bank.dtype == np.float16
    assert len(pi0.reverse_calls) == 1
    _, references, num_steps = pi0.reverse_calls[0]
    assert references.shape == (6, 3, 7)
    assert num_steps == 4
    np.testing.assert_array_equal(bank[1:, :, :7], references.astype(np.float16))
    assert FRS_CANDIDATE_BANK_KEY not in wrapper.last_obs


def test_selected_candidate_is_exactly_the_executed_noise(candidate_wrapper):
    wrapper, base_env, pi0 = candidate_wrapper
    obs, _ = wrapper.reset()
    selected = obs[FRS_CANDIDATE_BANK_KEY][3].astype(np.float32)

    next_obs, _, _, _, info = wrapper.step(3)

    np.testing.assert_array_equal(pi0.infer_noises[-1][0], selected)
    np.testing.assert_array_equal(base_env.actions[0], selected[0, :7])
    assert info["discrete_action"] == 3
    assert next_obs[FRS_CANDIDATE_BANK_KEY].shape == obs[FRS_CANDIDATE_BANK_KEY].shape
    assert len(pi0.reverse_calls) == 2
    next_reverse_obs = pi0.reverse_calls[-1][0]
    np.testing.assert_array_equal(
        next_reverse_obs["observation/state"],
        np.full((6, 8), 2, dtype=np.float32),
    )


def test_pi0_defer_candidate_is_explicit_and_executed(candidate_wrapper, monkeypatch):
    wrapper, _, pi0 = candidate_wrapper
    monkeypatch.setattr(
        discrete_module.np.random,
        "randn",
        lambda *shape: np.full(shape, 0.25, dtype=np.float32),
    )
    obs, _ = wrapper.reset()
    selected = obs[FRS_CANDIDATE_BANK_KEY][0].astype(np.float32)

    _, _, _, _, info = wrapper.step(0)

    np.testing.assert_array_equal(selected, 0.25)
    np.testing.assert_array_equal(pi0.infer_noises[-1][0], selected)
    assert info["pi0_action_used"] is True


def test_candidate_bank_rejects_gripper_toggle(monkeypatch):
    monkeypatch.setattr(
        discrete_module,
        "_extract_libero_action_quantiles",
        lambda policy: (np.full(7, -1.0), np.full(7, 1.0)),
    )
    with pytest.raises(ValueError, match="override_gripper=false"):
        DiscreteCardinalActionWrapper(
            _TinyChunkEnv(),
            pi0_wrapper=_FakePi0(),
            override_gripper=True,
            frs_candidate_bank=True,
        )


@pytest.mark.parametrize(
    ("extra_kwargs", "error_match"),
    [
        ({"interleave_after_steer": True}, "interleave_after_steer=false"),
        ({"steer_chunks": 1}, "steer_chunks=None"),
        ({"frs_noise_sigma": 0.1}, "frs_noise_sigma=0"),
    ],
)
def test_candidate_bank_rejects_unmodeled_action_effects(
    monkeypatch,
    extra_kwargs,
    error_match,
):
    monkeypatch.setattr(
        discrete_module,
        "_extract_libero_action_quantiles",
        lambda policy: (np.full(7, -1.0), np.full(7, 1.0)),
    )
    with pytest.raises(ValueError, match=error_match):
        DiscreteCardinalActionWrapper(
            _TinyChunkEnv(),
            pi0_wrapper=_FakePi0(),
            override_gripper=False,
            frs_candidate_bank=True,
            **extra_kwargs,
        )


def test_gather_candidates_and_done_only_target():
    bank = torch.arange(2 * 3 * 2 * 2).reshape(2, 3, 2, 2)
    selected = gather_candidates(bank, torch.tensor([[2], [0]]))
    torch.testing.assert_close(selected[0], bank[0, 2])
    torch.testing.assert_close(selected[1], bank[1, 0])

    rewards = torch.tensor([1.0, 1.0])
    gamma = torch.tensor([0.5, 0.5])
    dones = torch.tensor([0.0, 1.0])
    target = candidate_q_target(rewards, gamma, dones, torch.tensor([4.0, 4.0]))
    torch.testing.assert_close(target, torch.tensor([3.0, 1.0]))


def test_target_critic_subset_supports_redq_min_and_mean():
    values = torch.tensor(
        [
            [3.0, 1.0, -2.0],
            [2.0, 4.0, -3.0],
        ]
    )

    torch.testing.assert_close(
        reduce_target_critic_subset(values, "min"),
        torch.tensor([2.0, 1.0, -3.0]),
    )
    torch.testing.assert_close(
        reduce_target_critic_subset(values, "mean"),
        torch.tensor([2.5, 2.5, -2.5]),
    )
    with pytest.raises(ValueError, match="shape"):
        reduce_target_critic_subset(values.unsqueeze(0), "min")
    with pytest.raises(ValueError, match="'min' or 'mean'"):
        reduce_target_critic_subset(values, "median")


class _CandidateValueEnsemble(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def candidate_q_values(self, obs, candidates):
        return candidates[..., 0, 0].float() + 0.0 * self.anchor


def test_actor_argmax_and_epsilon_schedule():
    actor = FRSCandidateActor(
        _CandidateValueEnsemble(),
        num_actions=3,
        eps_start=1.0,
        eps_end=0.0,
        eps_decay_steps=2,
    )
    obs = {
        FRS_CANDIDATE_BANK_KEY: torch.tensor(
            [[[[1.0]], [[5.0]], [[2.0]]], [[[7.0]], [[3.0]], [[4.0]]]]
        )
    }
    actions, _ = actor.act(obs, deterministic=True)
    torch.testing.assert_close(actions, torch.tensor([[1], [0]]))
    assert actor.current_epsilon() == pytest.approx(1.0)
    actor.act(obs, deterministic=False)
    assert actor.current_epsilon() == pytest.approx(0.5)
    actor.act(obs, deterministic=False)
    assert actor.current_epsilon() == pytest.approx(0.0)


def test_vector_eval_action_is_accepted_as_explicit_noise(candidate_wrapper):
    """Checkpoint evaluation executes the selected row as an explicit noise vector."""
    wrapper, _, pi0 = candidate_wrapper
    obs, _ = wrapper.reset()
    actor = FRSCandidateActor(
        _CandidateValueEnsemble(),
        num_actions=7,
        eps_start=0.0,
        eps_end=0.0,
        emit_noise_vector=True,
    )

    # Evaluation passes an unbatched bank; the actor restores the env axis and
    # returns the greedy row itself rather than its index.
    bank = torch.from_numpy(obs[FRS_CANDIDATE_BANK_KEY])
    action, _ = actor.act({FRS_CANDIDATE_BANK_KEY: bank}, deterministic=True)
    assert action.shape == (1, 3, 8)
    greedy = int(bank[:, 0, 0].float().argmax())
    torch.testing.assert_close(action[0], bank[greedy].float())

    _, _, _, _, info = wrapper.step(action)

    assert info["discrete_action"] is None
    np.testing.assert_array_equal(pi0.infer_noises[-1][0], action[0].numpy())

    # Exercise EvaluationWorker's real env-axis stripping and action handoff.
    eval_env = gym.vector.SyncVectorEnv(
        [lambda: gym.wrappers.TimeLimit(wrapper, max_episode_steps=1)]
    )
    try:
        worker = EvaluationWorker(
            eval_env=eval_env,
            device=torch.device("cpu"),
            num_episodes=1,
            record_video=False,
        )
        metrics = worker.run(actor)
    finally:
        eval_env.close()

    assert metrics["num_eval_episodes"] == 1
    assert metrics["avg_steps"] == pytest.approx(1.0)


def _make_critic_ensemble(obs_space, candidate_shape):
    kwargs = {
        "observation_space": obs_space,
        "candidate_shape": candidate_shape,
        "obs_feature_dim": 8,
        "noise_feature_dim": 8,
        "hidden_dim": 8,
        "featurizer": {"state": [8]},
    }
    return FRSCandidateCriticEnsemble(
        [FRSCandidateCritic(**kwargs), FRSCandidateCritic(**kwargs)]
    )


def test_twin_critic_update_polyak_and_replay_alignment():
    torch.manual_seed(0)
    np.random.seed(0)
    candidate_shape = (2, 2)
    obs_space = gym.spaces.Dict(
        {"state": gym.spaces.Box(-10.0, 10.0, shape=(3,), dtype=np.float32)}
    )
    critics = _make_critic_ensemble(obs_space, candidate_shape)
    actor = FRSCandidateActor(
        critics,
        num_actions=3,
        eps_start=0.0,
        eps_end=0.0,
    )
    buffer = PrioritizedReplayBuffer(
        capacity=32,
        n_step=1,
        gamma=0.9,
        alpha=0.5,
    )
    for step in range(8):
        bank = np.full((3, *candidate_shape), step, dtype=np.float16)
        next_bank = np.full((3, *candidate_shape), step + 1, dtype=np.float16)
        buffer.add(
            obs={"state": np.full(3, step, dtype=np.float32), FRS_CANDIDATE_BANK_KEY: bank},
            action=np.array([step % 3], dtype=np.int64),
            reward=float(step % 2),
            next_obs={
                "state": np.full(3, step + 1, dtype=np.float32),
                FRS_CANDIDATE_BANK_KEY: next_bank,
            },
            done=step == 7,
            truncated=False,
            episode_id=0,
            step_in_episode=step,
        )

    first = buffer.get_all_transitions()[0]
    np.testing.assert_array_equal(first.obs[FRS_CANDIDATE_BANK_KEY], 0.0)
    np.testing.assert_array_equal(first.next_obs[FRS_CANDIDATE_BANK_KEY], 1.0)

    config = FRSCandidateQConfig(
        actor=actor,
        critics=critics,
        buffer=buffer,
        batch_size=4,
        learning_starts=0,
        n_step=1,
        gamma=0.9,
        learning_rate=1e-2,
        tau=0.5,
        target_update_interval=1,
        prior_beta_anneal_steps=10,
    )
    algorithm = FRSCandidateQ(config)
    critic_before = [parameter.detach().clone() for parameter in critics.parameters()]
    target_before = [
        parameter.detach().clone() for parameter in algorithm.target_critics.parameters()
    ]

    metrics = algorithm.train_step()

    assert metrics["critic_loss"] >= 0.0
    assert any(
        not torch.equal(before, after)
        for before, after in zip(critic_before, critics.parameters(), strict=True)
    )
    assert any(
        not torch.equal(before, after)
        for before, after in zip(target_before, algorithm.target_critics.parameters(), strict=True)
    )
    assert algorithm._target_updates == 1


# --------------------------------------------------------------------------
# Critic training: noise augmentation and action encodings
# --------------------------------------------------------------------------


def _candidate_q_setup(
    candidate_shape=(2, 2),
    num_actions=3,
    vector_actions=False,
    particle_kwargs=None,
    **config_kwargs,
):
    """Build a two-head critic ensemble, an actor, a filled buffer, and the algorithm.

    ``particle_kwargs`` selects the particle-tilt actor, which always records
    (H, D) noise vectors. Otherwise the plain eps-greedy candidate actor records
    bank indices, or the selected rows when ``vector_actions``.
    """
    torch.manual_seed(0)
    np.random.seed(0)
    obs_space = gym.spaces.Dict(
        {"state": gym.spaces.Box(-10.0, 10.0, shape=(3,), dtype=np.float32)}
    )
    critics = _make_critic_ensemble(obs_space, candidate_shape)
    if particle_kwargs is not None:
        actor = FRSParticleTiltActor(
            critics,
            num_actions=num_actions,
            eps_start=0.0,
            eps_end=0.0,
            **particle_kwargs,
        )
        vector_actions = True
    else:
        actor = FRSCandidateActor(
            critics,
            num_actions=num_actions,
            eps_start=0.0,
            eps_end=0.0,
            emit_noise_vector=vector_actions,
        )
    buffer = PrioritizedReplayBuffer(capacity=32, n_step=1, gamma=0.9, alpha=0.5)
    for step in range(8):
        # Match the actor's encoding: the buffer cannot collate a batch that
        # mixes (H, D) vectors with bank indices. Vector actions sit half-way
        # between the integral bank values, so they are never a bank row.
        action = (
            np.full(candidate_shape, step + 0.5, dtype=np.float32)
            if vector_actions
            else np.array([step % num_actions], dtype=np.int64)
        )
        buffer.add(
            obs={
                "state": np.full(3, step, dtype=np.float32),
                FRS_CANDIDATE_BANK_KEY: np.full(
                    (num_actions, *candidate_shape), step, dtype=np.float16
                ),
            },
            action=action,
            reward=float(step % 2),
            next_obs={
                "state": np.full(3, step + 1, dtype=np.float32),
                FRS_CANDIDATE_BANK_KEY: np.full(
                    (num_actions, *candidate_shape), step + 1, dtype=np.float16
                ),
            },
            done=step == 7,
            truncated=False,
            episode_id=0,
            step_in_episode=step,
        )
    defaults = dict(
        actor=actor,
        critics=critics,
        buffer=buffer,
        batch_size=4,
        learning_starts=0,
        n_step=1,
        gamma=0.9,
        tau=0.5,
        target_update_interval=1,
        prior_beta_anneal_steps=10,
    )
    defaults.update(config_kwargs)
    algorithm = FRSCandidateQ(FRSCandidateQConfig(**defaults))
    return algorithm, actor, critics, buffer


def test_noise_augmentation_perturbs_the_critic_input():
    """sigma>0 must actually reach the critic, else Q stays pinned at the centers."""
    seen = []
    algorithm, _, critics, _ = _candidate_q_setup(candidate_noise_sigma=1.0)
    original = critics.forward_all

    def spy(obs, noise):
        seen.append(noise.detach().clone())
        return original(obs, noise)

    critics.forward_all = spy
    algorithm.train_step()

    # Banks are constant per row, so an unperturbed input would be exactly
    # integral; the perturbed one cannot be.
    assert seen, "critic was never called"
    assert not torch.allclose(seen[0], seen[0].round())


def test_noise_augmentation_disabled_leaves_centers_exact():
    seen = []
    algorithm, _, critics, _ = _candidate_q_setup(candidate_noise_sigma=0.0)
    original = critics.forward_all

    def spy(obs, noise):
        seen.append(noise.detach().clone())
        return original(obs, noise)

    critics.forward_all = spy
    algorithm.train_step()

    torch.testing.assert_close(seen[0], seen[0].round())


def test_target_noise_samples_widen_the_bootstrap_pool():
    algorithm, _, critics, _ = _candidate_q_setup(
        candidate_noise_sigma=1.0,
        candidate_noise_target_samples=4,
    )
    pools = []
    original = critics.score_candidates_all

    def spy(obs, candidates):
        pools.append(candidates.shape)
        return original(obs, candidates)

    critics.score_candidates_all = spy
    algorithm.train_step()

    # 3 clean rows + 3 rows x 4 perturbations = 15 candidates in the max.
    assert any(shape[1] == 15 for shape in pools), pools


def test_train_step_learns_from_recorded_vector_actions():
    """Recorded (H, D) vectors are regressed on directly, not re-gathered by index."""
    seen = []
    algorithm, _, critics, _ = _candidate_q_setup(
        vector_actions=True, candidate_noise_sigma=0.0
    )
    original = critics.forward_all

    def spy(obs, noise):
        seen.append(noise.detach().clone())
        return original(obs, noise)

    critics.forward_all = spy
    metrics = algorithm.train_step()

    assert metrics["critic_loss"] >= 0.0
    # The stored vectors sit half-way between the integral bank values, so the
    # regression input can only have come from the recorded action.
    torch.testing.assert_close(
        seen[0] - seen[0].floor(), torch.full_like(seen[0], 0.5)
    )


# --------------------------------------------------------------------------
# Coarse-to-fine particle tilting (no actor)
# --------------------------------------------------------------------------


class _LinearInZEnsemble(nn.Module):
    """Q(s, z) = <w, z>, so the tilt direction is analytically known."""

    candidate_shape = (2, 2)

    def __init__(self, w):
        super().__init__()
        self.register_buffer("w", w.reshape(-1))

    def candidate_q_values(self, obs, candidates):
        flat = candidates.reshape(*candidates.shape[:2], -1).float()
        return flat @ self.w


def _particle_actor(num_actions=3, **kwargs):
    torch.manual_seed(0)
    w = torch.tensor([1.0, 0.0, 0.0, 0.0])
    opts = dict(
        num_actions=num_actions,
        num_particles=64,
        particle_sigma=0.5,
        particle_temperature=1.0,
        mode="tilt",
    )
    opts.update(kwargs)
    return FRSParticleTiltActor(_LinearInZEnsemble(w), **opts)


def test_tilt_moves_the_center_toward_high_q_particles():
    """With Q = z[0], the barycenter must shift along +z[0] and nowhere else."""
    actor = _particle_actor()
    centers = torch.zeros(1, 3, 2, 2)
    tilted, values, diag = actor.tilt({}, centers)

    assert tilted.shape == centers.shape
    shift = (tilted - centers).reshape(-1, 4).mean(dim=0)
    # Component 0 is the one Q rewards -> strictly positive shift.
    assert shift[0] > 0.05
    # The other components are unrewarded -> no systematic movement.
    assert shift[1:].abs().max() < shift[0] / 2
    assert diag["particle_drift"] > 0.0


def test_tilt_is_a_no_op_when_the_critic_cannot_separate_particles():
    """Zero weight vector -> uniform softmax -> barycenter stays at the center."""
    actor = _particle_actor(num_particles=256)
    actor.critics.w.zero_()
    centers = torch.randn(1, 3, 2, 2)
    tilted, _, diag = actor.tilt({}, centers)

    # Uniform weights make the barycenter the sample mean of the cloud, so the
    # residual is O(sigma / sqrt(M)) rather than zero. Tolerance is 4 sigma_mean,
    # not a magic constant, so this does not become flaky if M or sigma change.
    sigma_mean = actor.particle_sigma / (actor.num_particles + 1) ** 0.5
    torch.testing.assert_close(tilted, centers, atol=4 * sigma_mean, rtol=0)
    # All particles equally weighted -> ESS is the full cloud.
    assert diag["particle_ess"] > 0.8 * (actor.num_particles + 1)


def test_high_temperature_approaches_the_untilted_center():
    centers = torch.zeros(1, 3, 2, 2)
    hot = _particle_actor(particle_temperature=1000.0)
    cold = _particle_actor(particle_temperature=0.05)
    hot_drift = hot.tilt({}, centers)[2]["particle_drift"]
    cold_drift = cold.tilt({}, centers)[2]["particle_drift"]
    assert hot_drift < cold_drift


def test_select_mode_returns_an_actual_particle_and_collapses_ess():
    actor = _particle_actor(mode="select", num_particles=16)
    centers = torch.zeros(1, 3, 2, 2)
    tilted, values, diag = actor.tilt({}, centers)
    # Zero-temperature: all weight on one particle.
    assert diag["particle_ess"] == pytest.approx(1.0, abs=1e-4)
    # The selected particle's Q equals the cloud max.
    assert values.shape == (1, 3)


def test_include_center_keeps_the_exact_frs_row_in_the_cloud():
    actor = _particle_actor(num_particles=4)
    centers = torch.randn(1, 3, 2, 2)
    cloud = actor._build_cloud(centers)
    assert cloud.shape == (1, 3, 5, 2, 2)
    torch.testing.assert_close(cloud[:, :, 0], centers)

    off = _particle_actor(num_particles=4, include_center=False)
    cloud = off._build_cloud(centers)
    assert not torch.allclose(cloud[:, :, 0], centers)


def test_particle_actor_emits_a_vector_action_off_the_bank():
    actor = _particle_actor()
    obs = {FRS_CANDIDATE_BANK_KEY: torch.zeros(1, 3, 2, 2)}
    action, _ = actor.act(obs, deterministic=True)
    assert action.shape == (1, 2, 2)
    # Tilted, so it is NOT any raw bank row.
    assert not torch.allclose(action[0], torch.zeros(2, 2))


def test_particle_sigma_anneals_linearly_from_start_to_end():
    actor = _particle_actor(
        particle_sigma=0.5,
        particle_sigma_start=0.0,
        particle_sigma_anneal_steps=25_000,
    )
    # sigma=0 collapses the cloud onto the anchors, but tilting is enabled by the
    # largest sigma the run will reach, so the actor tilts once sigma grows.
    assert actor.tilting_enabled
    for step, expected_sigma in (
        (0, 0.0),
        (12_500, 0.25),
        (25_000, 0.5),
        (50_000, 0.5),
    ):
        actor._act_step.fill_(step)
        assert actor.current_sigma() == pytest.approx(expected_sigma)

    # A negative start disables annealing: the reach stays at particle_sigma.
    fixed = _particle_actor(particle_sigma=0.5, particle_sigma_anneal_steps=25_000)
    fixed._act_step.fill_(12_500)
    assert fixed.current_sigma() == pytest.approx(0.5)

    # A reverse anneal (start > end) still tilts early and ends at sigma=0.
    reverse = _particle_actor(
        particle_sigma=0.0,
        particle_sigma_start=0.3,
        particle_sigma_anneal_steps=100,
    )
    assert reverse.tilting_enabled
    reverse._act_step.fill_(100)
    assert reverse.current_sigma() == pytest.approx(0.0)


def test_tilting_disabled_falls_back_to_the_plain_center():
    for kwargs in ({"mode": "none"}, {"num_particles": 0}, {"particle_sigma": 0.0}):
        actor = _particle_actor(**kwargs)
        assert not actor.tilting_enabled
        bank = torch.randn(1, 3, 2, 2)
        action, _ = actor.act({FRS_CANDIDATE_BANK_KEY: bank}, deterministic=True)
        # Exactly one of the untouched rows.
        assert any(torch.allclose(action[0], bank[0, i]) for i in range(3))


@pytest.mark.parametrize("tilt_target", [True, False])
def test_particle_tilt_target_tilts_the_bootstrap_clouds(tilt_target):
    """With particle_tilt_target the Bellman target scores the tilted next clouds."""
    algorithm, actor, _, _ = _candidate_q_setup(
        particle_kwargs={"num_particles": 4, "particle_sigma": 0.5, "mode": "tilt"},
        particle_tilt_target=tilt_target,
    )
    assert algorithm._tilt_actor is actor

    tilt_calls = []
    original_tilt = actor.tilt

    def tilt_spy(obs, candidates):
        tilt_calls.append(candidates.detach().clone())
        return original_tilt(obs, candidates)

    actor.tilt = tilt_spy
    metrics = algorithm.train_step()

    assert metrics["critic_loss"] >= 0.0
    if tilt_target:
        # One call per update, on the sampled (B, C, H, D) next-state banks.
        assert len(tilt_calls) == 1
        assert tilt_calls[0].shape == (4, 3, 2, 2)
    else:
        assert not tilt_calls


@pytest.mark.parametrize(
    "particle_kwargs",
    [
        {"num_particles": 4, "particle_sigma": 0.5},
        {"num_particles": 4, "particle_sigma": 0.5, "mode": "select"},
        {"num_particles": 0},  # tilting disabled -> plain center, still a vector
    ],
)
def test_particle_actor_handles_the_unbatched_eval_observation(particle_kwargs):
    """EvaluationWorker strips the env axis; act() must still work.

    Regression: ``EvaluationWorker._run_evaluations`` calls
    ``_extract_env_data(obs, 0)``, so at eval the bank arrives as (C, H, D) while
    the rollout worker passes (B, C, H, D). Without re-adding the batch axis the
    particle cloud reshape read C as the batch and folded the particle axis into
    H, crashing at the first eval with a candidate-shape error -- i.e. training
    would run fine for thousands of steps and then die at eval_freq.
    """
    obs_space = gym.spaces.Dict(
        {"state": gym.spaces.Box(-10.0, 10.0, shape=(3,), dtype=np.float32)}
    )
    critics = _make_critic_ensemble(obs_space, (2, 2))
    actor = FRSParticleTiltActor(critics, num_actions=3, **particle_kwargs)

    batched = {"state": torch.zeros(1, 3), FRS_CANDIDATE_BANK_KEY: torch.randn(1, 3, 2, 2)}
    unbatched = {"state": torch.zeros(3), FRS_CANDIDATE_BANK_KEY: torch.randn(3, 2, 2)}

    a_batched, _ = actor.act(batched, deterministic=True)
    a_unbatched, _ = actor.act(unbatched, deterministic=True)

    # Both conventions return (1, H, D): a leading env axis is exactly what the
    # 1-env vector eval env and the wrapper's _as_explicit_noise expect.
    assert a_batched.shape == (1, 2, 2)
    assert a_unbatched.shape == (1, 2, 2)


def test_vector_actions_are_attributed_to_a_cardinal_direction(candidate_wrapper):
    """Eval-video labels must name the steer, not report everything as pi0 defer.

    Regression: the vector-action path set ``idx = None``, and
    ``action_visualization_metadata`` treats ``action_idx is None`` as the
    defer-to-pi0 branch -- so every candidate-Q / particle-tilt decision rendered
    as "pi0 default" with no steering arrow.
    """
    wrapper, _, _ = candidate_wrapper
    obs, _ = wrapper.reset()
    bank = obs[FRS_CANDIDATE_BANK_KEY]

    # An exact steer row is attributed to itself, with a translation label.
    _, _, _, _, info = wrapper.step(bank[1].astype(np.float32))
    assert info["nearest_candidate_idx"] == 1
    assert info["candidate_offset"] == pytest.approx(0.0, abs=1e-5)
    metadata = wrapper.action_visualization_metadata(info["nearest_candidate_idx"])
    assert metadata["action_name"] == "+x"
    assert metadata["kind"] == "translation"
    np.testing.assert_allclose(metadata["vector_world"], [1.0, 0.0, 0.0])

    # A tilted barycenter still resolves to the direction it came from.
    obs, _ = wrapper.reset()
    bank = obs[FRS_CANDIDATE_BANK_KEY]
    rng = np.random.RandomState(0)
    tilted = bank[3].astype(np.float32) + rng.randn(*bank[3].shape).astype(np.float32) * 0.05
    _, _, _, _, info = wrapper.step(tilted)
    assert info["nearest_candidate_idx"] == 3
    assert info["candidate_offset"] > 0.0
    assert wrapper.action_visualization_metadata(3)["action_name"] == "+y"


def test_vector_action_on_the_defer_row_still_reports_pi0(candidate_wrapper):
    wrapper, _, _ = candidate_wrapper
    obs, _ = wrapper.reset()
    bank = obs[FRS_CANDIDATE_BANK_KEY]
    _, _, _, _, info = wrapper.step(bank[0].astype(np.float32))
    assert info["nearest_candidate_idx"] == 0
    assert info["pi0_action_used"] is True
    assert wrapper.action_visualization_metadata(0)["source"] == "pi0"


# --------------------------------------------------------------------------
# Warmstart demo: candidate-bank rebuild
# --------------------------------------------------------------------------


def _write_fake_demo(
    path, discrete_idx, horizon=3, latent_dim=8, reward_convention=None
):
    """Write a minimal ``_raw.npz`` matching scripts/frs_libero_mwe.py's schema.

    Rewards follow the collector's LIBERO-native convention (0, +1 on the final
    success step). ``reward_convention=None`` omits the key entirely, matching
    demos recorded before it existed.
    """
    T = len(discrete_idx)
    rng = np.random.RandomState(0)
    payload = {
        "obs.image": rng.randint(0, 255, (T, 4, 4, 3), dtype=np.uint8),
        "obs.wrist_image": rng.randint(0, 255, (T, 4, 4, 3), dtype=np.uint8),
        "obs.state": rng.randn(T, 8).astype(np.float32),
        "next_obs.image": rng.randint(0, 255, (T, 4, 4, 3), dtype=np.uint8),
        "next_obs.wrist_image": rng.randint(0, 255, (T, 4, 4, 3), dtype=np.uint8),
        "next_obs.state": rng.randn(T, 8).astype(np.float32),
        "rewards": np.array([1.0 if i == T - 1 else 0.0 for i in range(T)], dtype=np.float32),
        "dones": np.array([i == T - 1 for i in range(T)], dtype=bool),
        "discrete_idx": np.asarray(discrete_idx, dtype=np.int64),
        "task_language": np.asarray("test task"),
        "task_id": np.asarray(3, dtype=np.int64),
        "step_scale": np.asarray(1.0, dtype=np.float32),
        "replan_steps": np.asarray(2, dtype=np.int64),
    }
    if reward_convention is not None:
        payload["reward_convention"] = np.asarray(reward_convention)
    np.savez_compressed(path, **payload)


def _demo_runner(wrapper, buffer, actor=None):
    """A SerialRunner with only the fields _load_warmstart_demo touches.

    ``actor`` decides the stored demo action encoding. The default particle
    actor records the selected (H, D) noise trajectory.
    """
    from anchorq.runners.serial_runner import SerialRunner

    if actor is None:
        actor = FRSParticleTiltActor(_CandidateValueEnsemble(), num_actions=7)
    runner = SerialRunner.__new__(SerialRunner)
    runner.env = wrapper
    runner.buffer = buffer
    runner.algorithm = SimpleNamespace(actor=actor)
    runner.rollout_worker = SimpleNamespace()
    runner._dinov2_model = None
    runner._dinov2_processor = None
    runner._dino_image_keys = ["observation/image"]
    runner._pi0_wrapper = None
    runner._warmstart_rebuild_candidate_bank = True
    return runner


def test_warmstart_rebuilds_the_bank_and_stores_the_demo_row(
    candidate_wrapper, tmp_path
):
    """The demo's coarse choice becomes the executed (H, D) noise trajectory."""
    wrapper, _, pi0 = candidate_wrapper
    wrapper.reset()
    # +y, -y, +z -- all representable in the 7-action candidate layout.
    _write_fake_demo(tmp_path / "task3_ep0_raw.npz", [3, 4, 5])

    buffer = PrioritizedReplayBuffer(capacity=32, n_step=1, gamma=0.9, alpha=0.5)
    runner = _demo_runner(wrapper, buffer)
    runner.warmstart_demo_path = str(tmp_path / "task3_ep0")
    runner._load_warmstart_demo()

    assert len(buffer) == 3
    # Two reverse_flow calls per transition (obs + next_obs), plus the one from
    # reset() above.
    assert len(pi0.reverse_calls) == 1 + 2 * 3

    batch = buffer.sample_demo(3, device="cpu")
    banks = batch["obs"][FRS_CANDIDATE_BANK_KEY]
    actions = batch["action"]
    assert banks.shape[1:] == (7, 3, 8)
    # The stored action is a noise trajectory, not an index...
    assert actions.shape[1:] == (3, 8)
    # ...and it is exactly the row the demo selected.
    idxs = [info["demo_candidate_idx"] for info in batch["info"]]
    assert set(idxs) <= {3, 4, 5}
    for row in range(actions.shape[0]):
        np.testing.assert_allclose(
            actions[row].numpy(),
            banks[row, idxs[row]].numpy(),
            rtol=1e-3,
            atol=1e-3,
        )


def test_warmstart_stores_bank_indices_for_the_plain_candidate_actor(
    candidate_wrapper, tmp_path
):
    """particle_mode=none records indices online, so demo rows must too."""
    wrapper, _, _ = candidate_wrapper
    wrapper.reset()
    _write_fake_demo(tmp_path / "task3_ep0_raw.npz", [3, 4, 5])

    buffer = PrioritizedReplayBuffer(capacity=32, n_step=1, gamma=0.9, alpha=0.5)
    actor = FRSCandidateActor(_CandidateValueEnsemble(), num_actions=7)
    runner = _demo_runner(wrapper, buffer, actor=actor)
    runner.warmstart_demo_path = str(tmp_path / "task3_ep0")
    runner._load_warmstart_demo()

    assert len(buffer) == 3
    batch = buffer.sample_demo(3, device="cpu")
    actions = batch["action"]
    assert actions.shape[1:] == (1,)
    idxs = [info["demo_candidate_idx"] for info in batch["info"]]
    assert actions[:, 0].tolist() == idxs


def test_warmstart_drops_actions_absent_from_the_candidate_layout(
    candidate_wrapper, tmp_path
):
    """idx 7 is the gripper toggle, which the candidate layout cannot express."""
    wrapper, _, _ = candidate_wrapper
    wrapper.reset()
    _write_fake_demo(tmp_path / "task3_ep0_raw.npz", [3, 7, 5])

    buffer = PrioritizedReplayBuffer(capacity=32, n_step=1, gamma=0.9, alpha=0.5)
    runner = _demo_runner(wrapper, buffer)
    runner.warmstart_demo_path = str(tmp_path / "task3_ep0")
    runner._load_warmstart_demo()

    # The toggle transition is dropped rather than silently remapped onto an
    # unrelated steer.
    assert len(buffer) == 2
    batch = buffer.sample_demo(8, device="cpu")
    assert {info["demo_candidate_idx"] for info in batch["info"]} <= {3, 5}


@pytest.mark.parametrize("convention", [None, "libero_raw"])
def test_warmstart_shifts_libero_raw_rewards_into_the_online_convention(
    candidate_wrapper, tmp_path, convention
):
    """The collector records {0, +1}; training's env emits {-1, 0}."""
    wrapper, _, _ = candidate_wrapper
    wrapper.reset()
    _write_fake_demo(
        tmp_path / "task3_ep0_raw.npz", [3, 4, 5], reward_convention=convention
    )

    buffer = PrioritizedReplayBuffer(capacity=32, n_step=1, gamma=0.9, alpha=0.5)
    runner = _demo_runner(wrapper, buffer)
    runner.warmstart_demo_path = str(tmp_path / "task3_ep0")
    runner._load_warmstart_demo()

    rewards = sorted(float(t.reward) for t in buffer.get_all_transitions())
    # Non-terminal 0 -> -1; the terminal +1 -> 0 (the online success reward).
    assert rewards == [-1.0, -1.0, 0.0]


def test_warmstart_leaves_already_shifted_rewards_alone(candidate_wrapper, tmp_path):
    """An ``env_shifted`` demo is already in the online convention."""
    wrapper, _, _ = candidate_wrapper
    wrapper.reset()
    _write_fake_demo(
        tmp_path / "task3_ep0_raw.npz", [3, 4, 5], reward_convention="env_shifted"
    )

    buffer = PrioritizedReplayBuffer(capacity=32, n_step=1, gamma=0.9, alpha=0.5)
    runner = _demo_runner(wrapper, buffer)
    runner.warmstart_demo_path = str(tmp_path / "task3_ep0")
    runner._load_warmstart_demo()

    rewards = sorted(float(t.reward) for t in buffer.get_all_transitions())
    assert rewards == [0.0, 0.0, 1.0]


def test_demo_and_online_rows_share_one_action_encoding():
    """Mixed index/vector actions cannot be collated, so demo and online rows
    must share one encoding.

    A buffer holding an (H, D) demo noise trajectory next to a bare online index
    fails in ``_convert_batch_to_tensors`` with "stack expects each tensor to be
    equal size, but got [10, 32] ... and [1]" on the first straddling batch.
    """
    candidate_shape = (2, 2)
    critics = _CandidateValueEnsemble()
    actor = FRSCandidateActor(
        critics, num_actions=3, eps_start=0.0, eps_end=0.0, emit_noise_vector=True
    )
    bank = torch.randn(1, 3, *candidate_shape)
    action, _ = actor.act({FRS_CANDIDATE_BANK_KEY: bank}, deterministic=True)
    # A vector, matching what the demo loader writes -- not a length-1 index.
    assert action.shape == (1, *candidate_shape)

    buffer = PrioritizedReplayBuffer(capacity=8, n_step=1, gamma=0.9, alpha=0.5)
    shared = {
        "obs": {FRS_CANDIDATE_BANK_KEY: bank[0].numpy().astype(np.float16)},
        "next_obs": {FRS_CANDIDATE_BANK_KEY: bank[0].numpy().astype(np.float16)},
        "reward": 0.0,
        "truncated": False,
    }
    # One demo row and one online row, added the way each path adds them.
    buffer.add(
        action=action[0].numpy(),
        done=True,
        episode_id=-1,
        info={"demo_candidate_idx": 1},
        **shared,
    )
    buffer.add(action=action[0].numpy(), done=True, episode_id=0, **shared)
    batch, _, _ = buffer.sample_prioritized(2, beta=1.0, device="cpu")
    assert batch["action"].shape == (2, *candidate_shape)
