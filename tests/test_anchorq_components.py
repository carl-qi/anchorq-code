"""Component tests for AnchorQ (code name FRS Candidate-Q).

Each test pins one mechanism of the method (paper Sec. 3 and App. B) to the
implementation in ``anchorq/algorithms/frs_candidate_q`` and
``anchorq/modules/frs_candidate_q``:

* random prior functions: Q_i = f_i + kappa * p_i with frozen priors p_i,
* adaptive tilt beta(s) = 1 / max(median sigma_Q, floor),
* adaptive reach sigma(s) = sigma_min + (sigma_max - sigma_min) * clip(u, 0, 1),
* particle tilting: softmax(beta * Q) weights per anchor cloud, barycenter
  execution, the temperature limits, greedy evaluation and exploration,
* the Bellman target: one random target-head subset per update, min or mean,
  the per-row n-step discount and terminal masking,
* the candidate bank: a pi0 sample plus six cardinal anchors, stored in float16,
* the epsilon-greedy schedule.

Objects are built through the public classes with tiny networks and fixed
seeds, so the module runs in a few seconds on CPU. Where the implementation
differs from the paper's text, the test pins the implementation and its
docstring says how it differs.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from anchorq.algorithms.frs_candidate_q import FRSCandidateQ, FRSCandidateQConfig
from anchorq.buffers.prioritized_replay_buffer import PrioritizedReplayBuffer
from anchorq.buffers.replay_buffer import ReplayBuffer
from anchorq.envs import discrete_action_wrapper
from anchorq.envs.discrete_action_wrapper import (
    FRS_CANDIDATE_BANK_KEY,
    DiscreteCardinalActionWrapper,
    num_discrete_actions_for,
)
from anchorq.modules.frs_candidate_q import (
    FRSCandidateActor,
    FRSCandidateCritic,
    FRSCandidateCriticEnsemble,
    FRSParticleTiltActor,
)

KEY = FRS_CANDIDATE_BANK_KEY
H, D = 2, 2  # latent noise trajectory (action_horizon, latent_dim); LIBERO uses (10, 32)
C = 3  # anchors per state in the small examples; LIBERO uses 7 (defer + 6 cardinals)
OBS_DIM = 3
M = 6  # particles per anchor, so a cloud has C * (M + 1) = 21 points (odd: unique median)


@pytest.fixture(autouse=True)
def _fixed_seed():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------


def _critic(hidden: int = 8) -> FRSCandidateCritic:
    space = gym.spaces.Dict({"state": gym.spaces.Box(-10.0, 10.0, shape=(OBS_DIM,), dtype=np.float32)})
    return FRSCandidateCritic(
        observation_space=space,
        candidate_shape=(H, D),
        obs_feature_dim=hidden,
        noise_feature_dim=hidden,
        hidden_dim=hidden,
        featurizer={"state": [hidden]},
    )


def _ensemble(num_critics=4, *, rpf=False, rpf_prior_scale=2.0):
    """Build a critic ensemble the way scripts/train.py does.

    Without ``rpf`` the heads share one trunk (``pooled_critic_features=True``,
    the DSRL layout). With ``rpf`` every head is independent and gets its own
    frozen prior, built before the heads. Returns ``(ensemble, heads, priors)``.
    """
    priors = [_critic() for _ in range(num_critics)] if rpf else None
    heads = [_critic() for _ in range(num_critics)]
    ensemble = FRSCandidateCriticEnsemble(
        heads,
        reduction="mean",
        pooled_critic_features=not rpf,
        prior_critics=priors,
        rpf_prior_scale=rpf_prior_scale,
    )
    return ensemble, heads, priors


def _states(batch):
    return {"state": torch.randn(batch, OBS_DIM)}


def _anchors(batch, num_anchors=C):
    return torch.randn(batch, num_anchors, H, D)


def _tilt_actor(critics, **overrides):
    """Barycentric particle tilting (``particle_mode=tilt``), greedy by default."""
    kwargs = dict(
        num_actions=C,
        eps_start=0.0,
        eps_end=0.0,
        num_particles=M,
        particle_sigma=0.3,
        particle_temperature=0.5,  # fixed beta = 1 / T = 2
        mode="tilt",
        include_center=True,
    )
    kwargs.update(overrides)
    return FRSParticleTiltActor(critics, **kwargs)


class _ScoreSpy:
    """Record (and optionally rewrite) every ``score_candidates_all`` call.

    The particle actor scores its clouds only through this public ensemble
    method (directly, or through ``candidate_q_values``), so the spy sees the
    exact cloud and per-head values behind each decision. ``rewrite`` maps the
    ``(E, B, N)`` head values to new ones, which lets a test dial the head
    disagreement sigma_Q without touching network weights.
    """

    def __init__(self, ensemble, rewrite=None):
        self.calls = []
        self.rewrite = rewrite
        self._score = ensemble.score_candidates_all
        ensemble.score_candidates_all = self

    def __call__(self, obs, candidates):
        values = self._score(obs, candidates)
        if self.rewrite is not None:
            values = self.rewrite(values)
        self.calls.append((candidates.detach().clone(), values.detach().clone()))
        return values

    def cloud(self, index=-1, num_anchors=C):
        """The ``index``-th scored set as ``(B, C, M+1, H, D)`` and ``(E, B, C, M+1)``."""
        candidates, values = self.calls[index]
        batch = candidates.shape[0]
        return (
            candidates.view(batch, num_anchors, -1, H, D),
            values.view(values.shape[0], batch, num_anchors, -1),
        )


def _reference_tilt(cloud, head_values, beta):
    """Value tilting as written in paper Sec. 3.2, from recorded inputs.

    ``w_c = softmax_k(beta * Qbar(s, z_ck))`` within each anchor's cloud and
    ``z~_c = sum_k w_ck z_ck``. Also returns the direction score the code ranks
    anchors by, ``sum_k w_ck Qbar(s, z_ck)``. ``beta`` is a float or a ``(B,)``
    tensor.
    """
    q = head_values.mean(dim=0)  # ensemble mean, (B, C, M+1)
    beta = torch.as_tensor(beta, dtype=q.dtype).reshape(-1, 1, 1)
    weights = torch.softmax(beta * q, dim=-1)
    barycenters = (weights[..., None, None] * cloud).sum(dim=2)
    return barycenters, (weights * q).sum(dim=-1), weights


def _transition(
    state, bank, action, reward, next_state, next_bank, *, done=False, truncated=False, episode_id=0, step=0
):
    return dict(
        obs={"state": np.asarray(state, np.float32), KEY: np.asarray(bank, np.float16)},
        action=np.asarray(action),
        reward=float(reward),
        next_obs={
            "state": np.asarray(next_state, np.float32),
            KEY: np.asarray(next_bank, np.float16),
        },
        done=done,
        truncated=truncated,
        episode_id=episode_id,
        step_in_episode=step,
    )


def _random_transitions(count, *, reward=None, done=False, seed=0):
    """``count`` one-step transitions with random states, float16 banks and actions.

    With ``done`` every transition is its own terminated episode (target = r).
    """
    rng = np.random.RandomState(seed)
    out = []
    for t in range(count):
        out.append(
            _transition(
                state=rng.uniform(-1.0, 1.0, OBS_DIM),
                bank=rng.randn(C, H, D),
                action=[rng.randint(C)],
                reward=rng.uniform(-1.0, 0.0) if reward is None else reward,
                next_state=rng.uniform(-1.0, 1.0, OBS_DIM),
                next_bank=rng.randn(C, H, D),
                done=done,
                episode_id=t if done else 0,
                step=0 if done else t,
            )
        )
    return out


def _algorithm(critics, actor, transitions, *, n_step=1, gamma=0.9, prior_alpha=0.5, **config):
    """FRSCandidateQ with a PrioritizedReplayBuffer already holding ``transitions``."""
    buffer = PrioritizedReplayBuffer(capacity=64, n_step=n_step, gamma=gamma, alpha=prior_alpha)
    for transition in transitions:
        buffer.add(**transition)
    settings = dict(
        actor=actor,
        critics=critics,
        buffer=buffer,
        num_critics=critics.num_critics,
        n_critics_to_sample=2,
        batch_size=8,
        learning_starts=0,
        n_step=n_step,
        gamma=gamma,
        prior_alpha=prior_alpha,
        candidate_noise_sigma=0.0,  # the paper's runs regress on the executed latent itself
        prior_beta_anneal_steps=10,
    )
    settings.update(config)
    return FRSCandidateQ(FRSCandidateQConfig(**settings)), buffer


class _TargetProbe:
    """Expose the per-row Bellman targets of ``train_step``.

    The online heads are pinned to Q = 0 and the target heads to one constant
    per head, so |TD| = |y| for every head and the priorities that
    ``train_step`` hands back to the replay buffer are exactly |y| for the
    sampled rows. Each sampled batch is recorded as well.
    """

    def __init__(self, algorithm, buffer, head_values):
        self.head_values = torch.as_tensor(head_values, dtype=torch.float32)
        self.batches = []
        self.targets = []
        sample, update = buffer.sample_prioritized, buffer.update_priorities
        online = algorithm.critics.forward_all

        def sample_spy(*args, **kwargs):
            out = sample(*args, **kwargs)
            self.batches.append(out)
            return out

        def update_spy(indices, priorities):
            self.targets.append(np.asarray(priorities, dtype=np.float64).copy())
            return update(indices, priorities)

        def target_spy(obs, noise):
            return self.head_values[:, None].expand(-1, noise.shape[0]).clone()

        buffer.sample_prioritized = sample_spy
        buffer.update_priorities = update_spy
        # Multiply by zero rather than returning zeros: the loss still needs a graph.
        algorithm.critics.forward_all = lambda obs, noise: online(obs, noise) * 0.0
        algorithm.target_critics.forward_all = target_spy


# --------------------------------------------------------------------------
# Random prior functions (App. B.2)
# --------------------------------------------------------------------------


def test_rpf_head_is_trainable_part_plus_scaled_frozen_prior():
    """Q_i(s, z) = f_i(s, z) + kappa * p_i(s, z), and only f_i receives gradients."""
    ensemble, heads, priors = _ensemble(3, rpf=True, rpf_prior_scale=2.0)
    obs, noise, bank = _states(4), torch.randn(4, H, D), _anchors(4)

    q = ensemble.forward_all(obs, noise)
    q_bank = ensemble.score_candidates_all(obs, bank)
    assert q.shape == (3, 4) and q_bank.shape == (3, 4, C)
    with torch.no_grad():
        for i in range(3):
            torch.testing.assert_close(q[i], heads[i](obs, noise) + 2.0 * priors[i](obs, noise))
            torch.testing.assert_close(
                q_bank[i],
                heads[i].score_candidates(obs, bank) + 2.0 * priors[i].score_candidates(obs, bank),
            )

    assert all(not p.requires_grad for prior in priors for p in prior.parameters())
    assert all(p.requires_grad for head in heads for p in head.parameters())
    (q.sum() + q_bank.sum()).backward()
    assert all(p.grad is None for prior in priors for p in prior.parameters())
    assert all(p.grad is not None for head in heads for p in head.parameters())


def test_rpf_requires_independent_heads_and_one_prior_per_head():
    """A shared trunk cannot offset per-head priors, so RPF needs pooled_critic_features=false."""
    with pytest.raises(ValueError, match="pooled_critic_features"):
        FRSCandidateCriticEnsemble(
            [_critic(), _critic()],
            pooled_critic_features=True,
            prior_critics=[_critic(), _critic()],
            rpf_prior_scale=2.0,
        )
    with pytest.raises(ValueError, match="prior"):
        FRSCandidateCriticEnsemble(
            [_critic(), _critic()],
            pooled_critic_features=False,
            prior_critics=[_critic()],
            rpf_prior_scale=2.0,
        )


def test_rpf_priors_are_not_optimized_and_survive_polyak_updates():
    """The optimizer holds exactly the trainable heads; the priors never move.

    The target ensemble starts as an exact copy of the online one (priors
    included) and every update is the Polyak step
    target <- (1 - tau) * target + tau * online (Algorithm 2, line 40).
    """
    ensemble, heads, priors = _ensemble(4, rpf=True)
    actor = FRSCandidateActor(ensemble, num_actions=C, eps_start=0.0, eps_end=0.0)
    algorithm, _ = _algorithm(
        ensemble,
        actor,
        _random_transitions(16),
        tau=0.25,
        learning_rate=1e-2,
        random_prior_functions=True,
        pooled_critic_features=False,
    )

    optimized = {id(p) for group in algorithm.optimizer.param_groups for p in group["params"]}
    assert optimized == {id(p) for head in heads for p in head.parameters()}
    assert not optimized & {id(p) for prior in priors for p in prior.parameters()}

    for online, target in zip(ensemble.parameters(), algorithm.target_critics.parameters(), strict=True):
        assert torch.equal(online, target)
    priors_before = [p.detach().clone() for prior in priors for p in prior.parameters()]
    heads_before = [p.detach().clone() for head in heads for p in head.parameters()]

    for _ in range(5):
        target_before = [p.detach().clone() for p in algorithm.target_critics.parameters()]
        assert algorithm.train_step()
        for old, new, online in zip(
            target_before, algorithm.target_critics.parameters(), ensemble.parameters(), strict=True
        ):
            torch.testing.assert_close(new, 0.75 * old + 0.25 * online)

    priors_after = [p for prior in priors for p in prior.parameters()]
    assert all(torch.equal(a, b) for a, b in zip(priors_before, priors_after, strict=True))
    heads_after = [p for head in heads for p in head.parameters()]
    assert any(not torch.equal(a, b) for a, b in zip(heads_before, heads_after, strict=True))


def test_rpf_heads_agree_on_the_data_and_stay_apart_off_it():
    """sigma_Q = Std_i Q_i is > 0 at init; fitting shrinks it on the data only.

    On the training points the trainable parts f_i learn to cancel their
    different priors (so f_i disagree while Q_i agree); away from the data
    nothing cancels the priors and the heads stay apart. This is what makes
    sigma_Q a persistent epistemic signal for the adaptive tilt and reach.
    """
    ensemble, heads, _ = _ensemble(10, rpf=True, rpf_prior_scale=2.0)  # the paper's 10 heads
    actor = FRSCandidateActor(ensemble, num_actions=C, eps_start=0.0, eps_end=0.0)
    # Every transition terminates, so the target is the reward: plain regression.
    data = _random_transitions(16, done=True)
    algorithm, _ = _algorithm(
        ensemble,
        actor,
        data,
        batch_size=16,
        learning_rate=2e-2,
        random_prior_functions=True,
        pooled_critic_features=False,
    )

    on_obs = {"state": torch.from_numpy(np.stack([t["obs"]["state"] for t in data]))}
    on_noise = torch.from_numpy(np.stack([t["obs"][KEY][t["action"][0]] for t in data]).astype(np.float32))
    # 64 states never visited (|coordinate| in [3, 6]; the data lies in [-1, 1])
    # and latents far from every anchor.
    sign = torch.where(torch.rand(64, OBS_DIM) < 0.5, -1.0, 1.0)
    off_obs = {"state": sign * 3.0 * (1.0 + torch.rand(64, OBS_DIM))}
    off_noise = 3.0 * torch.randn(64, H, D)

    def sigma_q(obs, noise):
        with torch.no_grad():
            return ensemble.forward_all(obs, noise).std(dim=0)

    on_init, off_init = sigma_q(on_obs, on_noise), sigma_q(off_obs, off_noise)
    assert on_init.min() > 0.0 and off_init.min() > 0.0

    for _ in range(80):
        algorithm.train_step()

    on_fit, off_fit = sigma_q(on_obs, on_noise), sigma_q(off_obs, off_noise)
    with torch.no_grad():
        trainable_on = torch.stack([head(on_obs, on_noise) for head in heads]).std(dim=0)
    # Margins hold for every seed tried (0-59), not just this one.
    assert on_fit.mean() < 0.6 * on_init.mean()  # the heads agree where there is data
    assert off_fit.mean() > 3.0 * on_fit.mean()  # but not where there is none
    assert trainable_on.mean() > 1.5 * on_fit.mean()  # because the f_i offset their priors


# --------------------------------------------------------------------------
# Adaptive tilting intensity beta(s) (App. B.1)
# --------------------------------------------------------------------------


def test_adaptive_beta_is_one_over_the_states_median_sigma_q():
    """beta(s) = 1 / max(median sigma_Q, floor), one value per state.

    The median runs over the state's whole C x (M+1) particle set, so all
    anchors of a state share one beta. The paper's text (App. B.1 and
    Algorithm 3) takes the median over each anchor's own cloud instead; the
    last assertions show the two differ on this input.
    """
    ensemble, _, _ = _ensemble(5, rpf=True)

    def rewrite(values):
        # More head disagreement for state 1 (x4) and for anchor 2 (x3),
        # leaving the ensemble mean unchanged.
        mean = values.mean(dim=0, keepdim=True)
        scale = torch.ones_like(mean)
        scale[:, 1] *= 4.0
        scale[:, :, 2 * (M + 1) :] *= 3.0
        return mean + (values - mean) * scale

    spy = _ScoreSpy(ensemble, rewrite)
    actor = _tilt_actor(ensemble, adaptive_beta_from_sigma_q=True, adaptive_beta_sigma_floor=1e-6)
    tilted, values, diag = actor.tilt(_states(2), _anchors(2))

    assert all(torch.equal(candidates, spy.calls[0][0]) for candidates, _ in spy.calls)
    cloud, head_values = spy.cloud(0)
    sigma = head_values.std(dim=0)  # (B, C, M+1)
    median = sigma.flatten(start_dim=1).median(dim=1).values  # (B,)
    beta = 1.0 / median.clamp_min(1e-6)
    expected_tilted, expected_values, _ = _reference_tilt(cloud, head_values, beta)
    torch.testing.assert_close(tilted, expected_tilted)
    torch.testing.assert_close(values, expected_values)
    assert diag["sigma_q_median"] == pytest.approx(median.mean().item(), rel=1e-5)
    assert diag["beta_eff"] == pytest.approx(beta.mean().item(), rel=1e-5)
    assert beta[1] < beta[0]  # the more uncertain state tilts more softly

    per_anchor_beta = 1.0 / sigma.median(dim=-1).values  # (B, C): the paper's text
    q = head_values.mean(dim=0)
    per_anchor_weights = torch.softmax(per_anchor_beta[..., None] * q, dim=-1)
    per_anchor_tilted = (per_anchor_weights[..., None, None] * cloud).sum(dim=2)
    assert not torch.allclose(tilted, per_anchor_tilted, atol=1e-4)


def test_adaptive_beta_floor_bounds_the_tilt_when_the_heads_agree():
    """With sigma_Q = 0 the tilt uses beta = 1 / adaptive_beta_sigma_floor."""
    ensemble, _, _ = _ensemble(4, rpf=True)
    spy = _ScoreSpy(ensemble, rewrite=lambda v: v.mean(dim=0, keepdim=True).expand_as(v).clone())
    actor = _tilt_actor(ensemble, adaptive_beta_from_sigma_q=True, adaptive_beta_sigma_floor=0.25)
    tilted, values, diag = actor.tilt(_states(2), _anchors(2))

    cloud, head_values = spy.cloud(0)
    expected_tilted, expected_values, _ = _reference_tilt(cloud, head_values, 4.0)
    torch.testing.assert_close(tilted, expected_tilted)
    torch.testing.assert_close(values, expected_values)
    assert diag["sigma_q_median"] == 0.0
    assert diag["beta_eff"] == pytest.approx(4.0)


def test_adaptive_beta_makes_the_tilt_invariant_to_the_scale_of_q():
    """Scale-free weights (Theorem 9b): Q -> 10 Q leaves the adaptive tilt unchanged.

    Both the value gaps and sigma_Q grow tenfold, so beta shrinks tenfold. A
    fixed beta tilts harder instead.
    """
    ensemble, _, _ = _ensemble(4, rpf=True)
    spy = _ScoreSpy(ensemble)
    obs, anchors = _states(2), _anchors(2)

    def tilt_at_scale(actor, scale):
        spy.rewrite = lambda values: values * scale
        torch.manual_seed(1)  # same particle cloud for every call
        return actor.tilt(obs, anchors)

    adaptive = _tilt_actor(ensemble, adaptive_beta_from_sigma_q=True, adaptive_beta_sigma_floor=1e-6)
    tilted_1, values_1, diag_1 = tilt_at_scale(adaptive, 1.0)
    tilted_10, values_10, diag_10 = tilt_at_scale(adaptive, 10.0)
    torch.testing.assert_close(tilted_10, tilted_1)
    torch.testing.assert_close(values_10, 10.0 * values_1)
    assert diag_10["beta_eff"] == pytest.approx(diag_1["beta_eff"] / 10.0, rel=1e-5)

    fixed = _tilt_actor(ensemble)
    fixed_1, _, _ = tilt_at_scale(fixed, 1.0)
    fixed_10, _, _ = tilt_at_scale(fixed, 10.0)
    assert not torch.allclose(fixed_10, fixed_1, atol=1e-3)


# --------------------------------------------------------------------------
# Adaptive particle reach sigma(s) (Algorithm 4)
# --------------------------------------------------------------------------


def test_adaptive_sigma_probes_at_sigma_max_and_maps_median_sigma_q_to_the_reach():
    """sigma(s) = sigma_min + (sigma_max - sigma_min) * clip(median probe sigma_Q, 0, 1).

    A probe cloud at sigma_max (anchors included) only sets the reach; a fresh
    cloud is then drawn at sigma(s) and its barycenter is executed. The clip
    is fixed (no running normalization), so sigma(s) depends on the current
    state alone.
    """
    ensemble, _, _ = _ensemble(4, rpf=True)
    target = torch.tensor([0.4, 2.0, 0.0])  # forced per-state median sigma_Q

    def rewrite(values):
        mean = values.mean(dim=0, keepdim=True)
        median = values.std(dim=0).median(dim=-1).values  # (B,)
        return mean + (values - mean) * (target / median).view(1, -1, 1)

    spy = _ScoreSpy(ensemble, rewrite)
    actor = _tilt_actor(
        ensemble,
        num_particles=200,
        particle_sigma=0.5,  # with adaptive reach this only switches tilting on
        adaptive_sigma_from_sigma_q=True,
        sigma_min=0.05,
        sigma_max=0.3,
    )
    anchors = _anchors(3)
    obs = {**_states(3), KEY: anchors}
    action, _ = actor.act(obs, deterministic=True)

    assert len(spy.calls) == 2  # the probe, then the cloud the action comes from
    probe, _ = spy.cloud(0)
    cloud, head_values = spy.cloud(1)

    def reach(particles):
        assert torch.equal(particles[:, :, 0], anchors)  # particle 0 is the anchor
        return (particles[:, :, 1:] - anchors[:, :, None]).flatten(start_dim=1).std(dim=1)

    torch.testing.assert_close(reach(probe), torch.full((3,), 0.3), rtol=0.1, atol=0.0)
    expected_sigma = 0.05 + (0.3 - 0.05) * target.clamp(0.0, 1.0)  # [0.15, 0.30, 0.05]
    torch.testing.assert_close(reach(cloud), expected_sigma, rtol=0.1, atol=0.0)
    diag = actor.last_diagnostics()
    assert diag["sigma_state_mean"] == pytest.approx(expected_sigma.mean().item(), rel=1e-5)

    barycenters, scores, _ = _reference_tilt(cloud, head_values, 1.0 / 0.5)
    torch.testing.assert_close(action, barycenters[torch.arange(3), scores.argmax(dim=-1)])

    # No memory: a very uncertain decision does not change the next one's reach.
    for forced, expected in ((torch.full((3,), 50.0), 0.3), (torch.tensor([0.4, 2.0, 0.0]), None)):
        target.copy_(forced)
        actor.act(obs, deterministic=True)
        mean_sigma = expected if expected is not None else expected_sigma.mean().item()
        assert actor.last_diagnostics()["sigma_state_mean"] == pytest.approx(mean_sigma, rel=1e-5)


# --------------------------------------------------------------------------
# Particle tilting and action selection (Sec. 3.2-3.3)
# --------------------------------------------------------------------------


def test_tilt_executes_the_weighted_barycenter_of_the_best_direction():
    """z~_c = sum_k softmax(beta Qbar)_k z_ck per anchor; the greedy z~_c is executed.

    Directions are ranked by the cloud's soft value sum_k w_ck Qbar(s, z_ck).
    The paper (Sec. 3.3, Algorithm 2 lines 12 and 34) ranks them by the
    critic at the barycenter, Qbar(s, z~_c), instead.
    """
    ensemble, _, _ = _ensemble(4)
    spy = _ScoreSpy(ensemble)
    actor = _tilt_actor(ensemble, particle_temperature=0.5)
    anchors = _anchors(2)
    action, _ = actor.act({**_states(2), KEY: anchors}, deterministic=True)

    assert len(spy.calls) == 1  # one critic call scores all C * (M+1) particles
    cloud, head_values = spy.cloud(0)
    assert cloud.shape == (2, C, M + 1, H, D)
    barycenters, scores, weights = _reference_tilt(cloud, head_values, 2.0)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2, C))
    assert action.shape == (2, H, D) and action.dtype == torch.float32
    torch.testing.assert_close(action, barycenters[torch.arange(2), scores.argmax(dim=-1)])
    # The barycenter is a new latent, not one of the scored particles.
    assert (cloud.flatten(1, 2) - action[:, None]).flatten(2).norm(dim=-1).min() > 1e-3


@pytest.mark.parametrize("include_center", [True, False])
def test_each_cloud_keeps_its_anchor_as_particle_zero(include_center):
    """z_c0 = z_c exactly (particle_include_center); all other particles are perturbed."""
    ensemble, _, _ = _ensemble(4)
    spy = _ScoreSpy(ensemble)
    actor = _tilt_actor(ensemble, include_center=include_center)
    anchors = _anchors(2)
    actor.act({**_states(2), KEY: anchors}, deterministic=True)

    cloud, _ = spy.cloud(0)
    offsets = (cloud - anchors[:, :, None]).flatten(start_dim=3).norm(dim=-1)  # (B, C, M+1)
    assert torch.all(offsets[:, :, 1:] > 0)
    if include_center:
        assert torch.all(offsets[:, :, 0] == 0)
    else:
        assert torch.all(offsets[:, :, 0] > 0)


def test_temperature_limits_of_the_tilt():
    """beta -> inf picks each cloud's best particle (= select mode); beta -> 0 averages it.

    The beta -> inf limit needs a unique best particle, which a tiny ReLU critic
    does not guarantee (flat regions give ties), so the spy keeps each state's
    ordering of the particle values but spaces them at least 0.01 apart.
    """
    ensemble, _, _ = _ensemble(4)

    def separate(values):
        ranks = values.mean(dim=0).argsort(dim=-1).argsort(dim=-1)  # (B, N), ties broken
        return values + 0.01 * ranks.to(values.dtype)

    spy = _ScoreSpy(ensemble, rewrite=separate)
    obs, anchors = _states(2), _anchors(2)

    def tilt(**overrides):
        torch.manual_seed(5)  # same cloud for every variant
        result = _tilt_actor(ensemble, **overrides).tilt(obs, anchors)
        return result, spy.cloud(-1)

    (cold, cold_values, _), (cloud, head_values) = tilt(particle_temperature=1e-6)
    q = head_values.mean(dim=0)
    best = q.argmax(dim=-1)  # (B, C)
    best_particle = cloud.gather(2, best[..., None, None, None].expand(2, C, 1, H, D)).squeeze(2)
    torch.testing.assert_close(cold, best_particle)
    torch.testing.assert_close(cold_values, q.max(dim=-1).values)

    (selected, selected_values, selected_diag), (select_cloud, _) = tilt(mode="select")
    assert torch.equal(select_cloud, cloud)
    torch.testing.assert_close(selected, cold)
    torch.testing.assert_close(selected_values, cold_values)
    assert selected_diag["particle_ess"] == pytest.approx(1.0)

    (hot, _, hot_diag), (hot_cloud, _) = tilt(particle_temperature=1e6)
    torch.testing.assert_close(hot, hot_cloud.mean(dim=2))
    assert hot_diag["particle_ess"] == pytest.approx(M + 1, rel=1e-4)


def test_deterministic_evaluation_is_greedy_and_redraws_the_particles():
    """Evaluation uses the same refinement with greedy selection (Sec. 3.3).

    ``deterministic=True`` never explores, even at epsilon = 1, and does not
    advance the exploration schedule. Each call still draws a fresh cloud, so
    the executed latent is reproducible only under a fixed torch seed.
    """
    ensemble, _, _ = _ensemble(4)
    spy = _ScoreSpy(ensemble)
    actor = _tilt_actor(ensemble, eps_start=1.0, eps_end=0.0, eps_decay_steps=3)
    obs = {**_states(4), KEY: _anchors(4)}

    actions = []
    for seed in (0, 0, 1, 2):
        torch.manual_seed(seed)
        action, _ = actor.act(obs, deterministic=True)
        cloud, head_values = spy.cloud(-1)
        barycenters, scores, _ = _reference_tilt(cloud, head_values, 2.0)
        torch.testing.assert_close(action, barycenters[torch.arange(4), scores.argmax(dim=-1)])
        actions.append(action)

    assert actor.current_epsilon() == 1.0
    assert torch.equal(actions[0], actions[1])
    assert not torch.allclose(actions[0], actions[2])


def test_exploration_picks_a_uniform_direction_and_executes_its_barycenter():
    """With probability epsilon, c ~ Unif(C); the executed latent is still z~_c."""
    ensemble, _, _ = _ensemble(4)
    spy = _ScoreSpy(ensemble)
    batch = 600
    obs = {**_states(batch), KEY: _anchors(batch)}

    def executed_directions(actor):
        action, _ = actor.act(obs)
        cloud, head_values = spy.cloud(-1)
        barycenters, scores, _ = _reference_tilt(cloud, head_values, 2.0)
        distance = (barycenters - action[:, None]).flatten(start_dim=2).norm(dim=-1)  # (B, C)
        assert torch.all(distance.min(dim=-1).values < 1e-5)  # always some z~_c
        return distance.argmin(dim=-1), scores.argmax(dim=-1)

    chosen, greedy = executed_directions(_tilt_actor(ensemble, eps_start=1.0, eps_end=1.0))
    frequency = torch.bincount(chosen, minlength=C).float() / batch
    assert torch.all((frequency - 1.0 / C).abs() < 0.08)

    chosen, greedy = executed_directions(_tilt_actor(ensemble, eps_start=0.0, eps_end=0.0))
    assert torch.equal(chosen, greedy)


# --------------------------------------------------------------------------
# Epsilon-greedy schedule
# --------------------------------------------------------------------------


@pytest.mark.parametrize("actor_cls", [FRSCandidateActor, FRSParticleTiltActor])
def test_epsilon_decays_linearly_over_exploring_decisions(actor_cls):
    """eps_t = eps_start + min(1, t / eps_decay_steps) * (eps_end - eps_start).

    t counts stochastic act() calls only, once per call whatever the batch
    size (the paper's LIBERO runs use one env, so one call is one decision).
    The counter is module state, so a restored actor resumes the schedule.
    """
    ensemble, _, _ = _ensemble(2)

    def make():
        return actor_cls(ensemble, num_actions=C, eps_start=1.0, eps_end=0.05, eps_decay_steps=20)

    actor = make()
    obs = {**_states(4), KEY: _anchors(4)}
    for t in range(25):
        expected = 1.0 + min(1.0, t / 20) * (0.05 - 1.0)
        assert actor.current_epsilon() == pytest.approx(expected)
        actor.act(obs, deterministic=True)
        assert actor.current_epsilon() == pytest.approx(expected)
        actor.act(obs)

    restored = make()
    assert restored.current_epsilon() == pytest.approx(1.0)
    restored.load_state_dict(actor.state_dict())
    assert restored.current_epsilon() == pytest.approx(0.05)


def test_epsilon_greedy_takes_a_random_anchor_with_probability_epsilon():
    """A uniform draw can hit the greedy anchor, so P(non-greedy) = eps * (C - 1) / C."""
    ensemble, _, _ = _ensemble(2)
    actor = FRSCandidateActor(ensemble, num_actions=C, eps_start=0.5, eps_end=0.5)
    batch = 3000
    bank = _anchors(batch)
    obs = {**_states(batch), KEY: bank}
    greedy = ensemble.candidate_q_values(obs, bank).argmax(dim=-1)

    actions, _ = actor.act(obs)
    assert actions.shape == (batch, 1)
    non_greedy = (actions.view(-1) != greedy).float().mean().item()
    assert non_greedy == pytest.approx(0.5 * (C - 1) / C, abs=0.04)
    greedy_actions, _ = actor.act(obs, deterministic=True)
    assert torch.equal(greedy_actions.view(-1), greedy)


# --------------------------------------------------------------------------
# Bellman target (Algorithm 2, lines 20-39)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("reduction", ["mean", "min"])
def test_target_reduces_one_random_two_of_ten_head_subset_per_update(reduction):
    """y = r + gamma * reduce_{i in I} Qtarget_i, with |I| = 2 of 10 heads.

    One subset I is drawn per update and shared by the whole batch; it changes
    between updates. The paper's text uses the min (REDQ); its LIBERO runs set
    target_critic_reduction=mean. The loss is the importance-weighted squared
    TD error with a factor 1/2.
    """
    ensemble, _, _ = _ensemble(10)
    actor = FRSCandidateActor(ensemble, num_actions=C, eps_start=0.0, eps_end=0.0)
    algorithm, buffer = _algorithm(
        ensemble,
        actor,
        _random_transitions(16, reward=0.0),  # more rows than the batch: unequal priorities
        n_critics_to_sample=2,
        target_critic_reduction=reduction,
    )
    head_values = 2.0 ** torch.arange(10)  # every pair has a distinct mean
    probe = _TargetProbe(algorithm, buffer, head_values)

    subsets = []
    for _ in range(60):
        metrics = algorithm.train_step()
        _, _, is_weights = probe.batches[-1]
        y = probe.targets[-1]
        assert metrics["critic_loss"] == pytest.approx(float(np.mean(0.5 * is_weights * y**2)), rel=1e-5)
        next_q = y / 0.9  # r = 0, non-terminal one-step rows
        assert np.allclose(next_q, next_q[0], rtol=1e-6)  # one subset for the whole batch
        if reduction == "mean":
            code = int(round(2.0 * next_q[0]))  # 2^a + 2^b
            assert 2.0 * next_q[0] == pytest.approx(code, abs=1e-3)
            heads = tuple(i for i in range(10) if code >> i & 1)
            assert len(heads) == 2
            subsets.append(heads)
        else:
            head = int(round(np.log2(next_q[0])))
            assert next_q[0] == pytest.approx(2.0**head, rel=1e-5)
            assert head < 9  # the largest head is never the min of a pair
            subsets.append((head,))

    assert len(set(subsets)) >= 5
    if reduction == "mean":
        assert {i for pair in subsets for i in pair} == set(range(10))
    # The loss checks above are only informative if the IS weights vary.
    assert any(not np.allclose(weights, weights[0]) for _, _, weights in probe.batches)


def test_target_uses_each_rows_n_step_discount_and_masks_true_terminals():
    """y = sum_{k<h} gamma^k r_{t+k} + gamma^h (1 - d) V(s_{t+h}), h = min(n, T - t).

    Windows that end in a true terminal do not bootstrap; a time-limit
    truncation does, with the shorter horizon of its final windows.
    """
    gamma, n, value = 0.9, 3, 2.5
    ensemble, _, _ = _ensemble(4)
    actor = FRSCandidateActor(ensemble, num_actions=C, eps_start=0.0, eps_end=0.0)
    lengths = {0: 5, 1: 4}  # episode 0 terminates, episode 1 hits the time limit
    rewards = {ep: [0.1 * (t + 1) + 0.5 * ep for t in range(T)] for ep, T in lengths.items()}
    bank = np.zeros((C, H, D))
    transitions = [
        _transition(
            state=[ep, t, 0.0],
            bank=bank,
            action=[t % C],
            reward=rewards[ep][t],
            next_state=[ep, t + 1, 0.0],
            next_bank=bank,
            done=ep == 0 and t == T - 1,
            truncated=ep == 1 and t == T - 1,
            episode_id=ep,
            step=t,
        )
        for ep, T in lengths.items()
        for t in range(T)
    ]
    # alpha = 0 makes the priorities uniform, so a batch of 9 holds every row once.
    algorithm, buffer = _algorithm(
        ensemble,
        actor,
        transitions,
        n_step=n,
        gamma=gamma,
        prior_alpha=0.0,
        batch_size=9,
        n_critics_to_sample=4,  # all heads: V = mean(1, 2, 3, 4) = 2.5
        target_critic_reduction="mean",
    )
    assert len(buffer) == 9
    probe = _TargetProbe(algorithm, buffer, head_values=[1.0, 2.0, 3.0, 4.0])
    metrics = algorithm.train_step()

    batch, _, _ = probe.batches[-1]
    y = probe.targets[-1]
    seen = set()
    for row, (ep, t) in enumerate(batch["obs"]["state"][:, :2].long().tolist()):
        T = lengths[ep]
        h = min(n, T - t)
        n_step_return = sum(gamma**k * rewards[ep][t + k] for k in range(h))
        terminal = ep == 0 and t + h == T
        assert bool(batch["done"][row]) == terminal
        assert batch["n_step_gamma"][row] == pytest.approx(gamma**h, rel=1e-6)
        expected = n_step_return + (0.0 if terminal else gamma**h * value)
        assert y[row] == pytest.approx(expected, rel=1e-5)
        seen.add((ep, t))
    assert seen == {(ep, t) for ep, T in lengths.items() for t in range(T)}
    assert metrics["critic_loss"] == pytest.approx(float(np.mean(0.5 * y**2)), rel=1e-5)


@pytest.mark.parametrize("tilted", [False, True], ids=["anchors_only", "tilted"])
def test_target_heads_score_the_latent_the_online_ensemble_selects(tilted):
    """Double-Q backup: the online mean picks the next latent, the target heads score it.

    Anchors only: the best next-state anchor. With particle_tilt_target: the
    tilted barycenter of the best next-state direction. Replay stores the
    banks in float16 and samples them as float32 copies of those values.
    """
    ensemble, _, _ = _ensemble(4)
    if tilted:
        actor = _tilt_actor(ensemble)
    else:
        actor = FRSCandidateActor(ensemble, num_actions=C, eps_start=0.0, eps_end=0.0)
    transitions = _random_transitions(8)
    if tilted:  # the particle actor records the executed latent, not an index
        for transition in transitions:
            transition["action"] = transition["obs"][KEY][transition["action"][0]].astype(np.float32)
    algorithm, buffer = _algorithm(ensemble, actor, transitions, particle_tilt_target=True)
    stored = buffer.get_all_transitions()
    assert all(t.obs[KEY].dtype == t.next_obs[KEY].dtype == np.float16 for t in stored)
    # Move the online heads away from their target copies, as training does, so
    # the two ensembles would pick different next latents.
    with torch.no_grad():
        for parameter in ensemble.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))

    batches, tilts, checked, disagreements = [], [], [], []
    sample = buffer.sample_prioritized
    buffer.sample_prioritized = lambda *a, **k: batches.append(sample(*a, **k)) or batches[-1]
    if tilted:
        tilt = actor.tilt
        actor.tilt = lambda obs, candidates: tilts.append(tilt(obs, candidates)) or tilts[-1]
    target_forward = algorithm.target_critics.forward_all

    def target_spy(obs, noise):
        next_obs = batches[-1][0]["next_obs"]
        assert next_obs[KEY].dtype == noise.dtype == torch.float32
        assert torch.equal(next_obs[KEY], next_obs[KEY].half().float())  # exact float16 values
        rows = torch.arange(noise.shape[0])
        if tilted:
            barycenters, scores, _ = tilts[-1]
            expected = barycenters[rows, scores.argmax(dim=-1)]
        else:
            next_bank = next_obs[KEY].float()
            online_pick = ensemble.candidate_q_values(next_obs, next_bank).argmax(dim=-1)
            target_pick = algorithm.target_critics.candidate_q_values(next_obs, next_bank).argmax(dim=-1)
            disagreements.append(int((online_pick != target_pick).sum()))
            expected = next_bank[rows, online_pick]
        torch.testing.assert_close(noise, expected)
        checked.append(True)
        return target_forward(obs, noise)

    algorithm.target_critics.forward_all = target_spy
    for _ in range(3):
        assert algorithm.train_step()
    assert len(checked) == 3
    if not tilted:
        assert sum(disagreements) > 0  # so choosing with the target heads would be caught


def test_algorithm_validates_the_target_subset_against_the_ensemble():
    """1 <= n_critics_to_sample <= num_critics, and the config must match the ensemble."""
    ensemble, _, _ = _ensemble(4)
    actor = FRSCandidateActor(ensemble, num_actions=C)

    def build(**overrides):
        settings = dict(
            actor=actor,
            critics=ensemble,
            buffer=PrioritizedReplayBuffer(capacity=8, n_step=1),
            num_critics=4,
            n_critics_to_sample=2,
        )
        settings.update(overrides)
        return FRSCandidateQ(FRSCandidateQConfig(**settings))

    build()
    for overrides in (
        {"n_critics_to_sample": 0},
        {"n_critics_to_sample": 5},
        {"num_critics": 5},
        {"critic_reduction": "min"},
        {"target_critic_reduction": "median"},
    ):
        with pytest.raises(ValueError):
            build(**overrides)
    with pytest.raises(TypeError):
        build(buffer=ReplayBuffer(capacity=8))


# --------------------------------------------------------------------------
# Candidate bank (App. B.2) and numeric precision
# --------------------------------------------------------------------------


class _ChunkEnv(gym.Env):
    """Minimal LIBERO-shaped env: 8-D proprio observation, 7-D delta-EE action."""

    observation_space = gym.spaces.Dict(
        {"observation/state": gym.spaces.Box(-10.0, 10.0, shape=(8,), dtype=np.float32)}
    )
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
    language_instruction = "test task"

    def _obs(self):
        return {"observation/state": np.zeros(8, np.float32), "prompt": self.language_instruction}

    def reset(self, *, seed=None, options=None):
        return self._obs(), {}

    def step(self, action):
        return self._obs(), -1.0, False, False, {}


class _ReversePi0:
    """Stand-in for pi0.5 whose reverse flow returns the reference chunk, zero-padded."""

    action_horizon = 3

    def __init__(self, latent_dim=8):
        self.policy = SimpleNamespace(action_dim=latent_dim)
        self.reverse_calls = []

    def reverse_flow(self, obs, actions, num_steps=10):
        actions = np.asarray(actions, dtype=np.float32)
        self.reverse_calls.append(actions.copy())
        out = np.zeros((*actions.shape[:-1], self.policy.action_dim), dtype=np.float32)
        out[..., : actions.shape[-1]] = actions
        return out

    def infer(self, obs, noise, **kwargs):
        return {"actions": np.asarray(noise, dtype=np.float32)[..., :7]}


def test_candidate_bank_is_a_pi0_sample_plus_six_signed_cardinal_anchors(monkeypatch):
    """Row 0 defers to pi0 (a fresh N(0, I) latent); rows 1-6 flow-reverse +-x, +-y, +-z."""
    # Quantiles of +-1 make the raw reference chunk equal its normalized command.
    monkeypatch.setattr(
        discrete_action_wrapper,
        "_extract_libero_action_quantiles",
        lambda policy: (np.full(7, -1.0, np.float32), np.full(7, 1.0, np.float32)),
    )
    pi0 = _ReversePi0()
    wrapper = DiscreteCardinalActionWrapper(
        _ChunkEnv(),
        pi0_wrapper=pi0,
        replan_steps=2,
        flow_steps=4,
        include_pi0_action=True,
        override_gripper=False,
        frs_candidate_bank=True,
    )
    assert wrapper.action_space.n == 7
    assert num_discrete_actions_for("cardinal", include_pi0_action=True, override_gripper=False) == 7
    assert wrapper.action_names == ("defer_pi0", "+x", "-x", "+y", "-y", "+z", "-z")
    assert wrapper.observation_space[KEY].dtype == np.float16

    obs, _ = wrapper.reset()
    bank = obs[KEY]
    assert bank.dtype == np.float16
    assert bank.shape == (7, pi0.action_horizon, pi0.policy.action_dim)
    references = pi0.reverse_calls[-1]  # one batched reverse-flow call for the six anchors
    assert references.shape == (6, pi0.action_horizon, 7)
    for row, (axis, sign) in enumerate([(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]):
        command = np.zeros(7, np.float32)
        command[axis] = sign
        np.testing.assert_allclose(references[row], np.broadcast_to(command, (pi0.action_horizon, 7)), atol=1e-5)
        np.testing.assert_array_equal(bank[row + 1, :, :7], references[row].astype(np.float16))
        assert not bank[row + 1, :, 7:].any()

    defer_rows, anchor_rows = [], []
    for _ in range(100):
        bank = wrapper.reset()[0][KEY]
        defer_rows.append(bank[0].astype(np.float32))
        anchor_rows.append(bank[1:])
    assert all(np.array_equal(rows, anchor_rows[0]) for rows in anchor_rows)  # same state, same anchors
    defer = np.stack(defer_rows)
    assert len({row.tobytes() for row in defer}) == 100  # a fresh draw for every bank
    assert abs(defer.mean()) < 0.1 and abs(defer.std() - 1.0) < 0.1


def test_float16_banks_are_scored_and_executed_in_float32():
    """The float16 bank values are scored exactly as their float32 casts and executed as such."""
    ensemble, _, _ = _ensemble(3)
    obs = _states(2)
    bank16 = _anchors(2).half()
    rows = torch.arange(2)

    q16 = ensemble.candidate_q_values(obs, bank16)
    q32 = ensemble.candidate_q_values(obs, bank16.float())
    assert q16.dtype == torch.float32
    assert torch.equal(q16, q32)
    greedy_row = bank16[rows, q32.argmax(dim=-1)].float()

    plain = FRSCandidateActor(ensemble, num_actions=C, eps_start=0.0, eps_end=0.0, emit_noise_vector=True)
    action, _ = plain.act({**obs, KEY: bank16}, deterministic=True)
    assert action.dtype == torch.float32 and torch.equal(action, greedy_row)

    untilted = _tilt_actor(ensemble, num_particles=0)
    action, _ = untilted.act({**obs, KEY: bank16}, deterministic=True)
    assert action.dtype == torch.float32 and torch.equal(action, greedy_row)

    action, _ = _tilt_actor(ensemble).act({**obs, KEY: bank16}, deterministic=True)
    assert action.dtype == torch.float32 and action.shape == (2, H, D)
