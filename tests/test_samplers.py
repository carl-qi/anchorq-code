"""Unit tests for the replay-buffer samplers."""

from anchorq.buffers.replay_buffer import ReplayBuffer
from anchorq.buffers.base_replay_buffer import Transition
from anchorq.buffers.samplers import RandomSampler
from tests.conftest import make_transition_kwargs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fill_buffer_with_episodes(buf, n_episodes=5, steps_per_ep=10):
    for ep in range(n_episodes):
        for step in range(steps_per_ep):
            done = step == steps_per_ep - 1
            buf.add(**make_transition_kwargs(episode_id=ep, step=step, done=done))
    return buf


# ---------------------------------------------------------------------------
# RandomSampler
# ---------------------------------------------------------------------------

class TestRandomSampler:
    def test_sample_basic(self):
        buf = ReplayBuffer(capacity=100)
        _fill_buffer_with_episodes(buf, n_episodes=3, steps_per_ep=10)
        sampler = RandomSampler()
        transitions = sampler.sample(buf, batch_size=8)
        assert len(transitions) == 8
        assert all(isinstance(t, Transition) for t in transitions)

    def test_uses_fast_path(self):
        buf = ReplayBuffer(capacity=100)
        _fill_buffer_with_episodes(buf, n_episodes=2, steps_per_ep=10)
        sampler = RandomSampler()
        assert hasattr(buf, "sample_indices")
        assert hasattr(buf, "transitions_from_indices")
        transitions = sampler.sample(buf, batch_size=5)
        assert len(transitions) == 5

    def test_sample_with_replacement_small_buffer(self):
        buf = ReplayBuffer(capacity=10)
        buf.add(**make_transition_kwargs())
        sampler = RandomSampler()
        transitions = sampler.sample(buf, batch_size=5)
        assert len(transitions) == 5

    def test_can_sample(self):
        buf = ReplayBuffer(capacity=10)
        sampler = RandomSampler()
        assert not sampler.can_sample(buf, 1)
        buf.add(**make_transition_kwargs())
        assert sampler.can_sample(buf, 1)
