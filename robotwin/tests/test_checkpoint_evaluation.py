"""The evaluation memory workaround must preserve all reference actions."""

import numpy as np
import pytest

from robotwin_benchmark.checkpoint_evaluation import MicrobatchedReverseFlowPolicy


@pytest.mark.parametrize("batch_size", [1, 3, 36])
def test_reverse_flow_microbatches_preserve_observation_reference_pairs(batch_size):
    class Policy:
        policy = object()
        noise_dim = 3

        def __init__(self):
            self.calls = []

        def reverse_flow(self, observations, actions, *, num_steps):
            self.calls.append((list(observations), actions.copy(), num_steps))
            return actions + np.asarray(observations, dtype=np.float32)[:, None, None] * num_steps

    base = Policy()
    wrapped = MicrobatchedReverseFlowPolicy(base, batch_size)
    observations = [9, 4, 2, 7, 1, 8, 3]
    actions = np.arange(42, dtype=np.float32).reshape(7, 2, 3)
    result = wrapped.reverse_flow(observations, actions, num_steps=5)
    np.testing.assert_array_equal(
        result, actions + np.asarray(observations, dtype=np.float32)[:, None, None] * 5
    )
    assert [item for obs, _, _ in base.calls for item in obs] == observations
    assert all(len(obs) <= batch_size and steps == 5 for obs, _, steps in base.calls)
    assert wrapped.policy is base.policy
    assert wrapped.noise_dim == base.noise_dim


def test_reverse_flow_rejects_misaligned_batches():
    wrapped = MicrobatchedReverseFlowPolicy(object(), 36)
    with pytest.raises(ValueError, match="batch sizes differ"):
        wrapped.reverse_flow([1], np.zeros((2, 50, 14), dtype=np.float32))
