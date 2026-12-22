from __future__ import annotations

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from anchorq.envs import discrete_action_wrapper as discrete
from anchorq.envs.libero_vector_env import (
    ActionChunkExecutor,
    VectorFRSCandidateActionWrapper,
)
from anchorq.rollouts.dsrl_rollout_worker import (
    DSRLRolloutWorker,
)
from anchorq.rollouts.rollout_worker import RolloutWorker
from anchorq.runners.serial_runner import SerialRunner


class _ChunkSim(gym.Env):
    def __init__(self, lane=0, terminate_after=None):
        self.lane = lane
        self.terminate_after = terminate_after
        self.observation_space = gym.spaces.Dict(
            {
                "observation/state": gym.spaces.Box(
                    low=-100,
                    high=100,
                    shape=(8,),
                    dtype=np.float32,
                )
            }
        )
        self.action_space = gym.spaces.Box(
            low=-1,
            high=1,
            shape=(7,),
            dtype=np.float32,
        )
        self.step_count = 0
        self.actions = []

    def _obs(self):
        state = np.full(8, self.step_count, dtype=np.float32)
        state[-1] = self.lane
        return {"observation/state": state}

    def reset(self, *, seed=None, options=None):
        self.step_count = 0
        return self._obs(), {}

    def step(self, action):
        self.actions.append(np.asarray(action).copy())
        self.step_count += 1
        terminated = (
            self.terminate_after is not None
            and self.step_count >= self.terminate_after
        )
        return self._obs(), float(self.step_count), terminated, False, {
            "success": terminated
        }


def test_chunk_executor_stops_early_and_keeps_last_reward():
    sim = _ChunkSim(terminate_after=2)
    env = ActionChunkExecutor(sim, chunk_length=4)
    env.reset()

    obs, reward, done, truncated, info = env.step(
        np.zeros((4, 7), dtype=np.float32)
    )

    assert done is True
    assert truncated is False
    assert reward == 2.0
    assert info["chunk_len_executed"] == 2
    assert obs["observation/state"][0] == 2
    assert len(sim.actions) == 2


class _FakePi0:
    def __init__(self, horizon=3, latent_dim=8):
        self.action_horizon = horizon
        self.policy = SimpleNamespace(action_dim=latent_dim)
        self.reverse_calls = []
        self.infer_calls = []

    def reverse_flow(self, obs, actions, num_steps=10):
        actions = np.asarray(actions, dtype=np.float32)
        self.reverse_calls.append((obs, actions.copy(), num_steps))
        result = np.zeros(
            (actions.shape[0], actions.shape[1], self.policy.action_dim),
            dtype=np.float32,
        )
        result[..., : actions.shape[-1]] = actions
        states = np.asarray(obs["observation/state"])
        result[..., -1] = states[:, -1, None]
        return result

    def infer(self, observations, noise, solver="euler"):
        noise = np.asarray(noise, dtype=np.float32)
        self.infer_calls.append((observations, noise.copy(), solver))
        return {"actions": noise[..., :7]}


@pytest.fixture
def vector_candidate(monkeypatch):
    monkeypatch.setattr(
        discrete,
        "_extract_libero_action_quantiles",
        lambda policy: (
            np.full(7, -1.0, dtype=np.float32),
            np.full(7, 1.0, dtype=np.float32),
        ),
    )
    sims = [_ChunkSim(lane=0, terminate_after=1), _ChunkSim(lane=1)]
    base = gym.vector.SyncVectorEnv(
        [
            lambda sim=sim: ActionChunkExecutor(sim, chunk_length=2)
            for sim in sims
        ],
        autoreset_mode=gym.vector.AutoresetMode.DISABLED,
    )
    pi0 = _FakePi0()
    env = VectorFRSCandidateActionWrapper(
        base,
        pi0_wrapper=pi0,
        replan_steps=2,
        flow_steps=4,
        override_gripper=False,
    )
    return env, sims, pi0


def test_vector_candidate_bank_and_decode_are_batched(vector_candidate):
    env, sims, pi0 = vector_candidate
    obs, _ = env.reset()
    bank = obs[discrete.FRS_CANDIDATE_BANK_KEY]

    assert bank.shape == (2, 7, 3, 8)
    assert bank.dtype == np.float16
    assert SerialRunner._candidate_num_actions(env) == 7
    assert len(pi0.reverse_calls) == 1
    _, references, flow_steps = pi0.reverse_calls[0]
    assert references.shape == (12, 3, 7)
    assert flow_steps == 4

    selected = np.stack([bank[0, 1], bank[1, 3]]).astype(np.float32)
    next_obs, _, dones, _, info = env.step(np.array([[1], [3]]))

    np.testing.assert_array_equal(pi0.infer_calls[-1][1], selected)
    np.testing.assert_array_equal(sims[0].actions[0], selected[0, 0, :7])
    np.testing.assert_array_equal(sims[1].actions[0], selected[1, 0, :7])
    np.testing.assert_array_equal(info["discrete_action"], [1, 3])
    np.testing.assert_array_equal(dones, [True, False])
    assert next_obs[discrete.FRS_CANDIDATE_BANK_KEY].shape == bank.shape


class _IndexActor(torch.nn.Module):
    normalize_actions = False

    def act(self, obs, actor_state=None, deterministic=False):
        batch = next(iter(obs.values())).shape[0]
        return torch.ones((batch, 1), dtype=torch.int64), actor_state


class _RecordingBuffer:
    def __init__(self):
        self.rows = []

    def add(self, **kwargs):
        self.rows.append(kwargs)

    def __len__(self):
        return len(self.rows)


def test_rollout_worker_resets_only_done_lanes_and_keeps_terminal_next_obs(
    vector_candidate,
):
    env, _, _ = vector_candidate
    env.supports_partial_reset = True
    buffer = _RecordingBuffer()
    worker = RolloutWorker(
        env=env,
        buffer=buffer,
        actor=_IndexActor(),
        num_rollouts=1,
        num_envs=2,
        count_by="step",
    )

    metrics = worker.run()

    assert len(buffer.rows) == 2
    assert {row["episode_id"] for row in buffer.rows} == {0, 1}
    assert buffer.rows[0]["next_obs"]["observation/state"][0] == 1
    assert worker.recent_obs["observation/state"][0, 0] == 0
    assert worker.recent_obs["observation/state"][1, 0] == 2
    assert metrics["total_steps"] == 2
    assert metrics["total_env_steps"] == 3


class _DSRLVectorEnv:
    num_envs = 2
    vector_backend = "subproc"
    supports_partial_reset = True
    dsrl_key_mapping = {
        "image": ["observation/image"],
        "state": "observation/state",
        "language": "language",
    }

    def __init__(self):
        self.steps = np.zeros(2, dtype=np.int64)
        self.step_calls = []
        self.reset_masks = []

    def _obs(self):
        state = np.repeat(self.steps[:, None], 8, axis=1).astype(np.float32)
        return {
            "observation/state": state,
            "language": np.zeros((2, 384), dtype=np.float32),
            "dino_embedding": np.zeros((2, 4), dtype=np.float32),
            "prompt": ["test task", "test task"],
        }

    def reset(self, *, seed=None, options=None):
        if options is None or "reset_mask" not in options:
            self.steps[:] = 0
        else:
            mask = np.asarray(options["reset_mask"], dtype=np.bool_)
            self.reset_masks.append(mask.copy())
            self.steps[mask] = 0
        return self._obs(), {}

    def step(self, chunks):
        chunks = np.asarray(chunks)
        self.step_calls.append(chunks.copy())
        executed = np.array([2, chunks.shape[1]], dtype=np.int64)
        self.steps += executed
        dones = np.array([True, False])
        truncated = np.zeros(2, dtype=np.bool_)
        infos = {
            "chunk_len_executed": executed,
            "_chunk_len_executed": np.ones(2, dtype=np.bool_),
            "success": dones.copy(),
            "_success": np.ones(2, dtype=np.bool_),
        }
        return self._obs(), np.array([0.0, -1.0]), dones, truncated, infos


class _DSRLPi0:
    def __init__(self, horizon=3):
        self.horizon = horizon
        self.feature_batches = []
        self.infer_batches = []

    def get_features(self, obs):
        batch = obs["observation/state"].shape[0]
        self.feature_batches.append(batch)
        return torch.zeros((batch, 5), dtype=torch.float32)

    def infer(self, observations, noise):
        noise = np.asarray(noise)
        self.infer_batches.append(noise.shape[0])
        return {
            "actions": np.zeros(
                (noise.shape[0], self.horizon, 7), dtype=np.float32
            )
        }


class _NoiseActor(torch.nn.Module):
    normalize_actions = False

    def act(self, obs, actor_state=None, deterministic=False):
        batch = obs["observation/state"].shape[0]
        return torch.zeros((batch, 8), dtype=torch.float32), actor_state


def test_dsrl_vector_step_batches_models_and_tracks_real_chunk_lengths():
    env = _DSRLVectorEnv()
    buffer = _RecordingBuffer()
    pi0 = _DSRLPi0()
    dummy = SimpleNamespace(
        use_vlm_features=True,
        sample_action=lambda: np.zeros((1, 8), dtype=np.float32),
    )
    worker = DSRLRolloutWorker(
        env=env,
        buffer=buffer,
        pi0_wrapper=pi0,
        action_exec_len=3,
        actor=_NoiseActor(),
        num_rollouts=1,
        num_envs=2,
        count_by="step",
        dummy_dsrl_env=dummy,
    )

    metrics = worker.run()

    assert pi0.feature_batches == [2, 2, 2]
    assert pi0.infer_batches == [2]
    assert env.step_calls[0].shape == (2, 3, 7)
    np.testing.assert_array_equal(env.reset_masks[0], [True, False])
    assert len(buffer.rows) == 2
    assert {row["episode_id"] for row in buffer.rows} == {0, 1}
    assert metrics["total_steps"] == 2
    assert metrics["total_env_steps"] == 5
    assert worker.recent_obs["observation/state"][0, 0] == 0
    assert worker.recent_obs["observation/state"][1, 0] == 3
