"""Regression tests for two behaviors the paper training runs depend on.

* Importing ``scripts/train.py`` (AnchorQ) or ``scripts/train_dsrl.py`` (DSRL)
  sets the process-wide torch numerics of the paper runs: cuDNN autotuning and
  TF32 float32 matmuls. The DINOv2 embeddings and the critics, and therefore the
  selected candidates, depend on these settings.
* The serial DSRL rollout path queries pi0 with the scalar task prompt. The
  vector observation carries the prompt as a 1-element list, but the openpi
  prompt tokenizer needs a ``str``.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from anchorq.rollouts.dsrl_rollout_worker import DSRLRolloutWorker

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"

# Runtime dependencies that need extra setup (same list as test_imports.py). If
# one is missing, the entry-script check is skipped instead of failed.
OPTIONAL_RUNTIME = ("bddl", "flax", "jax", "jaxlib", "libero", "mujoco", "openpi", "openpi_client", "robosuite")

_RESULT_MARKER = "@@TORCH_NUMERICS@@"

_NUMERICS_CHILD = r"""
import builtins, importlib, json, sys

scripts_dir, script, marker = json.loads(sys.argv[1])
sys.path.insert(0, scripts_dir)
# The first ``import libero.libero`` asks whether to use a custom dataset folder.
builtins.input = lambda *args, **kwargs: "n"
try:
    importlib.import_module(script)
except ModuleNotFoundError as exc:
    print(marker + json.dumps({"missing": exc.name, "message": str(exc)}), flush=True)
    raise SystemExit(0)
import torch

print(
    marker
    + json.dumps(
        {
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "matmul_precision": torch.get_float32_matmul_precision(),
        }
    ),
    flush=True,
)
"""


@pytest.mark.parametrize("script", ["train", "train_dsrl"])
def test_entry_script_sets_paper_torch_numerics(script, tmp_path):
    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES="",
        JAX_PLATFORMS="cpu",
        LIBERO_CONFIG_PATH=str(tmp_path / "libero_config"),
        PYTHONDONTWRITEBYTECODE="1",
        WANDB_MODE="disabled",
    )
    payload = json.dumps([str(SCRIPTS_DIR), script, _RESULT_MARKER])
    proc = subprocess.run(
        [sys.executable, "-c", _NUMERICS_CHILD, payload],
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=900,
    )
    result = None
    for line in proc.stdout.splitlines():
        if line.startswith(_RESULT_MARKER):
            result = json.loads(line[len(_RESULT_MARKER):])
    assert result is not None, (
        f"import subprocess exited with code {proc.returncode} without reporting results.\n"
        f"stdout (tail):\n{proc.stdout[-3000:]}\nstderr (tail):\n{proc.stderr[-3000:]}"
    )
    if "missing" in result:
        if result["missing"] in OPTIONAL_RUNTIME:
            pytest.skip(f"scripts/{script}.py needs {result['missing']!r}, which is not installed here")
        pytest.fail(f"scripts/{script}.py: ModuleNotFoundError: {result['message']}")
    assert result == {"cudnn_benchmark": True, "matmul_precision": "high"}


class _SerialDSRLEnv:
    """One-lane SyncVectorEnv stand-in: batched arrays and the list-valued prompt."""

    dsrl_key_mapping = {
        "image": ["observation/image"],
        "state": "observation/state",
        "language": "language",
    }

    def __init__(self):
        self.t = 0
        self.actions = []

    def _obs(self):
        return {
            "observation/state": np.full((1, 8), self.t, dtype=np.float32),
            "language": np.zeros((1, 384), dtype=np.float32),
            "dino_embedding": np.zeros((1, 4), dtype=np.float32),
            "prompt": ["test task"],
        }

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.actions.append(np.asarray(action).copy())
        self.t += 1
        no = np.array([False])
        return self._obs(), np.array([float(self.t)]), no, no.copy(), {}


class _PromptRecordingPi0:
    def __init__(self, horizon=4):
        self.horizon = horizon
        self.feature_prompts = []
        self.infer_prompts = []

    def get_features(self, obs):
        self.feature_prompts.append(obs["prompt"])
        return torch.zeros((obs["observation/state"].shape[0], 5), dtype=torch.float32)

    def infer(self, observations, noise):
        self.infer_prompts.append(observations["prompt"])
        noise = np.asarray(noise)
        return {"actions": np.zeros((noise.shape[0], self.horizon, 7), dtype=np.float32)}


class _ZeroNoiseActor(torch.nn.Module):
    normalize_actions = False

    def act(self, obs, actor_state=None, deterministic=False):
        batch = obs["observation/state"].shape[0]
        return torch.zeros((batch, 8), dtype=torch.float32), actor_state


class _RecordingBuffer:
    def __init__(self):
        self.rows = []

    def add(self, **kwargs):
        self.rows.append(kwargs)

    def __len__(self):
        return len(self.rows)


def test_serial_dsrl_step_queries_pi0_with_scalar_prompt():
    env = _SerialDSRLEnv()
    buffer = _RecordingBuffer()
    pi0 = _PromptRecordingPi0()
    dummy = SimpleNamespace(
        use_vlm_features=True,
        sample_action=lambda: np.zeros((1, 8), dtype=np.float32),
    )
    worker = DSRLRolloutWorker(
        env=env,
        buffer=buffer,
        pi0_wrapper=pi0,
        action_exec_len=2,
        actor=_ZeroNoiseActor(),
        num_rollouts=2,
        num_envs=1,
        count_by="step",
        dummy_dsrl_env=dummy,
    )

    metrics = worker.run(can_train=True)

    # One pi0 query per outer decision, always with the scalar prompt.
    assert pi0.infer_prompts == ["test task", "test task"]
    assert pi0.feature_prompts and all(p == "test task" for p in pi0.feature_prompts)
    # Each decision executes action_exec_len single actions in the env.
    assert len(env.actions) == 4
    assert all(a.shape == (1, 7) for a in env.actions)
    assert len(buffer.rows) == 2
    assert metrics["total_steps"] == 2
    assert metrics["total_env_steps"] == 4
    # The env observation itself is not modified.
    assert worker.recent_obs["prompt"] == ["test task"]
