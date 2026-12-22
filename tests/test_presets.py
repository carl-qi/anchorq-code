"""The paper presets in anchorq/configs/experiment/.

A preset is applied on top of its entry script's base config with
``+experiment=<name>``: the ``anchorq_*`` presets with scripts/train.py
(``libero_online_rl_frs_candidate_q``), the ``dsrl_*`` presets with
scripts/train_dsrl.py (``dsrl_libero_config_kl_e32``). These tests compose them
with Hydra's compose API on the CPU and check that

* every preset composes with its base, changes only keys the base already has
  and leaves env.task_id, training.seed and the hard-10 demo to the command line;
* the composed values are the hyperparameters logged by the paper runs
  (tests/fixtures/paper_run_configs.json) for every key the release still has;
  each remaining difference is listed below with the reason;
* each preset composes to the same config as the explicit overrides of its arm
  (``CASES``), the form in which the release was run against the original code;
* training.warmstart_reward_offset reaches SerialRunner and sets the demo
  reward shift;
* the entry scripts reject a preset of the other method, required values left
  unset and a missing demo before they load any model.
"""

from __future__ import annotations

import ast
import fnmatch
import functools
import json
import os
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from anchorq.configs.configs import DSRLConfig, PolicyConfig, ValueFunctionConfig
from anchorq.configs.register import register_configs
from anchorq.utils.config_utils import convert_hydra_to_dataclass

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "anchorq" / "configs"
EXPERIMENT_DIR = CONFIG_DIR / "experiment"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "paper_run_configs.json"

BASE = {"anchorq": "libero_online_rl_frs_candidate_q", "dsrl": "dsrl_libero_config_kl_e32"}
ENTRY = {"anchorq": "scripts/train.py", "dsrl": "scripts/train_dsrl.py"}
# Value of the overrides a preset leaves to the command line (see the entry scripts).
REQUIRED = "REQUIRED"
# A demo stem for composition only; nothing opens it.
DEMO = "demos/task3_ep1"

LIBERO15 = (13, 31, 35, 41, 43, 44, 49, 52, 69, 73, 74, 75, 78, 79, 81)
HARD10 = (1, 3, 18, 25, 36, 37, 49, 63, 69, 78)

# name -> (method, warm-start demo, training.num_rollouts)
PRESETS = {
    "anchorq_libero15": ("anchorq", False, 105000),
    "anchorq_hard10": ("anchorq", True, 105000),
    "dsrl_libero15": ("dsrl", False, 105000),
    "dsrl_hard10": ("dsrl", True, 105000),
}

register_configs()  # scripts/train_dsrl.py does this at import


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _flatten(node, prefix=""):
    out = {}
    for key, value in node.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict) and value:
            out.update(_flatten(value, name))
        else:
            out[name] = value
    return out


def _norm(value):
    """Compare numbers by value (0 == 0.0) but keep booleans apart from them
    (in Python, True == 1.0)."""
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("number", float(value))
    if isinstance(value, (list, tuple)):
        return [_norm(v) for v in value]
    if isinstance(value, dict):
        return {k: _norm(v) for k, v in value.items()}
    return value


def _differences(a: dict, b: dict) -> dict:
    """``{key: (a value, b value)}`` for every key whose values differ; a key on
    one side only shows ``"<absent>"`` for the other."""
    out = {}
    for key in sorted(set(a) | set(b)):
        va, vb = a.get(key, "<absent>"), b.get(key, "<absent>")
        if (key in a) != (key in b) or _norm(va) != _norm(vb):
            out[key] = (va, vb)
    return out


def _method(name: str) -> str:
    return "dsrl" if name.startswith("dsrl_") else "anchorq"


@functools.lru_cache(maxsize=None)
def _compose(base: str, overrides: tuple = (), *, resolve: bool = False, as_dsrl_run: bool = False) -> dict:
    """The flattened composed config. ``as_dsrl_run`` mirrors scripts/train_dsrl.py's
    DSRLConfig round trip (schema defaults filled in, online_algorithm restored)."""
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name=base, overrides=list(overrides))
    if as_dsrl_run:
        online_algorithm = OmegaConf.select(cfg, "online_algorithm")
        cfg = OmegaConf.create(asdict(convert_hydra_to_dataclass(cfg, DSRLConfig)))
        cfg.online_algorithm = online_algorithm
    return _flatten(OmegaConf.to_container(cfg, resolve=resolve))


def _preset_overrides(name: str, task: int, seed: int = 0, demo: str | None = DEMO) -> tuple:
    out = [f"+experiment={name}", f"env.task_id={task}", f"training.seed={seed}"]
    if PRESETS[name][1] and demo is not None:
        out.append(f"training.warmstart_demo_path={demo}")
    return tuple(out)


def _header(name: str) -> str:
    lines = (EXPERIMENT_DIR / f"{name}.yaml").read_text().splitlines()
    return "\n".join(line for line in lines if line.startswith("#"))


# --------------------------------------------------------------------------
# The preset files
# --------------------------------------------------------------------------


def test_the_preset_directory_holds_exactly_the_paper_presets():
    assert sorted(p.stem for p in EXPERIMENT_DIR.glob("*.yaml")) == sorted(PRESETS)
    assert not list(EXPERIMENT_DIR.glob("*.yml"))


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_preset_header_documents_how_to_run_it(name):
    method, demo, _ = PRESETS[name]
    text = (EXPERIMENT_DIR / f"{name}.yaml").read_text()
    assert text.splitlines()[0] == "# @package _global_"
    header = _header(name)
    assert f"python {ENTRY[method]} +experiment={name}" in header
    assert "env.task_id=<T>" in header and "training.seed=<S>" in header
    suite = HARD10 if "hard10" in name else LIBERO15
    assert " ".join(map(str, suite)) in header
    if demo:
        assert "training.warmstart_demo_path=<stem>" in header
        assert "--record-demo" in header


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_preset_changes_only_keys_of_its_base(name):
    """A key the base lacks would be a typo that Hydra silently adds."""
    method = _method(name)
    base = _compose(BASE[method])
    preset = _flatten(OmegaConf.to_container(OmegaConf.load(EXPERIMENT_DIR / f"{name}.yaml")))
    unknown = sorted(set(preset) - set(base))
    assert not unknown, f"{name} sets keys its base config does not have: {unknown}"
    unchanged = sorted(k for k, v in preset.items() if v != REQUIRED and _norm(v) == _norm(base[k]))
    assert not unchanged, f"{name} repeats base values: {unchanged}"
    for key, value in preset.items():
        if isinstance(base[key], float) and not isinstance(value, bool):
            assert isinstance(value, float), f"{name}: {key} is a float in the base, write {value} as a float"


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_preset_composes_with_its_base(name):
    method, demo, num_rollouts = PRESETS[name]
    task = (HARD10 if "hard10" in name else LIBERO15)[0]
    cfg = _compose(BASE[method], _preset_overrides(name, task, seed=2), resolve=True, as_dsrl_run=method == "dsrl")
    assert not any(key == "experiment" or key.startswith("experiment.") for key in cfg)
    assert cfg["env.task_id"] == task
    assert cfg["training.seed"] == 2
    assert cfg["training.num_rollouts"] == num_rollouts
    assert cfg["training.num_envs"] == 1
    assert cfg["eval.eval_freq"] == 2000
    assert cfg["eval.eval_num_episodes"] == 25
    assert cfg["env.use_gt_rewards"] is True
    if demo:
        assert cfg["training.warmstart_demo_path"] == DEMO
        assert cfg["training.warmstart_reward_offset"] == 0.0
    else:
        assert cfg["training.warmstart_demo_path"] is None
        assert cfg["training.warmstart_reward_offset"] is None
    if method == "dsrl":
        assert cfg["dsrl.action_exec_len"] == 10
        assert cfg["alg.online_alg_name"] == "sac"
    else:
        assert cfg["alg.online_alg_name"] == "frs_candidate_q"


@pytest.mark.parametrize("base", ["dsrl_libero_config_kl_e32", "dsrl_libero_config"])
def test_dsrl_schemas_type_the_config_without_hydra_warnings(base):
    """policy/mlp.yaml and value_function/mlp.yaml list their schemas (register.py)
    in their defaults; Hydra warns when a schema matches a config file by name."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
            cfg = compose(config_name=base, overrides=["value_function.mlp.dropout_rate=0"])
    assert not [str(w.message) for w in caught if "ConfigStore" in str(w.message)]
    assert OmegaConf.get_type(cfg.value_function) is ValueFunctionConfig
    assert isinstance(cfg.value_function.mlp.dropout_rate, float)
    if base == "dsrl_libero_config":  # the paper preset replaces policy/mlp.yaml
        assert OmegaConf.get_type(cfg.policy) is PolicyConfig
        assert isinstance(cfg.policy.log_std_init, float)  # policy/base.yaml writes 0


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_preset_leaves_task_seed_and_demo_to_the_command_line(name):
    method, demo, _ = PRESETS[name]
    cfg = _compose(BASE[method], (f"+experiment={name}",))
    unset = sorted(key for key, value in cfg.items() if value == REQUIRED)
    expected = ["env.task_id", "training.seed"] + (["training.warmstart_demo_path"] if demo else [])
    assert unset == sorted(expected)


def test_base_configs_keep_the_automatic_demo_reward_shift():
    for base in BASE.values():
        assert _compose(base)["training.warmstart_reward_offset"] is None


# --------------------------------------------------------------------------
# Composed presets vs the logged hyperparameters of the paper runs
# --------------------------------------------------------------------------

# Keys removed from the fixture when it was sanitized: run identity, logging
# settings and filesystem locations.
SANITIZED = (
    "env.task_id", "training.seed", "logging.*", "wandb_name", "training.load_dir",
    "training.load_buffer_path", "training.resume", "env.h5_dataset_path",
    "buffer.save_buffer_dir", "buffer.distributed_reward_relabel.*",
)

# Keys of the release config that the paper runs did not log, because the option
# came later.
NOT_LOGGED = {
    "online_algorithm.target_critic_reduction": (
        "the code of the paper runs averaged the sampled target heads; the AnchorQ "
        "presets set mean"
    ),
    "training.vector_backend": "its default (sync) is the serial loop the paper runs used",
    "training.warmstart_reward_offset": "added with the presets; see the demo presets",
}

# Logged keys that are no longer config keys: options of code paths the paper
# runs had switched off, removed from the release together with that code.
# (patterns, reason); SWITCHED_OFF below pins the logged values that make them inert.
REMOVED = {
    "anchorq": [
        (("alg.offline_alg_name", "training.num_offline_steps", "training.continue_training",
          "training.skip_online_rollouts"), "online training only (num_offline_steps=0)"),
        (("debug", "training.use_rnn", "model.sentence_model", "env.resize_image_to", "env.use_full_state"),
         "off or null"),
        (("buffer.sample_ratio", "buffer.success_detection_*", "buffer.success_fail_sample_ratio",
          "buffer.use_success_fail_buffer"), "no offline data and no success/failure buffer"),
        (("env.pi0_interleave_after_steer", "env.pi0_steer_chunks"), "steer interleaving off"),
        (("env.robometer_zcritic_target_only", "env.use_staged_rewards"),
         "reward-model options; the runs used ground-truth rewards"),
        (("online_algorithm.actor_*", "online_algorithm.distill_actor",
          "online_algorithm.behavior_switch*"), "distilled continuous actor off (distill_actor=false)"),
        (("online_algorithm.particle_actor_at_sigma0", "online_algorithm.sample_per_cardinal",
          "online_algorithm.sample_target_estimator", "online_algorithm.target_q_subset_size",
          "online_algorithm.tilt_backup", "online_algorithm.tau_backup"),
         "particle_mode=sample options; the runs used tilt"),
        (("online_algorithm.select_*",),
         "selection-score variants, inactive at the logged values"),
        (("online_algorithm.tau_action",), "null: the tilt temperature is particle_temperature"),
        (("online_algorithm.bc_*",),
         "hard-10 runs: the code declared a demo-BC weight, but no loss read it"),
        (("online_algorithm.learnable_noise_offset*", "online_algorithm.noise_offset_*"),
         "off (learnable_noise_offset=false)"),
        (("policy.*", "value_function.*"),
         "SAC actor / value networks; candidate-Q builds only its critic ensemble"),
    ],
    "dsrl": [
        (("alg.offline_alg_name", "training.num_offline_steps", "training.continue_training",
          "training.skip_online_rollouts"), "online training only (num_offline_steps=0)"),
        (("debug", "training.use_rnn", "model.sentence_model", "model.impala_output_dim",
          "env.use_full_state", "env.init_state_pool_idxs", "env.obs_format", "env.num_stages"),
         "off or null"),
        (("distributed", "mode", "remote_robot", "reward_model", "simpler"),
         "sections of other entry points; the runs were serial LIBERO runs"),
        (("buffer.sample_ratio", "buffer.min_relabeled_ratio", "env.use_placeholder_rewards",
          "env.use_async_reward_relabel", "env.reward_relabel_batch_size"),
         "offline data and reward-model relabeling; the runs used ground-truth rewards"),
        (("env.coarse_action_space", "env.discrete_rotation_step_scale",
          "env.discrete_small_step_ratio", "env.frs_candidate_bank", "env.include_pi0_action",
          "env.override_gripper"), "AnchorQ / discrete-action wrapper options"),
        (("env.success_bonus_amount",), "0; scripts/train_dsrl.py adds no success bonus"),
        (("env.use_vlm_features",), "true; the DSRL path reads dsrl.use_vlm_features (true)"),
        (("policy.rnn.*", "policy.transformer.*", "value_function.rnn.*", "value_function.transformer.*"),
         "recurrent / transformer networks; the runs used the MLPs"),
    ],
}
SWITCHED_OFF = {
    "training.num_offline_steps": 0,
    "buffer.sample_ratio": 0,
    "buffer.use_success_fail_buffer": False,
    "env.pi0_interleave_after_steer": False,
    "env.use_staged_rewards": False,
    "online_algorithm.distill_actor": False,
    "online_algorithm.particle_actor_at_sigma0": False,
    "online_algorithm.select_lcb_kappa": 0,
    "online_algorithm.select_subset_size": 0,
    "online_algorithm.select_beta_headroom_lambda": 0,
    "online_algorithm.tau_action": None,
    "online_algorithm.learnable_noise_offset": False,
    "mode": "serial",
    "distributed": None,
    "reward_model": None,
    "env.success_bonus_amount": 0,
    "env.use_vlm_features": True,
    "dsrl.use_vlm_features": True,
}


def _matches(key, patterns):
    return any(fnmatch.fnmatchcase(key, p) for p in patterns)


@functools.lru_cache(maxsize=None)
def _paper_configs() -> dict:
    return json.loads(FIXTURE.read_text())["presets"]


def _composed_like_the_run(name: str) -> dict:
    method = _method(name)
    task = (HARD10 if "hard10" in name else LIBERO15)[0]
    demo = "'<demo>'" if PRESETS[name][1] else None
    cfg = _compose(BASE[method], _preset_overrides(name, task, demo=demo), resolve=True,
                   as_dsrl_run=method == "dsrl")
    return {k: v for k, v in cfg.items() if not _matches(k, SANITIZED)}


def test_fixture_covers_every_preset_and_is_sanitized():
    configs = _paper_configs()
    assert sorted(configs) == sorted(PRESETS)
    for name, logged in configs.items():
        assert not [k for k in logged if _matches(k, SANITIZED)], name
        assert logged.get("training.warmstart_demo_path") == ("<demo>" if PRESETS[name][1] else None)


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_preset_values_are_the_logged_paper_values(name):
    method = _method(name)
    logged = _paper_configs()[name]
    release = _composed_like_the_run(name)

    shared = sorted(set(logged) & set(release))
    different = {k: (logged[k], release[k]) for k in shared if _norm(logged[k]) != _norm(release[k])}
    if method == "anchorq":
        # setup_training appends env.dino_image_keys to env.extra_keys_to_drop
        # before the config is logged.
        key = "env.extra_keys_to_drop"
        appended = release[key] + [k for k in release["env.dino_image_keys"] if k not in release[key]]
        assert different.pop(key) == (appended, release[key])
    assert not different, f"{name}: composed values differ from the paper run: {different}"
    assert len(shared) >= 60

    not_logged = sorted(set(release) - set(logged))
    unexplained = [k for k in not_logged if not _matches(k, tuple(NOT_LOGGED))]
    assert not unexplained, f"{name}: release keys the paper run did not log: {unexplained}"

    removed = sorted(set(logged) - set(release))
    patterns = [p for group, _ in REMOVED[method] for p in group]
    unexplained = [k for k in removed if not _matches(k, patterns)]
    assert not unexplained, f"{name}: logged keys missing from the release: {unexplained}"
    for key, value in SWITCHED_OFF.items():
        if key in logged:
            assert _norm(logged[key]) == _norm(value), f"{name}: {key}={logged[key]!r}"


@pytest.mark.parametrize("method", sorted(REMOVED))
def test_every_removed_pattern_is_needed(method):
    removed = set()
    for name, logged in _paper_configs().items():
        if _method(name) == method:
            removed |= set(logged) - set(_composed_like_the_run(name))
    for group, reason in REMOVED[method]:
        for pattern in group:
            assert any(fnmatch.fnmatchcase(k, pattern) for k in removed), (method, pattern, reason)


# --------------------------------------------------------------------------
# Presets vs the explicit overrides of each arm
# --------------------------------------------------------------------------

_SHORT = [
    "training.num_rollouts=60",
    "online_algorithm.learning_starts=30",
    "eval.eval_freq=1000000",
    "eval.eval_on_first_step=false",
    "eval.eval_record_video=false",
    "training.save_interval=1000000",
]
_SHORT_ANCHORQ = _SHORT + ["++training.save_buffer_on_exit=false", "++training.save_buffer_every=0"]
_EVAL_RUN = [
    "env.max_episode_steps=100",
    "training.num_rollouts=60",
    "online_algorithm.learning_starts=30",
    "eval.eval_freq=25",
    "eval.eval_on_first_step=true",
    "eval.eval_num_episodes=2",
    "eval.eval_record_video=true",
    "training.save_interval=30",
]
_ANCHORQ15 = [
    "env.task_id=79",
    "training.seed=0",
    "online_algorithm.particle_mode=tilt",
    "online_algorithm.particle_temperature=0.3",
    "online_algorithm.particle_count=32",
    "online_algorithm.candidate_noise_sigma=0",
    "online_algorithm.random_prior_functions=true",
    "online_algorithm.pooled_critic_features=false",
    "online_algorithm.adaptive_beta_from_sigma_q=true",
    "online_algorithm.rpf_prior_scale=2",
    "online_algorithm.adaptive_sigma_from_sigma_q=true",
    "online_algorithm.sigma_min=0.05",
    "online_algorithm.sigma_max=0.3",
    "online_algorithm.target_critic_reduction=mean",
]
_DSRL15 = ["env.use_gt_rewards=true", "dsrl.action_exec_len=10", "env.task_id=79", "training.seed=0"]

# case -> (preset, arm overrides, short-run overrides). ``arm`` sets the paper
# arm on the base config; the preset run gets the same task, seed and demo.
CASES = {
    "A": ("anchorq_libero15", _ANCHORQ15,
          _SHORT_ANCHORQ + ["online_algorithm.num_updates_per_train_step=10", "logging.wandb_name=case_A"]),
    "C": ("anchorq_hard10", [
        "env.task_id=3",
        "training.seed=0",
        f"training.warmstart_demo_path={DEMO}",
        "online_algorithm.candidate_noise_sigma=0.0",
        "online_algorithm.num_updates_per_train_step=10",
        "online_algorithm.particle_mode=tilt",
        "online_algorithm.particle_sigma=0.5",
        "online_algorithm.particle_sigma_start=-1.0",
        "online_algorithm.particle_sigma_anneal_steps=0",
        "online_algorithm.particle_count=32",
        "online_algorithm.particle_include_center=true",
        "online_algorithm.particle_tilt_target=true",
        "online_algorithm.adaptive_beta_from_sigma_q=true",
        "online_algorithm.adaptive_beta_sigma_floor=0.001",
        "online_algorithm.adaptive_sigma_from_sigma_q=true",
        "online_algorithm.sigma_min=0.05",
        "online_algorithm.sigma_max=0.3",
        "online_algorithm.random_prior_functions=true",
        "online_algorithm.rpf_prior_scale=2",
        "online_algorithm.pooled_critic_features=false",
        "online_algorithm.num_critics=10",
        "online_algorithm.n_critics_to_sample=2",
        "online_algorithm.critic_reduction=mean",
        "online_algorithm.target_critic_reduction=mean",
    ], _SHORT_ANCHORQ + ["logging.wandb_name=case_C"]),
    "D": ("anchorq_libero15", _ANCHORQ15, _EVAL_RUN + [
        "online_algorithm.num_updates_per_train_step=10",
        "++training.save_buffer_on_exit=true",
        "++training.save_buffer_every=0",
        "logging.wandb_name=case_D",
    ]),
    "B": ("dsrl_libero15", _DSRL15, _SHORT + ["logging.wandb_name=case_B"]),
    "E": ("dsrl_libero15", _DSRL15, _EVAL_RUN + ["logging.wandb_name=case_E"]),
    "F": ("dsrl_hard10", [
        "env.use_gt_rewards=true",
        "dsrl.action_exec_len=10",
        "env.task_id=3",
        f"training.warmstart_demo_path={DEMO}",
        "training.seed=0",
    ], _SHORT + ["logging.wandb_name=case_F"]),
}
# The arms with a demo ran with the current automatic reward shift (null); the
# presets reproduce the paper runs, which loaded the demo rewards unshifted.
CASE_DIFFERENCES = {
    "C": {"training.warmstart_reward_offset": (None, 0.0)},
    "F": {"training.warmstart_reward_offset": (None, 0.0)},
}
_RUN_IDENTITY = ("env.task_id", "training.seed", "training.warmstart_demo_path")


def compare_case(preset: str, arm: list, short: list) -> dict:
    """Differences between the base config with an arm's explicit overrides and
    the preset with the same task / seed / demo (both with ``short`` appended)."""
    method = _method(preset)
    identity = [o for o in arm if o.split("=", 1)[0] in _RUN_IDENTITY]
    explicit = _compose(BASE[method], tuple(arm + short))
    from_preset = _compose(BASE[method], tuple([f"+experiment={preset}"] + identity + short))
    return _differences(explicit, from_preset)


@pytest.mark.parametrize("case", sorted(CASES))
def test_preset_composes_like_the_explicit_overrides_of_its_arm(case):
    preset, arm, short = CASES[case]
    assert compare_case(preset, arm, short) == CASE_DIFFERENCES.get(case, {})


# --------------------------------------------------------------------------
# training.warmstart_reward_offset in SerialRunner
# --------------------------------------------------------------------------


class _RecordingBuffer:
    def __init__(self):
        self.rows = []

    def add(self, **row):
        self.rows.append(row)

    def __len__(self):
        return len(self.rows)


def _write_demo(path: Path, *, dsrl: bool, reward_convention=None):
    """A 3-step demo with the recorder's LIBERO rewards (0, 0, +1)."""
    payload = {
        "obs.state": np.zeros((3, 8), dtype=np.float32),
        "next_obs.state": np.ones((3, 8), dtype=np.float32),
        "rewards": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "dones": np.array([False, False, True]),
    }
    if dsrl:
        payload["noise_mean"] = np.zeros((3, 32), dtype=np.float32)
    else:
        payload["discrete_idx"] = np.array([1, 2, 3], dtype=np.int64)
    if reward_convention is not None:
        payload["reward_convention"] = np.asarray(reward_convention)
    np.savez(path, **payload)


def _demo_rewards(tmp_path: Path, *, dsrl: bool, convention, offset) -> list:
    from anchorq.rollouts.dsrl_rollout_worker import DSRLRolloutWorker
    from anchorq.runners.serial_runner import SerialRunner

    stem = tmp_path / "task3_ep0"
    _write_demo(Path(f"{stem}{'_noise' if dsrl else '_raw'}.npz"), dsrl=dsrl, reward_convention=convention)
    runner = SerialRunner.__new__(SerialRunner)
    runner.buffer = _RecordingBuffer()
    runner.algorithm = None
    runner.rollout_worker = DSRLRolloutWorker.__new__(DSRLRolloutWorker) if dsrl else SimpleNamespace()
    runner.warmstart_demo_path = str(stem)
    runner.warmstart_reward_offset = offset
    runner._warmstart_rebuild_candidate_bank = False
    runner._dinov2_model = None
    runner._dinov2_processor = None
    runner._dino_image_keys = ["observation/image"]
    runner._pi0_wrapper = None
    runner._load_warmstart_demo()
    assert len(runner.buffer) == 3
    return [row["reward"] for row in runner.buffer.rows]


@pytest.mark.parametrize("dsrl", [False, True], ids=["anchorq", "dsrl"])
@pytest.mark.parametrize(
    "convention, offset, expected",
    [
        (None, None, [-1.0, -1.0, 0.0]),  # no key: recorded LIBERO rewards, shifted
        ("libero_raw", None, [-1.0, -1.0, 0.0]),
        ("env_shifted", None, [0.0, 0.0, 1.0]),
        (None, 0.0, [0.0, 0.0, 1.0]),  # the hard-10 presets: as recorded
        ("libero_raw", 0.0, [0.0, 0.0, 1.0]),
        ("env_shifted", -1.0, [-1.0, -1.0, 0.0]),  # an explicit offset ignores the key
        ("unknown", 0.5, [0.5, 0.5, 1.5]),
    ],
)
def test_demo_reward_offset(tmp_path, dsrl, convention, offset, expected):
    assert _demo_rewards(tmp_path, dsrl=dsrl, convention=convention, offset=offset) == expected


def test_unknown_reward_convention_needs_an_explicit_offset(tmp_path):
    with pytest.raises(ValueError, match="reward_convention"):
        _demo_rewards(tmp_path, dsrl=True, convention="unknown", offset=None)


class _NullEvaluationWorker:
    def __init__(self, **kwargs):
        pass


@pytest.mark.parametrize("value, expected", [(None, None), (0, 0.0), (0.0, 0.0), (-1, -1.0), (0.25, 0.25)])
def test_runner_accepts_null_or_a_number(value, expected):
    from anchorq.runners.serial_runner import SerialRunner

    runner = SerialRunner(
        env=None, eval_env=None, algorithm=None, buffer=None, actor=None,
        rollout_worker=SimpleNamespace(device="cpu"), evaluation_worker_class=_NullEvaluationWorker,
        warmstart_reward_offset=value,
    )
    assert runner.warmstart_reward_offset == expected
    assert expected is None or type(runner.warmstart_reward_offset) is float


@pytest.mark.parametrize("value", ["0.0", True, float("nan"), float("inf"), [0.0]])
def test_runner_rejects_anything_else(value):
    from anchorq.runners.serial_runner import SerialRunner

    with pytest.raises(ValueError, match="training.warmstart_reward_offset"):
        SerialRunner(
            env=None, eval_env=None, algorithm=None, buffer=None, actor=None,
            rollout_worker=None, warmstart_reward_offset=value,
        )


@pytest.mark.parametrize("script", ["train.py", "train_dsrl.py"])
def test_entry_script_checks_presets_first_and_passes_the_offset(script):
    tree = ast.parse((REPO_ROOT / "scripts" / script).read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    body = [n for n in main.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    assert ast.unparse(body[0]) == "_check_preset_overrides(cfg)"
    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "SerialRunner"
    ]
    assert len(calls) == 1
    keywords = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    assert keywords["warmstart_reward_offset"] == (
        "OmegaConf.select(cfg, 'training.warmstart_reward_offset', default=None)"
    )
    assert keywords["log_checkpoint_artifacts"] == (
        "bool(OmegaConf.select(cfg, 'logging.log_checkpoint_artifacts', default=False))"
    )
    assert keywords["evaluations_path"] == "os.path.join(os.path.dirname(save_dir), 'evaluations.csv')"


@pytest.mark.parametrize(
    "path, function", [("anchorq/utils/training_utils.py", "setup_training"), ("scripts/train_dsrl.py", "setup_dsrl_training")]
)
def test_setup_starts_the_run_record_next_to_the_checkpoints(path, function):
    """scripts/export_local_curves.py pairs the config.yaml that start_run_record
    writes with the evaluations.csv next to checkpoints/ (DSRL moves its output
    directory away from Hydra's before it creates checkpoints/)."""
    tree = ast.parse((REPO_ROOT / path).read_text())
    (setup,) = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function]
    statements = [ast.unparse(node) for node in setup.body]
    moves = [i for i, s in enumerate(statements) if s.startswith("output_dir = ")]
    (save_dir,) = [i for i, s in enumerate(statements) if s == "save_dir = f'{output_dir}/checkpoints'"]
    (record,) = [i for i, s in enumerate(statements) if s == "start_run_record(cfg, output_dir)"]
    assert moves and max(moves) < save_dir < record
    assert not any("output_dir =" in s for s in statements[save_dir + 1:])


def test_eval_script_checks_presets_first():
    tree = ast.parse((REPO_ROOT / "scripts" / "eval_frs_candidate_q.py").read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    body = [n for n in main.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    assert ast.unparse(body[0]) == "_check_preset_overrides(cfg)"


@pytest.mark.parametrize("script", ["train.py", "train_dsrl.py"])
def test_interrupted_training_exits_with_status_130(script):
    """Ctrl-C saves the 'interrupted' checkpoint, cleans up and exits with status
    130, not 0: scripts/reproduce/launch.py marks a run DONE on exit status 0."""
    tree = ast.parse((REPO_ROOT / "scripts" / script).read_text())
    (function,) = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(h, ast.ExceptHandler) and ast.unparse(h.type) == "KeyboardInterrupt" for h in ast.walk(node)
        )
    ]
    (handler,) = [
        h for h in ast.walk(function) if isinstance(h, ast.ExceptHandler) and ast.unparse(h.type) == "KeyboardInterrupt"
    ]
    statements = [ast.unparse(node) for node in handler.body]
    assert "save_checkpoint(algorithm, save_dir, 'interrupted')" in statements
    assert statements[-1] == "interrupted = True"
    assert ast.unparse(function.body[-1]) == "if interrupted:\n    sys.exit(130)"


def test_checkpoint_artifacts_are_opt_in():
    for method, base in BASE.items():
        assert _compose(base)["logging.log_checkpoint_artifacts"] is False
        assert _compose(base, as_dsrl_run=method == "dsrl")["logging.log_checkpoint_artifacts"] is False
    assert _compose(BASE["dsrl"], ("logging.log_checkpoint_artifacts=true",), as_dsrl_run=True)[
        "logging.log_checkpoint_artifacts"
    ] is True


class _RecordingLogger:
    exp_name = "run"

    def __init__(self):
        self.artifacts = []

    def log_artifact(self, **kwargs):
        self.artifacts.append(kwargs)


class _SavingAlgorithm:
    def save(self, path):
        Path(path, "critics.pt").write_bytes(b"")


@pytest.mark.parametrize("upload", [False, True])
def test_runner_uploads_checkpoints_only_when_asked(tmp_path, upload):
    from anchorq.runners.serial_runner import SerialRunner

    kwargs = {"log_checkpoint_artifacts": True} if upload else {}  # the default is off
    logger = _RecordingLogger()
    runner = SerialRunner(
        env=None, eval_env=None, algorithm=_SavingAlgorithm(), buffer=None, actor=None,
        rollout_worker=SimpleNamespace(device="cpu"), evaluation_worker_class=_NullEvaluationWorker,
        logger=logger, save_dir=str(tmp_path / "checkpoints"), **kwargs,
    )
    runner._save_checkpoint(tag=10000, metadata={"env_steps": 10000})
    runner._save_checkpoint(tag="final")
    assert (tmp_path / "checkpoints" / "10000" / "critics.pt").is_file()
    assert (tmp_path / "checkpoints" / "final" / "critics.pt").is_file()
    if upload:
        assert [(a["path"], a["name"], a["type"], a["aliases"]) for a in logger.artifacts] == [
            (str(tmp_path / "checkpoints" / "10000"), "run-10000", "checkpoint", ["latest", "rollout-10000"]),
            (str(tmp_path / "checkpoints" / "final"), "run-final", "checkpoint", ["latest", "final"]),
        ]
    else:
        assert logger.artifacts == []


class _FailingLogger(_RecordingLogger):
    def log_artifact(self, **kwargs):
        raise ValueError("Artifact name is longer than 128 characters")


def test_runner_reports_a_failed_checkpoint_upload(tmp_path):
    from loguru import logger as loguru_logger

    from anchorq.runners.serial_runner import SerialRunner

    runner = SerialRunner(
        env=None, eval_env=None, algorithm=_SavingAlgorithm(), buffer=None, actor=None,
        rollout_worker=SimpleNamespace(device="cpu"), evaluation_worker_class=_NullEvaluationWorker,
        logger=_FailingLogger(), save_dir=str(tmp_path / "checkpoints"), log_checkpoint_artifacts=True,
    )
    messages = []
    sink = loguru_logger.add(messages.append, level="WARNING")
    try:
        runner._save_checkpoint(tag=10000)  # must not raise
    finally:
        loguru_logger.remove(sink)
    assert (tmp_path / "checkpoints" / "10000" / "critics.pt").is_file()
    assert any("Could not log checkpoint 10000 as a W&B artifact" in str(m) for m in messages)


# --------------------------------------------------------------------------
# Entry-script guards (run the real scripts; they fail before loading a model)
# --------------------------------------------------------------------------

# Runtime dependencies that need extra setup (as in test_imports.py): if one is
# missing, the guard checks are skipped instead of failed.
OPTIONAL_RUNTIME = ("bddl", "flax", "jax", "jaxlib", "libero", "mujoco", "openpi", "openpi_client", "robosuite")
_MARKER = "@@PRESET_GUARD@@"
_CHILD = r"""
import builtins, json, runpy, sys

script, marker, argv = json.loads(sys.argv[1])
# The first ``import libero.libero`` asks whether to use a custom dataset folder.
builtins.input = lambda *args, **kwargs: "n"
sys.argv = [script, *argv]
try:
    runpy.run_path(script, run_name="__main__")
except ModuleNotFoundError as exc:
    print(marker + json.dumps({"missing": exc.name}), flush=True)
    raise SystemExit(0)
"""

# case -> (script, overrides, expected message, demo file to create)
GUARD_CASES = {
    "train_rejects_dsrl_preset": (
        "train.py", ["+experiment=dsrl_libero15", "env.task_id=79", "training.seed=0"],
        "+experiment=dsrl_libero15 is a DSRL preset: run it with scripts/train_dsrl.py", None),
    "train_lists_unset_values": (
        "train.py", ["+experiment=anchorq_hard10"],
        "required config values are not set: env.task_id, training.seed, training.warmstart_demo_path",
        None),
    "train_needs_the_demo_file": (
        "train.py", ["+experiment=anchorq_hard10", "env.task_id=3", "training.seed=0",
                     "training.warmstart_demo_path={tmp}/missing/task3_ep0"],
        "missing/task3_ep0_raw.npz does not exist", None),
    "train_accepts_a_complete_command": (
        "train.py", ["+experiment=anchorq_hard10", "env.task_id=3", "training.seed=0",
                     "training.warmstart_demo_path={tmp}/demos/task3_ep0", "training.num_rollouts=0"],
        "training.num_rollouts must be > 0", "demos/task3_ep0_raw.npz"),
    "train_dsrl_rejects_anchorq_preset": (
        "train_dsrl.py", ["+experiment=anchorq_libero15", "env.task_id=79", "training.seed=0"],
        "+experiment=anchorq_libero15 is an AnchorQ preset: run it with scripts/train.py", None),
    "train_dsrl_lists_unset_values": (
        "train_dsrl.py", ["+experiment=dsrl_libero15", "env.task_id=79"],
        "required config values are not set: training.seed.", None),
    "train_dsrl_needs_the_demo_file": (
        "train_dsrl.py", ["+experiment=dsrl_hard10", "env.task_id=3", "training.seed=0",
                          "training.warmstart_demo_path={tmp}/demos/task3_ep0"],
        "demos/task3_ep0_noise.npz does not exist", "demos/task3_ep0_raw.npz"),
    "eval_rejects_dsrl_preset": (
        "eval_frs_candidate_q.py", ["+experiment=dsrl_libero15", "env.task_id=79", "training.seed=0"],
        "+experiment=dsrl_libero15 is a DSRL preset; this script evaluates AnchorQ checkpoints", None),
    "eval_lists_unset_values": (
        "eval_frs_candidate_q.py", ["+experiment=anchorq_hard10", "training.load_dir={tmp}/checkpoints/50000"],
        "required config values are not set: env.task_id, training.seed, training.warmstart_demo_path",
        None),
    "eval_accepts_a_complete_command": (
        "eval_frs_candidate_q.py", ["+experiment=anchorq_libero15", "env.task_id=79", "training.seed=0"],
        "training.load_dir is required", None),
}


def _run_guard_case(case: str, root: Path):
    script, overrides, _, demo_file = GUARD_CASES[case]
    tmp = root / case
    tmp.mkdir()
    if demo_file:
        (tmp / demo_file).parent.mkdir(parents=True)
        (tmp / demo_file).write_bytes(b"")
    argv = [o.format(tmp=tmp) for o in overrides] + [
        f"hydra.run.dir={tmp}/run",
        "hydra.output_subdir=null",
    ]
    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES="",
        JAX_PLATFORMS="cpu",
        LIBERO_CONFIG_PATH=str(tmp / "libero_config"),
        PYTHONDONTWRITEBYTECODE="1",
        WANDB_MODE="disabled",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HYDRA_FULL_ERROR="1",
    )
    payload = json.dumps([str(REPO_ROOT / "scripts" / script), _MARKER, argv])
    return subprocess.run(
        [sys.executable, "-c", _CHILD, payload],
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=900,
    )


@pytest.fixture(scope="module")
def guard_results(tmp_path_factory):
    root = tmp_path_factory.mktemp("preset_guards")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {case: pool.submit(_run_guard_case, case, root) for case in GUARD_CASES}
        return {case: future.result() for case, future in futures.items()}


@pytest.mark.parametrize("case", sorted(GUARD_CASES))
def test_entry_script_guard(case, guard_results):
    proc = guard_results[case]
    for line in proc.stdout.splitlines():
        if line.startswith(_MARKER):
            missing = json.loads(line[len(_MARKER):])["missing"]
            if missing in OPTIONAL_RUNTIME:
                pytest.skip(f"the entry script needs {missing!r}, which is not installed here")
            pytest.fail(f"ModuleNotFoundError: {missing}")
    output = proc.stdout + proc.stderr
    message = GUARD_CASES[case][2]
    assert proc.returncode != 0 and message in output, (
        f"exit code {proc.returncode}; expected {message!r}.\n"
        f"stdout (tail):\n{proc.stdout[-3000:]}\nstderr (tail):\n{proc.stderr[-3000:]}"
    )
    if case.endswith("_accepts_a_complete_command"):
        assert "required config values" not in output and "does not exist" not in output
