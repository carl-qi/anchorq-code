from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from robotwin_benchmark.cartesian_anchors import CANDIDATE_LABELS, DIRECTION_LABELS
from robotwin_benchmark.observation_encoder import (
    DINO_MODEL_ID,
    DINO_MODEL_REVISION,
    ROBOT_STATE_NORMALIZATION,
)
from robotwin_benchmark.rl_training import (
    CANDIDATE_BANK_KEY,
    RLConfigurationError,
    _build_candidate_q,
    _libero_episode_metrics,
    _libero_metric_prefixes,
    _notify_episode_success,
    _target_contract,
    load_rl_training_config,
    make_cartesian_candidate_banks,
    make_critic_observation,
    resolve_execution_horizon,
    select_training_candidate_noise,
)
from robotwin_benchmark.types import CAMERA_NAMES, RobotObservation

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = BENCHMARK_ROOT / "configs"
MAIN_CONFIG = "rl_frs_candidate_q_product37_adabeta_adasigma_p10_500k_envsteps.yaml"
RL_CONFIGS = (MAIN_CONFIG,)


def _load(name: str):
    return load_rl_training_config(CONFIG_DIR / name)


def _variant(tmp_path: Path, name: str, mutate) -> Path:
    """Write a mutated copy of a shipped config and return its path."""
    source = yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))
    mutate(source)
    path = tmp_path / f"variant_{name}"
    path.write_text(yaml.safe_dump(source), encoding="utf-8")
    return path


def _anchor_only_mode(source) -> None:
    """Switch a config's algorithm to particle_mode 'none': the 37 anchors, no particles."""
    source["algorithm"].update(
        particle_mode="none",
        particle_count=0,
        particle_tilt_target=False,
        adaptive_beta_from_sigma_q=False,
        adaptive_sigma_from_sigma_q=False,
    )


def _small_critics(config, **overrides):
    """Shrink the critic ensemble so construction tests stay fast on CPU."""
    return replace(
        config,
        algorithm=replace(
            config.algorithm,
            num_critics=2,
            n_critics_to_sample=1,
            obs_feature_dim=8,
            noise_feature_dim=8,
            hidden_dim=8,
            **overrides,
        ),
    )


def _observation() -> RobotObservation:
    images = {
        name: np.full((12, 16, 3), index * 64, dtype=np.uint8)
        for index, name in enumerate(CAMERA_NAMES)
    }
    return RobotObservation(
        images=images,
        state=np.arange(14, dtype=np.float32),
        instruction="handover block",
    )


def test_shipped_rl_configs_are_the_documented_set():
    shipped = sorted(path.name for path in CONFIG_DIR.glob("rl_frs_candidate_q_*.yaml"))
    assert shipped == sorted(RL_CONFIGS)


@pytest.mark.parametrize("name", RL_CONFIGS)
def test_every_shipped_rl_config_loads_with_the_robotwin6_contract(name):
    config = _load(name)

    assert config.name == "robotwin-" + name.removeprefix("rl_").removesuffix(".yaml").replace("_", "-")
    assert config.task == "handover_block"
    assert config.environment_seed_start == 930000
    assert config.execution_horizon == 30
    assert config.algorithm.gamma == pytest.approx(0.999**30)
    assert config.anchors.mode == "bimanual_cartesian_ik_absolute_joint_reverse_flow"
    assert config.anchors.count == 37
    assert config.anchors.translation_step_m == pytest.approx(0.08)
    assert config.rollout.backend == "robotwin_native"
    assert config.rollout.num_envs == 4
    assert config.total_outer_steps % config.rollout.num_envs == 0
    assert config.evaluation.frequency == 2000
    assert config.evaluation.num_episodes == 25
    assert config.evaluation.environment_seed_start == 9000000
    assert config.output.checkpoint_every == 2000


def test_default_training_config_is_the_paper_anchorq_preset():
    from robotwin_benchmark.cli import DEFAULT_RL_CONFIG

    assert DEFAULT_RL_CONFIG.name == MAIN_CONFIG
    assert DEFAULT_RL_CONFIG.resolve() == (CONFIG_DIR / MAIN_CONFIG).resolve()
    config = load_rl_training_config(DEFAULT_RL_CONFIG)
    assert config.algorithm.particle_mode == "tilt"
    assert config.algorithm.adaptive_beta_from_sigma_q
    assert config.algorithm.adaptive_sigma_from_sigma_q


def test_anchor_only_mode_constructs_pooled_critics_without_priors(tmp_path):
    from anchorq.modules.frs_candidate_q import (
        FRSCandidateActor,
    )

    def mutate(source):
        _anchor_only_mode(source)
        source["algorithm"].update(
            pooled_critic_features=True,
            random_prior_functions=False,
            rpf_prior_scale=0.0,
        )

    config = _small_critics(
        load_rl_training_config(_variant(tmp_path, MAIN_CONFIG, mutate))
    )

    algorithm, actor, buffer = _build_candidate_q(
        config,
        action_horizon=2,
        latent_dim=3,
        device=torch.device("cpu"),
    )

    assert isinstance(actor, FRSCandidateActor)
    assert actor.num_actions == 37
    assert not actor.emit_noise_vector
    assert not actor.critics.random_prior_functions
    assert not hasattr(actor.critics, "prior_critics")
    assert actor.critics.pooled_critic_features
    assert algorithm.config.candidate_noise_target_samples == 0
    assert algorithm.config.particle_mode == "none"
    assert buffer.alpha == pytest.approx(0.5)
    assert buffer.gamma == pytest.approx(0.999**30)


def test_main_preset_constructs_the_adaptive_tilt_actor_with_random_priors():
    from anchorq.modules.frs_candidate_q import FRSParticleTiltActor

    config = _small_critics(_load(MAIN_CONFIG))

    algorithm, actor, buffer = _build_candidate_q(
        config,
        action_horizon=2,
        latent_dim=3,
        device=torch.device("cpu"),
    )

    assert isinstance(actor, FRSParticleTiltActor)
    assert actor.num_actions == 37
    assert actor.mode == "tilt"
    assert actor.num_particles == 10
    assert actor.include_center
    assert actor.particle_sigma == pytest.approx(0.3)
    assert actor.particle_temperature == pytest.approx(10.0)
    assert actor.adaptive_beta_from_sigma_q
    assert actor.adaptive_beta_sigma_floor == pytest.approx(0.001)
    assert actor.adaptive_sigma_from_sigma_q
    assert actor.sigma_min == pytest.approx(0.05)
    assert actor.sigma_max == pytest.approx(0.3)
    assert actor.eps_start == pytest.approx(1.0)
    assert actor.eps_end == pytest.approx(0.05)
    assert actor.eps_decay_steps == 5000
    assert actor.critics.random_prior_functions
    assert not actor.critics.pooled_critic_features
    assert actor.critics.rpf_prior_scale == pytest.approx(20.0)
    assert algorithm.particle_tilt_target
    assert algorithm.config.prior_beta_anneal_steps == 50000
    assert buffer.alpha == pytest.approx(0.5)
    assert _target_contract(config.algorithm) == (
        "random 1 of 2 target critics, then min (REDQ-style)"
    )


def test_target_contract_reports_the_shipped_redq_target():
    assert _target_contract(_load(MAIN_CONFIG).algorithm) == (
        "random 2 of 10 target critics, then min (REDQ-style)"
    )


def test_episode_success_hook_is_optional():
    _notify_episode_success(object())

    class WithHook:
        calls = 0

        def on_episode_success(self):
            self.calls += 1

    algorithm = WithHook()
    _notify_episode_success(algorithm)
    assert algorithm.calls == 1


def test_execution_horizon_falls_back_to_the_protocol():
    from types import SimpleNamespace

    protocol = SimpleNamespace(
        policy=SimpleNamespace(execution_horizon=50, action_chunk_size=50)
    )
    config = _load(MAIN_CONFIG)

    assert resolve_execution_horizon(config, protocol) == 30
    assert resolve_execution_horizon(replace(config, execution_horizon=None), protocol) == 50
    with pytest.raises(RLConfigurationError, match=r"exceeds the PI0\.5 chunk size"):
        resolve_execution_horizon(replace(config, execution_horizon=51), protocol)


def test_candidate_q_actor_controls_collection_from_first_transition():
    candidate_bank = torch.zeros((2, 37, 3, 1), dtype=torch.float16)
    for candidate_index in range(37):
        candidate_bank[:, candidate_index].fill_(candidate_index)
    observation = {CANDIDATE_BANK_KEY: candidate_bank}

    class FakeActor:
        def __init__(self):
            self._act_step = torch.zeros((), dtype=torch.long)

        def act(self, obs, deterministic=False):
            assert not deterministic
            self._act_step += 1
            return obs[CANDIDATE_BANK_KEY][:, 7].float(), None

    actor = FakeActor()
    selected, replay_actions, metrics = select_training_candidate_noise(
        actor,
        observation,
    )

    torch.testing.assert_close(selected, candidate_bank[:, 7].float())
    torch.testing.assert_close(replay_actions, candidate_bank[:, 7].float())
    assert actor._act_step.item() == 2
    # Row 7 is "L-x_R+x": reference row 6 = left index 1 ("-x"), right index 0.
    assert CANDIDATE_LABELS[7] == "L-x_R+x"
    expected = {"selected_base_fraction": 0.0}
    for arm, chosen in (("left", "-x"), ("right", "+x")):
        for label in DIRECTION_LABELS:
            expected[f"selected_{arm}_{label}_fraction"] = float(label == chosen)
    assert metrics == expected


def test_plain_vector_actor_uses_transition_indexed_epsilon(monkeypatch):
    from anchorq.modules.frs_candidate_q import (
        FRSCandidateActor,
    )

    class FakeCritics(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))

        def candidate_q_values(self, _obs, candidates):
            return candidates[..., 0, 0].float() + self.anchor * 0.0

    actor = FRSCandidateActor(
        FakeCritics(),
        num_actions=2,
        eps_start=1.0,
        eps_end=0.0,
        eps_decay_steps=4,
        emit_noise_vector=False,
    )
    candidate_bank = torch.zeros((4, 2, 1, 1), dtype=torch.float16)
    candidate_bank[:, 1] = 1.0

    monkeypatch.setattr(
        torch,
        "rand",
        lambda size, device=None: torch.tensor(
            [0.74, 0.49, 0.24, 0.0],
            device=device,
        ),
    )
    monkeypatch.setattr(
        torch,
        "randint",
        lambda high, size, device=None: torch.zeros(
            size,
            dtype=torch.long,
            device=device,
        ),
    )

    selected, replay_actions, _ = select_training_candidate_noise(
        actor,
        {CANDIDATE_BANK_KEY: candidate_bank},
    )

    # Serial LIBERO uses epsilons 0.75, 0.50, 0.25, 0.00 on transitions
    # 1..4. The first three lanes explore to row 0; the fourth takes row 1.
    assert selected[:, 0, 0].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert replay_actions.tolist() == [[0], [0], [0], [1]]
    assert replay_actions.dtype == torch.int64
    assert actor._act_step.item() == 4
    assert actor.current_epsilon() == pytest.approx(0.0)


def test_cartesian_candidate_bank_has_base_then_the_36_product_anchors():
    observations = [_observation(), _observation()]
    references = np.zeros((2, 36, 5, 14), dtype=np.float32)
    for lane in range(2):
        for anchor in range(36):
            references[lane, anchor, :, :3] = lane * 100 + anchor + 1

    class FakePolicy:
        action_chunk_size = 5
        noise_dim = 3

        def reverse_flow(self, repeated, flattened, *, num_steps):
            assert len(repeated) == 72
            assert all(item is observations[0] for item in repeated[:36])
            assert all(item is observations[1] for item in repeated[36:])
            assert flattened.shape == (72, 5, 14)
            assert num_steps == 10
            return flattened[:, :, :3]

    rng = np.random.default_rng(11)
    expected_rng = np.random.default_rng(11)
    bank = make_cartesian_candidate_banks(
        FakePolicy(),
        observations,
        references,
        rng,
        reverse_flow_steps=10,
    )

    assert len(CANDIDATE_LABELS) == 37
    assert CANDIDATE_LABELS[:3] == ("base", "L+x_R+x", "L+x_R-x")
    assert bank.shape == (2, 37, 5, 3)
    expected_base = expected_rng.standard_normal((2, 1, 5, 3), dtype=np.float32)
    np.testing.assert_array_equal(bank[:, :1], expected_base)
    np.testing.assert_array_equal(bank[:, 1:], references[:, :, :, :3])

    with pytest.raises(ValueError, match="Cartesian references must have shape"):
        make_cartesian_candidate_banks(
            FakePolicy(),
            observations,
            references[:, :12],
            rng,
            reverse_flow_steps=10,
        )


def test_critic_observation_carries_exact_candidate_bank(
    fake_observation_encoder,
):
    bank = np.random.default_rng(3).standard_normal((37, 5, 3), dtype=np.float32)
    observation = make_critic_observation(
        _observation(),
        bank,
        observation_encoder=fake_observation_encoder,
    )

    assert tuple(observation) == (
        "robot_state",
        "dino_embedding",
        CANDIDATE_BANK_KEY,
    )
    assert observation["robot_state"].shape == (14,)
    assert observation["dino_embedding"].shape == (6,)
    assert observation[CANDIDATE_BANK_KEY].shape == (37, 5, 3)
    assert observation[CANDIDATE_BANK_KEY].dtype == np.float16
    np.testing.assert_allclose(
        observation[CANDIDATE_BANK_KEY].astype(np.float32),
        bank,
        atol=1e-3,
    )


def test_episode_metrics_match_libero_episode_tracker_names():
    metrics = _libero_episode_metrics(
        [1.0, 0.0, 1.0],
        [True, False, True],
        window_size=2,
        total_chunk_steps=12,
        total_env_steps=600,
    )

    assert metrics == {
        "ep_avg_reward": pytest.approx(0.5),
        "ep_min_reward": pytest.approx(0.0),
        "ep_max_reward": pytest.approx(1.0),
        "success_rate": pytest.approx(0.5),
        "ep_overall_success_rate": pytest.approx(2.0 / 3.0),
        "ep_overall_reward": pytest.approx(2.0 / 3.0),
        "num_episodes": 3,
        "total_steps": 12,
        "total_env_steps": 600,
    }


def test_episode_metrics_wait_for_a_completed_episode():
    metrics = _libero_episode_metrics(
        [],
        [],
        window_size=8,
        total_chunk_steps=8,
        total_env_steps=400,
    )

    assert metrics == {}


def test_metric_prefixes_match_libero_warmup_split():
    assert _libero_metric_prefixes(can_train=False) == (
        "warmup/train",
        "warmup/buffer",
    )
    assert _libero_metric_prefixes(can_train=True) == ("train", "buffer")


def test_rl_config_rejects_vector_batch_straddling_learning_start(tmp_path):
    def mutate(source):
        source["algorithm"]["learning_starts"] = 1001

    with pytest.raises(RLConfigurationError, match="cannot straddle"):
        load_rl_training_config(_variant(tmp_path, MAIN_CONFIG, mutate))


def test_rl_config_rejects_checkpoint_boundary_between_vector_batches(tmp_path):
    def mutate(source):
        source["output"]["checkpoint_every"] = 2001

    with pytest.raises(RLConfigurationError, match="checkpoint_every"):
        load_rl_training_config(_variant(tmp_path, MAIN_CONFIG, mutate))


def test_rl_config_rejects_nonsemantic_anchor_count(tmp_path):
    def mutate(source):
        source["anchors"]["count"] = 13

    with pytest.raises(RLConfigurationError, match="must be 37"):
        load_rl_training_config(_variant(tmp_path, MAIN_CONFIG, mutate))


def test_rl_config_rejects_unsupported_particle_mode(tmp_path):
    def mutate(source):
        source["algorithm"]["particle_mode"] = "sample"

    with pytest.raises(RLConfigurationError, match="must be 'none' or 'tilt'"):
        load_rl_training_config(_variant(tmp_path, MAIN_CONFIG, mutate))


def test_rl_config_rejects_hidden_particles_in_anchor_only_mode(tmp_path):
    def mutate(source):
        _anchor_only_mode(source)
        source["algorithm"]["particle_count"] = 10

    with pytest.raises(RLConfigurationError, match="particle_count=0"):
        load_rl_training_config(_variant(tmp_path, MAIN_CONFIG, mutate))


def test_rl_config_rejects_adaptive_beta_in_anchor_only_mode(tmp_path):
    def mutate(source):
        _anchor_only_mode(source)
        source["algorithm"]["adaptive_beta_from_sigma_q"] = True

    with pytest.raises(RLConfigurationError, match="adaptive beta to be disabled"):
        load_rl_training_config(_variant(tmp_path, MAIN_CONFIG, mutate))


def test_rl_config_rejects_random_priors_with_pooled_critics(tmp_path):
    def mutate(source):
        source["algorithm"]["pooled_critic_features"] = True

    with pytest.raises(
        RLConfigurationError,
        match="pooled_critic_features=false",
    ):
        load_rl_training_config(_variant(tmp_path, MAIN_CONFIG, mutate))


@pytest.mark.parametrize(
    ("section", "key"),
    [
        (None, "total_env_steps"),
        ("anchors", "cardinal_count"),
        ("observation", "image_size"),
        ("rollout", "num_lanes"),
        ("evaluation", "episodes"),
        ("algorithm", "tilt_backup"),
        ("algorithm", "sample_per_cardinal"),
        ("algorithm", "particle_warmup_steps"),
        ("output", "save_every"),
    ],
)
def test_rl_config_rejects_unknown_keys(tmp_path, section, key):
    def mutate(source):
        (source if section is None else source[section])[key] = 1

    name = "training config" if section is None else section
    with pytest.raises(RLConfigurationError, match=rf"{name} has unknown key\(s\) \['{key}'\]"):
        load_rl_training_config(_variant(tmp_path, MAIN_CONFIG, mutate))


def test_rl_config_without_rollout_block_keeps_serial_compatibility(tmp_path):
    config = load_rl_training_config(
        _variant(tmp_path, MAIN_CONFIG, lambda source: source.pop("rollout"))
    )

    assert config.rollout.backend == "serial"
    assert config.rollout.num_envs == 1


def test_rl_config_without_evaluation_block_disables_periodic_eval(tmp_path):
    config = load_rl_training_config(
        _variant(tmp_path, MAIN_CONFIG, lambda source: source.pop("evaluation"))
    )

    assert config.evaluation.frequency == 0
    assert config.evaluation.num_episodes == 25


def test_rl_config_without_execution_horizon_uses_the_protocol(tmp_path):
    config = load_rl_training_config(
        _variant(tmp_path, MAIN_CONFIG, lambda source: source.pop("execution_horizon"))
    )

    assert config.execution_horizon is None


def test_product37_particle_robotwin6_500k_preset_matches_anchorq():
    config = _load(MAIN_CONFIG)

    assert config.total_outer_steps == 17000
    assert config.execution_horizon == 30
    assert config.total_outer_steps * config.execution_horizon == 510000
    assert config.total_outer_steps % config.rollout.num_envs == 0

    assert config.anchors.count == 37
    assert config.anchors.translation_step_m == pytest.approx(0.08)
    assert config.anchors.reverse_flow_steps == 10
    assert config.anchors.ik_num_seeds == 8
    assert config.anchors.ik_position_threshold_m == pytest.approx(0.005)
    assert config.anchors.ik_rotation_threshold == pytest.approx(0.05)
    assert config.rollout.backend == "robotwin_native"
    assert config.rollout.num_envs == 4

    assert config.observation.dinov2_model == DINO_MODEL_ID
    assert config.observation.dinov2_revision == DINO_MODEL_REVISION
    assert (
        config.observation.robot_state_normalization
        == ROBOT_STATE_NORMALIZATION
    )
    assert config.evaluation.frequency == 2000
    assert config.evaluation.num_episodes == 25
    assert config.evaluation.environment_seed_start == 9000000
    assert config.evaluation.record_video
    assert config.evaluation.video_episodes == 1
    assert config.evaluation.video_fps == 10
    assert config.output.checkpoint_every == 2000

    algorithm = config.algorithm
    assert algorithm.buffer_capacity == 50000
    assert algorithm.batch_size == 16
    assert algorithm.learning_starts == 1000
    assert algorithm.updates_per_step == 10
    assert algorithm.learning_rate == pytest.approx(0.0003)
    assert algorithm.gamma == pytest.approx(0.999**30)
    assert algorithm.tau == pytest.approx(0.005)
    assert algorithm.n_step == 1
    assert algorithm.prior_alpha == pytest.approx(0.5)
    assert algorithm.prior_beta_start == pytest.approx(0.4)
    assert algorithm.prior_beta_end == pytest.approx(1.0)
    assert algorithm.prior_beta_anneal_steps == 50000
    assert algorithm.num_critics == 10
    assert algorithm.n_critics_to_sample == 2
    assert algorithm.target_critic_reduction == "min"
    assert algorithm.critic_reduction == "mean"
    assert not algorithm.pooled_critic_features
    assert algorithm.random_prior_functions
    assert algorithm.rpf_prior_scale == pytest.approx(20.0)
    assert algorithm.eps_start == pytest.approx(1.0)
    assert algorithm.eps_end == pytest.approx(0.05)
    assert algorithm.eps_decay_steps == 5000
    assert algorithm.candidate_noise_sigma == pytest.approx(1.0)

    assert algorithm.particle_mode == "tilt"
    assert algorithm.particle_count == 10
    assert algorithm.particle_sigma == pytest.approx(0.3)
    assert algorithm.particle_temperature == pytest.approx(10.0)
    assert 1.0 / algorithm.particle_temperature == pytest.approx(0.1)
    assert algorithm.particle_include_center
    assert config.anchors.count * (algorithm.particle_count + 1) == 407
    assert algorithm.particle_tilt_target
    assert algorithm.adaptive_beta_from_sigma_q
    assert algorithm.adaptive_beta_sigma_floor == pytest.approx(0.001)
    assert algorithm.adaptive_sigma_from_sigma_q
    assert algorithm.sigma_min == pytest.approx(0.05)
    assert algorithm.sigma_max == pytest.approx(0.3)
