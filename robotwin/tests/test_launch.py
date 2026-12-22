"""Tests for scripts/launch.py and the runtime scripts it drives (CPU only).

The launcher is imported as a module. Its sweeps are compared with the paper's
commands, written out independently below. Scheduling is tested with fake
processes on a fake clock, and a few end-to-end tests start a stub in place of
runtime/run.sh to exercise the real process, log, DONE-marker, W&B-variable
and Ctrl-C handling. Nothing here needs Docker, a GPU or the simulator.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]  # robotwin/
REPO = ROOT.parent
RUNTIME = ROOT / "runtime"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look up their module while the class is built
    spec.loader.exec_module(module)
    return module


launch = _load_module("robotwin_launch", ROOT / "scripts" / "launch.py")
LaunchError = launch.LaunchError


@pytest.fixture(autouse=True)
def _without_launcher_environment(monkeypatch):
    """The launcher reads defaults such as ROBOTWIN_CHECKPOINT from the caller's environment; tests set their own."""
    for key in list(os.environ):
        if key.startswith(("ROBOTWIN_", "WANDB_")):
            monkeypatch.delenv(key)


# --------------------------------------------------------------------------- the paper's sweeps
# Written out from the paper's sweep definitions, independently of the launcher.

ROBOTWIN6 = (
    "handover_block",
    "handover_mic",
    "place_cans_plasticbox",
    "lift_pot",
    "place_can_basket",
    "move_can_pot",
)
BIMANUAL10 = (
    "handover_block",
    "handover_mic",
    "place_bread_skillet",
    "place_can_basket",
    "lift_pot",
    "pick_dual_bottles",
    "place_cans_plasticbox",
    "place_dual_shoes",
    "put_bottles_dustbin",
    "scan_object",
)
SELECTED10 = (
    "handover_block",
    "handover_mic",
    "move_can_pot",
    "move_stapler_pad",
    "open_microwave",
    "place_a2b_left",
    "place_bread_skillet",
    "place_can_basket",
    "put_bottles_dustbin",
    "scan_object",
)
EASY31 = (
    "adjust_bottle",
    "beat_block_hammer",
    "click_alarmclock",
    "click_bell",
    "dump_bin_bigbin",
    "grab_roller",
    "handover_mic",
    "lift_pot",
    "move_can_pot",
    "move_pillbottle_pad",
    "move_playingcard_away",
    "move_stapler_pad",
    "pick_diverse_bottles",
    "pick_dual_bottles",
    "place_a2b_left",
    "place_a2b_right",
    "place_bread_skillet",
    "place_burger_fries",
    "place_container_plate",
    "place_dual_shoes",
    "place_empty_cup",
    "place_fan",
    "place_mouse_pad",
    "place_object_stand",
    "place_phone_stand",
    "place_shoe",
    "press_stapler",
    "rotate_qrcode",
    "scan_object",
    "stamp_seal",
    "turn_switch",
)
ANCHORQ_CFG = "rl_frs_candidate_q_product37_adabeta_adasigma_p10_500k_envsteps.yaml"
DSRL_CFG = "rl_dsrl_kl_e32_500k_envsteps.yaml"
PROTOCOL = "protocol_model_card.yaml"
# sweep: (method, subcommand, config, task list, seed start, steps, lanes)
PAPER_SWEEPS = {
    "anchorq_robotwin6": ("anchorq", "train-frs-candidate-q", ANCHORQ_CFG, ROBOTWIN6, 930000, 17000, 4),
    "dsrl_bimanual10": ("dsrl", "train-dsrl", DSRL_CFG, BIMANUAL10, 930000, 50000, 8),
    "dsrl_selected10": ("dsrl", "train-dsrl", DSRL_CFG, SELECTED10, 930000, 50000, 8),
    "pi05_zeroshot_bimanual10": ("pi05_zeroshot", "evaluate", PROTOCOL, BIMANUAL10, 1930000, None, 8),
    "pi05_zeroshot_easy31": ("pi05_zeroshot", "evaluate", PROTOCOL, EASY31, 5930000, None, 8),
}
RUNS_PER_METHOD = {
    "anchorq": 24,
    "dsrl": 36,  # 5 + 4 suite tasks x 4 seeds
    "pi05_zeroshot": 32,  # 5 + 3 suite tasks x 4 seeds
}
IMAGE_CONFIGS = "/opt/frs-robotwin-benchmark/configs"


def paper_command(sweep, task, seed):
    """The paper's command of one run, with the launcher's run name and output directory."""
    _, subcommand, config, tasks, start, steps, lanes = PAPER_SWEEPS[sweep]
    name = f"{sweep}_{task}_s{seed}"
    scene_seed = start + tasks.index(task) * 100000 + seed * 10000
    if subcommand == "evaluate":
        text = (
            f"evaluate --protocol {IMAGE_CONFIGS}/{config} --tasks {task} --seed {seed} --run-name {name} "
            f"--seed-start 9000000 --runtime-seed {scene_seed} --split reproduction --episodes 25 "
            f"--num-envs {lanes}"
        )
    else:
        text = (
            f"{subcommand} --training-config {IMAGE_CONFIGS}/{config} --task {task} --seed {seed} "
            f"--run-name {name} --environment-seed-start {scene_seed} --steps {steps} --checkpoint-every 2000 "
            f"--rollout-backend robotwin_native --num-envs {lanes}"
        )
    return text.split() + ["--output-dir", "/artifacts"]


def plan_for(*argv, environ=None):
    args = launch.build_parser().parse_args([str(arg) for arg in argv])
    return launch.make_plan(args, environ={} if environ is None else environ)


def all_methods_plan(tmp_path, *extra):
    return plan_for("--method", *launch.METHODS, "--output-root", tmp_path, *extra)


# --------------------------------------------------------------------------- sweeps and commands


def test_task_lists_match_the_paper():
    assert launch.SUITE == ROBOTWIN6
    assert launch.BIMANUAL10 == BIMANUAL10
    assert launch.SELECTED10 == SELECTED10
    assert launch.EASY31 == EASY31
    assert launch.DEFAULT_SEEDS == (0, 1, 2, 3)
    assert launch.METHODS == tuple(RUNS_PER_METHOD)
    suite_positions = {
        name: [index for index, task in enumerate(sweep.tasks) if task in ROBOTWIN6]
        for name, sweep in launch.SWEEPS.items()
    }
    assert suite_positions["anchorq_robotwin6"] == [0, 1, 2, 3, 4, 5]
    assert suite_positions["dsrl_bimanual10"] == [0, 1, 3, 4, 6]
    assert suite_positions["dsrl_selected10"] == [0, 1, 2, 7]
    assert suite_positions["pi05_zeroshot_easy31"] == [6, 7, 8]


def test_sweeps_match_the_paper():
    assert set(launch.SWEEPS) == set(PAPER_SWEEPS)
    for name, (method, subcommand, config, tasks, start, steps, lanes) in PAPER_SWEEPS.items():
        sweep = launch.SWEEPS[name]
        assert (sweep.method, sweep.subcommand, sweep.config, sweep.tasks) == (method, subcommand, config, tasks)
        assert (sweep.seed_start, sweep.num_envs) == (start, lanes)
        if steps is None:
            assert not sweep.trains and sweep.episodes == 25
        else:
            assert sweep.trains and sweep.steps == steps and sweep.checkpoint_every == 2000
            assert sweep.env_steps_per_decision == (50 if method == "dsrl" else 30)
        assert sweep.config_file.is_file(), sweep.config_file


def test_budgets_in_env_steps():
    # 17,000 decisions of 30 env steps cover 500k; the 2.5M-step sweeps are read at 500k.
    assert launch.SWEEPS["anchorq_robotwin6"].steps * 30 == 510_000
    assert launch.SWEEPS["dsrl_selected10"].steps * 50 == 2_500_000
    for sweep in launch.SWEEPS.values():
        if sweep.trains:
            assert sweep.steps % sweep.num_envs == 0 and sweep.checkpoint_every % sweep.num_envs == 0


def _registry_tasks():
    """{task: {key: value}} from configs/task_registry.yaml (a flat two-level mapping)."""
    tasks, current = {}, None
    for line in (ROOT / "configs" / "task_registry.yaml").read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"  ([a-z0-9_]+):", line)
        if match:
            current = tasks.setdefault(match.group(1), {})
            continue
        match = re.fullmatch(r"    ([a-z_]+): (.*)", line)
        if match and current is not None:
            current[match.group(1)] = match.group(2).strip()
    return tasks


def test_every_task_is_a_supported_registry_task():
    registry = _registry_tasks()
    assert len(registry) == 50
    for sweep in launch.SWEEPS.values():
        for task in sweep.tasks:
            assert registry[task]["status"] == "supported", task
    # The base sweep covers the supported tasks with a published easy-mode success rate.
    published = sorted(task for task, keys in registry.items() if "published_easy_success" in keys)
    assert len(published) == 32
    assert tuple(task for task in published if registry[task]["status"] == "supported") == EASY31


def test_all_paper_runs_expand_to_the_paper_commands(tmp_path):
    plan = all_methods_plan(tmp_path)
    counts = {method: 0 for method in RUNS_PER_METHOD}
    for run in plan.runs:
        counts[run.sweep.method] += 1
        assert run.task in ROBOTWIN6
        assert list(run.command) == paper_command(run.sweep.name, run.task, run.seed), run.name
    assert counts == RUNS_PER_METHOD
    assert len(plan.runs) == sum(RUNS_PER_METHOD.values()) == 92
    assert len({run.name for run in plan.runs}) == len(plan.runs)


@pytest.mark.parametrize(
    "sweep, task, seed, flag, value",
    [
        ("anchorq_robotwin6", "lift_pot", 2, "--environment-seed-start", 1_250_000),
        ("anchorq_robotwin6", "move_can_pot", 3, "--environment-seed-start", 1_460_000),
        ("dsrl_selected10", "place_can_basket", 3, "--environment-seed-start", 1_660_000),
        ("dsrl_bimanual10", "place_cans_plasticbox", 1, "--environment-seed-start", 1_540_000),
        ("dsrl_selected10", "move_can_pot", 0, "--environment-seed-start", 1_130_000),
        ("pi05_zeroshot_bimanual10", "lift_pot", 0, "--runtime-seed", 2_330_000),
        ("pi05_zeroshot_easy31", "move_can_pot", 1, "--runtime-seed", 6_740_000),
    ],
)
def test_scene_seeds(tmp_path, sweep, task, seed, flag, value):
    method = PAPER_SWEEPS[sweep][0]
    runs = plan_for("--method", method, "--tasks", task, "--seeds", seed, "--output-root", tmp_path).runs
    (run,) = [run for run in runs if run.sweep.name == sweep]
    command = list(run.command)
    assert command[command.index(flag) + 1] == str(value)


def test_one_training_and_one_evaluation_command_in_full(tmp_path):
    plan = plan_for("--method", "anchorq", "pi05_zeroshot", "--tasks", "move_can_pot", "--seeds", "1",
                    "--output-root", tmp_path)
    by_sweep = {run.sweep.name: run for run in plan.runs}
    assert set(by_sweep) == {"anchorq_robotwin6", "pi05_zeroshot_easy31"}
    assert shlex.join(by_sweep["anchorq_robotwin6"].command) == (
        "train-frs-candidate-q --training-config "
        "/opt/frs-robotwin-benchmark/configs/rl_frs_candidate_q_product37_adabeta_adasigma_p10_500k_envsteps.yaml "
        "--task move_can_pot --seed 1 --run-name anchorq_robotwin6_move_can_pot_s1 "
        "--environment-seed-start 1440000 --steps 17000 --checkpoint-every 2000 "
        "--rollout-backend robotwin_native --num-envs 4 --output-dir /artifacts"
    )
    assert shlex.join(by_sweep["pi05_zeroshot_easy31"].command) == (
        "evaluate --protocol /opt/frs-robotwin-benchmark/configs/protocol_model_card.yaml "
        "--tasks move_can_pot --seed 1 --run-name pi05_zeroshot_easy31_move_can_pot_s1 "
        "--seed-start 9000000 --runtime-seed 6740000 --split reproduction --episodes 25 "
        "--num-envs 8 --output-dir /artifacts"
    )


def test_pooled_sweeps_cover_the_suite_once_or_twice(tmp_path):
    plan = all_methods_plan(tmp_path, "--seeds", "0")
    for method, twice in (
        ("dsrl", {"handover_block", "handover_mic", "place_can_basket"}),
        ("pi05_zeroshot", {"handover_mic", "lift_pot"}),
        ("anchorq", set()),
    ):
        tasks = [run.task for run in plan.runs if run.sweep.method == method]
        assert set(tasks) == set(ROBOTWIN6), method
        assert {task for task in tasks if tasks.count(task) == 2} == twice, method


def test_runs_go_seed_by_seed_and_into_their_own_directories(tmp_path):
    plan = plan_for("--method", "dsrl", "--output-root", tmp_path)
    assert [run.seed for run in plan.runs] == sorted(run.seed for run in plan.runs)
    first = plan.runs[0]
    assert first.name == "dsrl_bimanual10_handover_block_s0"
    assert first.run_dir == tmp_path / "dsrl_bimanual10" / "handover_block_s0"
    assert first.log_path == tmp_path / "logs" / "dsrl_bimanual10_handover_block_s0.log"
    assert first.group == "dsrl_bimanual10"
    assert len({run.run_dir for run in plan.runs}) == len(plan.runs)


def test_task_and_seed_selection(tmp_path):
    plan = plan_for("--method", "dsrl", "--tasks", "lift_pot,handover_mic", "--seeds", "2", "0",
                    "--output-root", tmp_path)
    assert [(run.sweep.name, run.task, run.seed) for run in plan.runs] == [
        ("dsrl_bimanual10", "handover_mic", 2),
        ("dsrl_bimanual10", "lift_pot", 2),
        ("dsrl_selected10", "handover_mic", 2),
        ("dsrl_bimanual10", "handover_mic", 0),
        ("dsrl_bimanual10", "lift_pot", 0),
        ("dsrl_selected10", "handover_mic", 0),
    ]
    assert [sweep.name for sweep in plan.sweeps] == ["dsrl_bimanual10", "dsrl_selected10"]
    assert plan.warnings == []


def test_all_tasks_and_tasks_outside_the_suite_warn(tmp_path):
    plan = plan_for("--method", "pi05_zeroshot", "--all-tasks", "--seeds", "0", "--output-root", tmp_path)
    assert len(plan.runs) == 10 + 31
    assert plan.warnings and "place_bread_skillet" in plan.warnings[0]
    (run,) = plan_for("--method", "dsrl", "--tasks", "scan_object", "--seeds", "0", "--output-root", tmp_path).runs[1:]
    assert run.sweep.name == "dsrl_selected10"
    assert run.command[run.command.index("--environment-seed-start") + 1] == str(930000 + 9 * 100000)


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--method", "anchorq", "--tasks", "scan_object"], "not in any sweep"),
        (["--method", "anchorq", "--tasks", "Lift-Pot"], "not a RoboTwin task name"),
        (["--method", "dsrl", "--tasks", "lift_pot", "--all-tasks"], "cannot be combined"),
        (["--method", "anchorq", "--seeds", "-1"], "--seeds"),
        (["--method", "anchorq", "--max-steps", "1002"], "divisible by 4"),
        (["--method", "anchorq", "dsrl", "--max-steps", "1004"], "divisible by 4 and 8"),
        (["--method", "dsrl", "--eval-every", "500"], "divisible by 8"),
        (["--method", "anchorq", "--max-steps", "0"], "at least 1"),
        (["--method", "pi05_zeroshot", "--max-steps", "1000"], "only applies to training"),
        (["--method", "pi05_zeroshot", "--eval-every", "1000"], "only applies to training"),
        (["--method", "anchorq", "--eval-episodes", "0"], "at least 1"),
        (["--method", "anchorq", "--group-prefix", "a/b"], "--group-prefix"),
        (["--method", "anchorq", "--no-wandb", "--offline"], "--no-wandb"),
        (["--method", "anchorq", "--checkpoint", "/nonexistent/checkpoint"], "not a directory"),
        (["--method", "anchorq", "--output-root", "/tmp/a:b"], "':'"),
    ],
)
def test_invalid_arguments(argv, message):
    with pytest.raises(LaunchError, match=re.escape(message)):
        plan_for(*argv)


def test_invalid_arguments_exit_with_status_2(capsys):
    assert launch.main(["--method", "anchorq", "--max-steps", "6", "--dry-run"]) == 2
    assert "divisible by 4" in capsys.readouterr().err
    with pytest.raises(SystemExit) as excinfo:
        launch.main(["--method", "nope"])
    assert excinfo.value.code == 2
    with pytest.raises(SystemExit) as excinfo:
        launch.main([])
    assert excinfo.value.code == 2


def test_smoke_overrides_follow_the_paper_arguments(tmp_path):
    (train,) = plan_for("--method", "anchorq", "--tasks", "lift_pot", "--seeds", "0", "--max-steps", "1200",
                        "--eval-every", "1200", "--eval-episodes", "4", "--output-root", tmp_path).runs
    paper = paper_command("anchorq_robotwin6", "lift_pot", 0)
    paper[paper.index("--steps") + 1] = "1200"
    assert list(train.command) == paper[:-2] + ["--eval-frequency", "1200", "--eval-episodes", "4"] + paper[-2:]
    (evaluation,) = plan_for("--method", "pi05_zeroshot", "--tasks", "move_can_pot", "--seeds", "0",
                             "--eval-episodes", "4", "--output-root", tmp_path).runs
    command = list(evaluation.command)
    assert command[command.index("--episodes") + 1] == "4" and "--eval-frequency" not in command


def test_checkpoint_is_mounted_and_passed(tmp_path):
    checkpoint = tmp_path / "pi05_robotwin"
    checkpoint.mkdir()
    plan = plan_for("--method", "dsrl", "pi05_zeroshot", "--tasks", "lift_pot", "--seeds", "0",
                    "--checkpoint", checkpoint, "--output-root", tmp_path / "out")
    train, evaluation = plan.runs[0], plan.runs[-1]
    assert train.sweep.trains and not evaluation.sweep.trains
    # Where the paper's commands put it: last for training, before --num-envs for evaluation.
    assert list(train.command[-4:]) == ["--checkpoint", "/checkpoint", "--output-dir", "/artifacts"]
    assert list(evaluation.command[-6:]) == [
        "--checkpoint", "/checkpoint", "--num-envs", "8", "--output-dir", "/artifacts",
    ]
    assert launch.run_environment(plan, train, 1)["ROBOTWIN_CHECKPOINT"] == str(checkpoint)
    # ROBOTWIN_CHECKPOINT is the default of --checkpoint.
    (run,) = plan_for("--method", "anchorq", "--tasks", "lift_pot", "--seeds", "0", "--output-root", tmp_path,
                      environ={"ROBOTWIN_CHECKPOINT": str(checkpoint)}).runs
    assert "/checkpoint" in run.command
    (run,) = plan_for("--method", "anchorq", "--tasks", "lift_pot", "--seeds", "0", "--output-root", tmp_path).runs
    assert "--checkpoint" not in run.command


def test_image_and_mount_source(tmp_path):
    plan = plan_for("--method", "anchorq", "--seeds", "0", "--output-root", tmp_path)
    assert plan.image == "anchorq-robotwin:latest"
    env = launch.run_environment(plan, plan.runs[0], 1)
    assert env["ROBOTWIN_BENCHMARK_IMAGE"] == "anchorq-robotwin:latest" and "ROBOTWIN_MOUNT_SOURCE" not in env
    plan = plan_for("--method", "anchorq", "--seeds", "0", "--output-root", tmp_path, "--mount-source",
                    environ={"ROBOTWIN_BENCHMARK_IMAGE": "mine:1"})
    env = launch.run_environment(plan, plan.runs[0], 1)
    assert env["ROBOTWIN_BENCHMARK_IMAGE"] == "mine:1" and env["ROBOTWIN_MOUNT_SOURCE"] == "1"
    assert plan_for("--method", "anchorq", "--image", "other:2", environ={"ROBOTWIN_BENCHMARK_IMAGE": "x"}).image == (
        "other:2"
    )


def test_help_and_list(capsys):
    with pytest.raises(SystemExit) as excinfo:
        launch.main(["--help"])
    assert excinfo.value.code == 0
    text = capsys.readouterr().out
    for method in launch.METHODS:
        assert method in text
    assert "examples:" in text and "--dry-run" in text and "robotwin/runtime/run.sh" in text
    assert launch.main(["--list"]) == 0
    text = capsys.readouterr().out
    for name in launch.SWEEPS:
        assert f"\n{name} (" in "\n" + text
    assert launch.main(["--list", "--method", "dsrl"]) == 0
    text = capsys.readouterr().out
    assert "dsrl_bimanual10" in text and "anchorq_robotwin6" not in text


# --------------------------------------------------------------------------- W&B and container names


def test_wandb_variables(tmp_path):
    plan = all_methods_plan(tmp_path, "--group-prefix", "repro1_")
    ids = set()
    for run in plan.runs:
        env = launch.run_environment(plan, run, 1)
        assert env["ROBOTWIN_ARTIFACTS"] == str(run.run_dir)
        assert env["ROBOTWIN_CONTAINER_NAME"] == run.container
        assert env["ROBOTWIN_WANDB_ENABLED"] == "1"
        assert env["ROBOTWIN_WANDB_GROUP"] == "repro1_" + run.sweep.name == run.group
        assert env["ROBOTWIN_WANDB_RUN_NAME"] == run.name
        assert re.fullmatch(r"robotwin-[0-9a-f]{20}", env["ROBOTWIN_WANDB_RUN_ID"])
        assert "WANDB_MODE" not in env and "ROBOTWIN_WANDB_PROJECT" not in env
        assert "WANDB_API_KEY" not in env  # credentials come from the caller's environment only
        ids.add(env["ROBOTWIN_WANDB_RUN_ID"])
    assert len(ids) == len(plan.runs)
    # Deterministic: the same plan gives the same IDs.
    again = all_methods_plan(tmp_path, "--group-prefix", "repro1_")
    assert [launch.run_environment(again, run, 1)["ROBOTWIN_WANDB_RUN_ID"] for run in again.runs] == [
        launch.run_environment(plan, run, 1)["ROBOTWIN_WANDB_RUN_ID"] for run in plan.runs
    ]


def test_restarted_training_runs_get_new_wandb_runs_evaluations_do_not(tmp_path):
    plan = plan_for("--method", "anchorq", "pi05_zeroshot", "--tasks", "lift_pot", "--seeds", "0",
                    "--output-root", tmp_path)
    train = next(run for run in plan.runs if run.sweep.trains)
    evaluation = next(run for run in plan.runs if not run.sweep.trains)
    train_ids = [launch.run_environment(plan, train, attempt)["ROBOTWIN_WANDB_RUN_ID"] for attempt in (1, 2, 3)]
    assert len(set(train_ids)) == 3
    assert train_ids[0] == launch.wandb_run_id(train.group, train.name, 1)
    eval_ids = {launch.run_environment(plan, evaluation, attempt)["ROBOTWIN_WANDB_RUN_ID"] for attempt in (1, 2)}
    assert eval_ids == {launch.wandb_run_id(evaluation.group, evaluation.name)}
    # A different group prefix gives different IDs, e.g. for a fresh sweep.
    assert launch.wandb_run_id("x_" + train.group, train.name, 1) != train_ids[0]


def test_wandb_options(tmp_path):
    plan = plan_for("--method", "anchorq", "--seeds", "0", "--output-root", tmp_path, "--offline",
                    "--wandb-project", "my-project", "--wandb-entity", "my-team")
    env = launch.run_environment(plan, plan.runs[0], 1)
    assert env["WANDB_MODE"] == "offline"
    assert env["ROBOTWIN_WANDB_PROJECT"] == "my-project" and env["ROBOTWIN_WANDB_ENTITY"] == "my-team"
    plan = plan_for("--method", "anchorq", "--seeds", "0", "--output-root", tmp_path, "--no-wandb")
    env = launch.run_environment(plan, plan.runs[0], 1)
    assert env["ROBOTWIN_WANDB_ENABLED"] == "0"
    assert not any(key.startswith("ROBOTWIN_WANDB_") and key != "ROBOTWIN_WANDB_ENABLED" for key in env)


def test_container_names_are_valid_and_unique(tmp_path):
    plan = all_methods_plan(tmp_path, "--all-tasks")
    names = [run.container for run in plan.runs]
    assert len(set(names)) == len(names)
    for name in names:
        # The pattern runtime/run.sh accepts for ROBOTWIN_CONTAINER_NAME.
        assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name), name
    other = all_methods_plan(tmp_path / "other", "--all-tasks")
    assert not set(names) & {run.container for run in other.runs}


def test_export_hints(tmp_path):
    plan = all_methods_plan(tmp_path, "--group-prefix", "g_", "--wandb-entity", "team")
    lines = launch.export_hints(plan)
    hints = {}
    for line in lines:
        match = re.search(r"--method (\S+)", line)
        if match:
            hints[match.group(1)] = line
    assert set(hints) == set(launch.METHODS)
    for method, line in hints.items():
        assert "scripts/export_wandb_curves.py team/anchorq-robotwin" in line
        assert "--suite robotwin6" in line and "--state finished" in line
        groups = re.findall(r"--group (\S+)", line)
        assert groups == ["g_" + name for name, spec in PAPER_SWEEPS.items() if spec[0] == method]
    assert "--env-steps-per-x 30" in hints["anchorq"] and "--duplicates" not in hints["anchorq"]
    assert "--env-steps-per-x 50" in hints["dsrl"] and "--duplicates all" in hints["dsrl"]
    assert "--kind constant" in hints["pi05_zeroshot"] and "--duplicates all" in hints["pi05_zeroshot"]
    assert lines[-1].strip() == (
        "python scripts/paper_tables.py --curves-dir results/my_curves --table robotwin --rule paper"
    )


def test_table_hint_uses_options_of_paper_tables(tmp_path):
    tool = REPO / "scripts" / "paper_tables.py"
    if not tool.is_file():
        pytest.skip("scripts/paper_tables.py is not in this checkout")
    result = subprocess.run([sys.executable, str(tool), "--help"], capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        pytest.skip(f"paper_tables.py --help failed here: {result.stderr[-300:]}")
    line = launch.export_hints(all_methods_plan(tmp_path))[-1]
    flags = re.findall(r"(--[a-z-]+)", line)
    assert flags == ["--curves-dir", "--table", "--rule"]
    for flag in flags:
        assert flag in result.stdout, flag


def test_export_hints_use_options_of_the_export_tool(tmp_path):
    tool = REPO / "scripts" / "export_wandb_curves.py"
    if not tool.is_file():
        pytest.skip("scripts/export_wandb_curves.py is not in this checkout")
    result = subprocess.run([sys.executable, str(tool), "--help"], capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        pytest.skip(f"export_wandb_curves.py --help failed here: {result.stderr[-300:]}")
    plan = all_methods_plan(tmp_path)
    used = {flag for line in launch.export_hints(plan) for flag in re.findall(r"(--[a-z-]+)", line)}
    used -= {"--curves-dir", "--table", "--rule"}  # paper_tables.py options
    for flag in sorted(used):
        assert flag in result.stdout, flag


# --------------------------------------------------------------------------- dry run and run state


def test_dry_run_prints_one_command_per_run_and_creates_nothing(tmp_path, capsys):
    root = tmp_path / "runs"
    assert launch.main(["--method", "anchorq", "dsrl", "--output-root", str(root), "--dry-run"]) == 0
    out, err = capsys.readouterr()
    lines = out.splitlines()
    plan = plan_for("--method", "anchorq", "dsrl", "--output-root", root)
    assert len(lines) == len(plan.runs) == 24 + 36
    for line, run in zip(lines, plan.runs):
        tokens = shlex.split(line)
        script = tokens.index(str(launch.RUN_SCRIPT))
        env = dict(token.split("=", 1) for token in tokens[:script])
        assert env == launch.run_environment(plan, run, 1)
        assert tokens[script + 1] == "<GPU>"
        assert tokens[script + 2:] == list(run.command)
    assert "dry run: 60 run(s) to start, 0 skipped" in err
    assert not root.exists()


def test_dry_run_summary_comes_after_the_commands_in_a_shared_log(tmp_path):
    # Redirected stdout is block-buffered; unflushed, the stderr summary landed inside a command line.
    env = {key: value for key, value in os.environ.items() if not key.startswith(("ROBOTWIN_", "WANDB_"))}
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "launch.py"), "--method", "anchorq", "dsrl",
         "--output-root", str(tmp_path / "runs"), "--dry-run"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120, env=env,
    )
    assert result.returncode == 0, result.stdout
    *lines, summary = result.stdout.splitlines()
    commands = [line for line in lines if not line.startswith("warning: ")]
    assert len(commands) == 60
    assert all(line.endswith(" --output-dir /artifacts") for line in commands)
    assert summary.startswith("dry run: 60 run(s) to start, 0 skipped")


def test_done_runs_are_skipped_unless_forced(tmp_path, capsys):
    plan = plan_for("--method", "anchorq", "--seeds", "0", "--output-root", tmp_path)
    launch.write_done_marker(plan.runs[0], 12.0)
    to_start, skipped, notes = launch.split_done(plan.runs)
    assert skipped == [plan.runs[0]] and to_start == plan.runs[1:] and notes == []
    assert launch.split_done(plan.runs, force=True)[0] == plan.runs
    assert launch.recorded_arguments(plan.runs[0].done_marker) == list(plan.runs[0].command)
    # Finished with other arguments: still skipped, with a note.
    (shorter,) = plan_for("--method", "anchorq", "--tasks", "handover_block", "--seeds", "0", "--max-steps", "400",
                          "--output-root", tmp_path).runs
    _, skipped, notes = launch.split_done([shorter])
    assert skipped == [shorter] and len(notes) == 1 and "different arguments" in notes[0]
    assert launch.main(["--method", "anchorq", "--seeds", "0", "--output-root", str(tmp_path), "--dry-run"]) == 0
    out, err = capsys.readouterr()
    assert len(out.splitlines()) == 5 and "1 skipped (DONE)" in err


def _process_with_args(*args):
    """A live process whose command line carries ``args``, like run.sh and its docker client."""
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *args], stdin=subprocess.DEVNULL)


def test_running_runs_are_not_started_again(tmp_path):
    runs = plan_for("--method", "anchorq", "--seeds", "0", "--output-root", tmp_path).runs[:3]
    alive = _process_with_args("--run-name", runs[1].name)
    try:
        runs[1].run_dir.mkdir(parents=True)
        runs[1].pid_file.write_text(f"{alive.pid}\n")
        assert launch.live_pid(runs[1]) == alive.pid
        for force in (False, True):
            to_start, skipped, notes = launch.split_done(runs, force=force)
            assert to_start == [runs[0], runs[2]] and skipped == []
            assert len(notes) == 1 and f"{runs[1].name} (pid {alive.pid})" in notes[0]
    finally:
        alive.kill()
        alive.wait()
    assert launch.live_pid(runs[1]) is None
    # A container that is still running (e.g. after the launcher was killed) counts as well.
    to_start, _, notes = launch.split_done(runs, containers={runs[2].container})
    assert to_start == runs[:2] and f"(container {runs[2].container})" in notes[0]


def test_a_reused_or_invalid_pid_does_not_block_the_run(tmp_path):
    (run,) = plan_for("--method", "anchorq", "--tasks", "lift_pot", "--seeds", "0", "--output-root", tmp_path).runs
    run.run_dir.mkdir(parents=True)
    for text in ("", "garbage\n", "0\n", "-5\n"):
        run.pid_file.write_text(text)
        assert launch.live_pid(run) is None
    if not Path("/proc/self/cmdline").exists():
        pytest.skip("checking the command line of a process needs /proc")
    other = _process_with_args("--run-name", "anchorq_robotwin6_lift_pot_s1")  # alive, but another run
    try:
        run.pid_file.write_text(f"{other.pid}\n")
        assert launch.live_pid(run) is None
    finally:
        other.kill()
        other.wait()


def test_attempts_are_counted(tmp_path):
    (run,) = plan_for("--method", "anchorq", "--tasks", "lift_pot", "--seeds", "0", "--output-root", tmp_path).runs
    assert launch.read_attempts(run) == 0
    launch.write_attempts(run, 1)
    launch.write_attempts(run, 2)
    assert launch.read_attempts(run) == 2 and run.attempts_file.read_text() == "2\n"
    run.attempts_file.write_text("junk")
    assert launch.read_attempts(run) == 0


# --------------------------------------------------------------------------- GPUs


def test_gpu_selection():
    assert launch.resolve_gpus(["0", "2,3"], {}, query=None) == ["0", "2", "3"]
    assert launch.resolve_gpus(None, {"CUDA_VISIBLE_DEVICES": "4,5"}) == ["4", "5"]
    assert launch.resolve_gpus(None, {}, query=lambda fields: [["0"], ["1"]]) == ["0", "1"]
    for requested, environ, query, message in [
        (["0", "0"], {}, None, "more than once"),
        (["GPU-1234"], {}, None, "not a GPU index"),
        (None, {"CUDA_VISIBLE_DEVICES": ""}, None, "empty"),
        (None, {}, lambda fields: None, "nvidia-smi is not available"),
    ]:
        with pytest.raises(LaunchError, match=message):
            launch.resolve_gpus(requested, environ, query=query)


def test_free_memory_warnings():
    rows = [["0", "81000"], ["1", "20000"]]
    warnings = launch.free_memory_warnings(["0", "1", "2"], 1, query=lambda fields: rows)
    assert len(warnings) == 2
    assert "GPU 1 has 19.5 GB free" in warnings[0] and "GPU 2 is not listed" in warnings[1]
    assert launch.free_memory_warnings(["0"], 1, query=lambda fields: None) == []


# --------------------------------------------------------------------------- scheduling (fake processes)


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.hooks = []  # called after every sleep

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        for hook in list(self.hooks):
            hook(self.now)


class FakeProcess:
    """Ends ``duration`` seconds after it starts; ``on_signal`` maps sig -> (delay, returncode)."""

    def __init__(self, clock, duration, returncode=0, on_signal=None):
        self.clock = clock
        self.end = clock() + duration
        self.returncode = returncode
        self.on_signal = on_signal or {}
        self.signals = []
        self.closed = None

    def poll(self):
        return self.returncode if self.clock() >= self.end else None

    def signal(self, sig):
        self.signals.append(sig)
        if sig in self.on_signal:
            delay, returncode = self.on_signal[sig]
            if self.clock() + delay < self.end:
                self.end, self.returncode = self.clock() + delay, returncode

    def close(self, returncode, elapsed):
        self.closed = (returncode, elapsed)


def make_scheduler(runs, gpus, jobs_per_gpu, behavior, **kwargs):
    clock = FakeClock()
    started, processes = [], {}

    def spawn(run, gpu):
        busy = sum(1 for name, g, _ in started if g == gpu and processes[name].poll() is None)
        assert busy < jobs_per_gpu, f"GPU {gpu} is over capacity"
        process = FakeProcess(clock, **behavior(run, gpu))
        started.append((run.name, gpu, clock()))
        processes[run.name] = process
        return process

    messages = []
    kwargs.setdefault("poll_seconds", 1.0)
    scheduler = launch.Scheduler(
        runs, gpus, jobs_per_gpu, spawn=spawn, clock=clock, sleep=clock.sleep, say=messages.append, **kwargs
    )
    return scheduler, started, processes, clock, messages


def suite_runs(tmp_path, method="anchorq", seeds=("0",)):
    return plan_for("--method", method, "--seeds", *seeds, "--output-root", tmp_path).runs


def test_scheduler_runs_one_job_per_gpu_and_marks_them_done(tmp_path):
    runs = suite_runs(tmp_path)
    scheduler, started, processes, clock, _ = make_scheduler(
        runs, ["0", "1"], 1, lambda run, gpu: {"duration": 100}
    )
    assert scheduler.run() == 0
    assert [gpu for _, gpu, _ in started] == ["0", "1", "0", "1", "0", "1"]
    assert len(scheduler.finished) == 6 and not scheduler.failed and not scheduler.pending
    assert clock.now < 6 * 100
    for run in runs:
        marker = run.done_marker.read_text()
        assert marker.startswith("exit status 0 at ") and f"arguments: {shlex.join(run.command)}" in marker
        assert processes[run.name].closed[0] == 0


def test_failed_runs_get_no_done_marker(tmp_path):
    runs = suite_runs(tmp_path)
    scheduler, _, _, _, _ = make_scheduler(
        runs, ["0"], 1, lambda run, gpu: {"duration": 700, "returncode": 1 if run.task == "lift_pot" else 0}
    )
    assert scheduler.run() == 1
    assert [run.task for run, _ in scheduler.failed] == ["lift_pot"]
    assert not next(run for run in runs if run.task == "lift_pot").done_marker.exists()
    assert sum(run.done_marker.exists() for run in runs) == 5
    assert "Run the same command again" in "\n".join(scheduler.summary())


def test_quick_failures_take_a_gpu_out(tmp_path):
    runs = suite_runs(tmp_path)
    scheduler, started, _, _, messages = make_scheduler(
        runs, ["0", "1"], 1, lambda run, gpu: {"duration": 5, "returncode": 1 if gpu == "0" else 0}
    )
    assert scheduler.run() == 1
    assert [gpu for _, gpu, _ in started].count("0") == 2  # two quick failures, then no more runs
    assert scheduler.capacity["0"] == 0 and len(scheduler.finished) == 4
    assert any("no more runs start on it" in message for message in messages)


def test_forced_rerun_removes_the_old_marker_first(tmp_path):
    run = suite_runs(tmp_path)[0]
    launch.write_done_marker(run, 1.0)
    scheduler, _, _, _, _ = make_scheduler([run], ["0"], 1, lambda r, gpu: {"duration": 5, "returncode": 1})
    assert scheduler.run() == 1
    assert not run.done_marker.exists()


def test_stop_request_sends_sigint_and_marks_nothing_done(tmp_path):
    runs = suite_runs(tmp_path)
    scheduler, started, processes, clock, _ = make_scheduler(
        runs, ["0", "1"], 1, lambda run, gpu: {"duration": 10_000, "on_signal": {signal.SIGINT: (5, 1)}}
    )
    clock.hooks.append(lambda now: now >= 10 and not scheduler.stop_requests and scheduler.request_stop())
    assert scheduler.run() == 130
    assert len(started) == 2 and len(scheduler.interrupted) == 2 and len(scheduler.pending) == 4
    for name, _, _ in started:
        assert processes[name].signals == [signal.SIGINT]
    assert not any(run.done_marker.exists() for run in runs)


def test_repeated_stop_requests_escalate_to_sigkill(tmp_path):
    runs = suite_runs(tmp_path)[:1]
    scheduler, started, processes, clock, _ = make_scheduler(
        runs, ["0"], 1, lambda run, gpu: {"duration": 10_000, "on_signal": {signal.SIGKILL: (1, -9)}},
        stop_timeout=1000, kill_wait=1000,
    )
    clock.hooks.append(lambda now: now >= 10 and scheduler.stop_requests < 3 and scheduler.request_stop())
    assert scheduler.run() == 130
    assert processes[started[0][0]].signals == [signal.SIGINT, signal.SIGTERM, signal.SIGKILL]


def test_sigkill_also_kills_the_container(tmp_path, monkeypatch):
    killed = []
    monkeypatch.setattr(launch, "docker_kill", killed.append)
    (run,) = plan_for("--method", "anchorq", "--tasks", "lift_pot", "--seeds", "0", "--output-root", tmp_path).runs
    process = launch.RunProcess.__new__(launch.RunProcess)
    process.run = run
    process.popen = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True, stdin=subprocess.DEVNULL
    )
    try:
        process.signal(signal.SIGTERM)
        assert killed == []
        process.popen.wait(timeout=30)
        process.signal(signal.SIGKILL)  # the process group is gone; the container is still killed
        assert killed == [run.container]
    finally:
        if process.popen.poll() is None:
            process.popen.kill()
            process.popen.wait()


# --------------------------------------------------------------------------- end to end (stub run.sh)

# Stands in for runtime/run.sh: records its arguments and the launcher's variables,
# then exits with status 1 for seed 1 and 0 otherwise.
RECORDING_STUB = r"""
import json, os, sys
gpu, args = sys.argv[1], sys.argv[2:]
name = args[args.index("--run-name") + 1]
keys = [key for key in os.environ if key.startswith(("ROBOTWIN_", "WANDB_"))]
record = {"gpu": gpu, "args": args, "cwd": os.getcwd(), "env": {key: os.environ[key] for key in keys}}
with open(os.path.join(os.environ["STUB_OUT"], f"{name}.{record['env'].get('ROBOTWIN_WANDB_RUN_ID')}.json"), "w") as f:
    json.dump(record, f)
print("stub run", name, flush=True)
sys.exit(1 if args[args.index("--seed") + 1] == "1" else 0)
"""

# Waits for Ctrl-C like a run in the container, then exits with status 130.
SLEEPING_STUB = r"""
import os, sys, time
args = sys.argv[2:]
name = os.path.join(os.environ["STUB_OUT"], args[args.index("--run-name") + 1])
open(name + ".ready", "w").close()
try:
    time.sleep(60)
except KeyboardInterrupt:
    open(name + ".sigint", "w").close()
    print("stopping on SIGINT", flush=True)
    sys.exit(130)
sys.exit(0)
"""


def _stub_script(tmp_path, code, name):
    path = tmp_path / name
    path.write_text(f"#!{sys.executable}\n{code}", encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.fixture
def stub_env(monkeypatch, tmp_path):
    out = tmp_path / "stub_out"
    out.mkdir()
    monkeypatch.setenv("STUB_OUT", str(out))
    for key in list(os.environ):
        if key.startswith(("ROBOTWIN_", "WANDB_")):
            monkeypatch.delenv(key)
    monkeypatch.setattr(launch, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(launch, "nvidia_smi_query", lambda fields: None)
    return out


def _records(out, name):
    return [json.loads(path.read_text()) for path in sorted(out.glob(f"{name}.*.json"))]


def test_end_to_end_with_a_stub_run_script(stub_env, tmp_path, capsys):
    stub = _stub_script(tmp_path, RECORDING_STUB, "run.sh")
    root = tmp_path / "runs"
    argv = ["--method", "anchorq", "pi05_zeroshot", "--tasks", "lift_pot", "--seeds", "0", "1",
            "--output-root", str(root), "--gpus", "90", "91", "--skip-check", "--gpu-failure-limit", "0",
            "--run-script", str(stub)]
    assert launch.main(argv) == 1  # the seed-1 runs fail
    output = capsys.readouterr().out
    assert "Summary: 3 finished, 3 failed, 0 stopped, 0 not started" in output
    assert "scripts/export_wandb_curves.py ENTITY/anchorq-robotwin" in output
    plan = plan_for(*argv)
    for run in plan.runs:
        (record,) = _records(stub_env, run.name)
        assert record["gpu"] in ("90", "91") and record["args"] == list(run.command)
        assert record["cwd"] == str(REPO)
        env = record["env"]
        assert env["ROBOTWIN_ARTIFACTS"] == str(run.run_dir)
        assert env["ROBOTWIN_CONTAINER_NAME"] == run.container
        assert env["ROBOTWIN_BENCHMARK_IMAGE"] == "anchorq-robotwin:latest"
        assert env["ROBOTWIN_WANDB_ENABLED"] == "1" and env["ROBOTWIN_WANDB_GROUP"] == run.sweep.name
        assert env["ROBOTWIN_WANDB_RUN_ID"] == launch.wandb_run_id(
            run.group, run.name, 1 if run.sweep.trains else None
        )
        assert run.done_marker.is_file() == (run.seed == 0)
        assert launch.read_attempts(run) == 1 and not run.pid_file.exists()
        log = run.log_path.read_text()
        assert "attempt 1 on GPU" in log and f"stub run {run.name}" in log
        assert ("exit status 0 after" in log) == (run.seed == 0)

    # A second invocation starts only the unfinished runs, as attempt 2.
    assert launch.main(argv) == 1
    output = capsys.readouterr().out
    assert "3 run(s) to start, 3 skipped (finished earlier)" in output
    for run in plan.runs:
        records = _records(stub_env, run.name)
        if run.seed == 0:
            assert len(records) == 1
            continue
        assert launch.read_attempts(run) == 2 and run.log_path.read_text().count("attempt 2 on GPU") == 1
        ids = {record["env"]["ROBOTWIN_WANDB_RUN_ID"] for record in records}
        # The training run gets a new W&B run, the evaluation continues its own.
        assert len(records) == (2 if run.sweep.trains else 1) and len(ids) == len(records)
        if not run.sweep.trains:
            assert run.log_path.read_text().count("on GPU") == 2


def test_nothing_to_do_when_all_runs_are_done(stub_env, tmp_path, capsys):
    stub = _stub_script(tmp_path, RECORDING_STUB, "run.sh")
    argv = ["--method", "anchorq", "--tasks", "lift_pot", "--seeds", "0", "--output-root", str(tmp_path / "runs"),
            "--gpus", "90", "--skip-check", "--no-wandb", "--run-script", str(stub)]
    assert launch.main(argv) == 0
    (record,) = _records(stub_env, "anchorq_robotwin6_lift_pot_s0")
    assert record["env"]["ROBOTWIN_WANDB_ENABLED"] == "0" and "ROBOTWIN_WANDB_RUN_ID" not in record["env"]
    assert launch.main(argv) == 0
    output = capsys.readouterr().out
    assert "Nothing to do" in output and "export_wandb_curves" not in output


def test_launch_needs_an_executable_run_script(stub_env, tmp_path, capsys):
    script = tmp_path / "run.sh"
    script.write_text("#!/bin/sh\n")
    argv = ["--method", "anchorq", "--seeds", "0", "--output-root", str(tmp_path / "runs"), "--gpus", "0",
            "--skip-check", "--run-script", str(script)]
    assert launch.main(argv) == 2
    assert "is not an executable file" in capsys.readouterr().err


def test_preflight_checks_docker_the_image_and_the_wandb_key(stub_env, tmp_path, monkeypatch):
    plan = plan_for("--method", "anchorq", "--seeds", "0", "--output-root", tmp_path)
    monkeypatch.setattr(launch.shutil, "which", lambda name: None)
    with pytest.raises(LaunchError, match="docker not found"):
        launch.preflight(plan)
    monkeypatch.setattr(launch.shutil, "which", lambda name: "/usr/bin/docker")
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, fake_run.returncode, "sha256:abc\n", "")

    fake_run.returncode = 1
    monkeypatch.setattr(launch.subprocess, "run", fake_run)
    with pytest.raises(LaunchError, match="build it with robotwin/runtime/build.sh"):
        launch.preflight(plan)
    assert calls[-1] == ["docker", "image", "inspect", "--format", "{{.Id}}", "anchorq-robotwin:latest"]
    fake_run.returncode = 0
    with pytest.raises(LaunchError, match="WANDB_API_KEY is not set"):
        launch.preflight(plan)
    monkeypatch.setenv("WANDB_MODE", "offline")
    launch.preflight(plan)
    monkeypatch.delenv("WANDB_MODE")
    monkeypatch.setenv("WANDB_API_KEY", "x" * 40)
    launch.preflight(plan)
    launch.preflight(plan_for("--method", "anchorq", "--no-wandb", "--output-root", tmp_path))


def test_ctrl_c_stops_real_processes_cleanly(stub_env, tmp_path):
    stub = _stub_script(tmp_path, SLEEPING_STUB, "run.sh")
    plan = plan_for("--method", "anchorq", "--seeds", "0", "--output-root", tmp_path / "runs",
                    "--run-script", stub, "--no-wandb")
    runs = plan.runs[:3]
    started = time.monotonic()
    scheduler = launch.Scheduler(
        runs, ["90", "91"], 1, spawn=lambda run, gpu: launch.RunProcess(run, gpu, plan),
        poll_seconds=0.05, stop_timeout=30, say=lambda message: None,
    )

    def sleep(seconds):
        time.sleep(seconds)
        ready = [stub_env / f"{run.name}.ready" for run in runs[:2]]
        if all(path.exists() for path in ready) and not scheduler.stop_requests:
            pids = {entry.run.name: entry.process.pid for entry in scheduler.active}
            for run in runs[:2]:
                assert run.pid_file.read_text() == f"{pids[run.name]}\n"
                assert launch.live_pid(run) == pids[run.name]
            scheduler.request_stop()  # what Ctrl-C does
        assert time.monotonic() - started < 30, "the stub runs did not start or stop"

    scheduler.sleep = sleep
    assert scheduler.run() == 130
    assert scheduler.interrupted == runs[:2] and list(scheduler.pending) == runs[2:]
    for run in runs[:2]:
        assert (stub_env / f"{run.name}.sigint").exists()  # the run saw SIGINT
        assert not run.done_marker.exists() and not run.pid_file.exists()
        log = run.log_path.read_text()
        assert "stopping on SIGINT" in log and "exit status 130 after" in log
    assert not runs[2].log_path.exists()


# --------------------------------------------------------------------------- the launcher itself


def test_launcher_uses_only_the_standard_library_and_opens_no_sockets():
    tree = ast.parse((ROOT / "scripts" / "launch.py").read_text(encoding="utf-8"))
    modules, called = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            modules.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            called.add(node.func.attr)
    stdlib = getattr(sys, "stdlib_module_names", None)
    if stdlib is not None:
        assert modules <= set(stdlib) | {"__future__"}, modules - set(stdlib)
    assert not modules & {"socket", "socketserver", "http", "xmlrpc", "asyncio", "ssl"}
    # No method of a server socket is called (listening, accepting, serving).
    assert not called & {"listen", "accept", "bind", "serve_" + "forever"}


# --------------------------------------------------------------------------- runtime scripts


def _shell_tokens(path):
    text = path.read_text(encoding="utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    return text, code


def test_run_sh_publishes_no_ports_and_keeps_the_isolation_flags():
    text, code = _shell_tokens(RUNTIME / "run.sh")
    for forbidden in (r"(^|\s)-p(\s|$)", r"(^|\s)-P(\s|$)", r"--publish", r"--network", r"--net[ =]",
                      r"--privileged", r"--pid[ =]host", r"HF_HUB_OFFLINE=1"):
        assert not re.search(forbidden, code, re.MULTILINE), forbidden
    for required in ("--rm", "--init", '--user "${USER_ID}:${GROUP_ID}"', '--gpus "device=${GPU_INDEX}"', "--ipc=host",
                     '"${HF_CACHE}:/cache/huggingface"', '"${ARTIFACTS}:/artifacts"', "--env HF_TOKEN\n"):
        assert required in code, required
    # W&B variables (and the API key) only enter the container when W&B is enabled.
    case = code[code.index('case "${ROBOTWIN_WANDB_ENABLED:-}" in'):code.index("esac")]
    for variable in ("WANDB_API_KEY", "WANDB_BASE_URL", "ROBOTWIN_WANDB_GROUP", "ROBOTWIN_WANDB_RUN_ID"):
        assert f"--env {variable}" in case and code.count(f"--env {variable}") == 1
    assert "exec docker" in code


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_shell_scripts_parse_and_run_sh_checks_the_gpu_index():
    for script in ("run.sh", "build.sh"):
        path = RUNTIME / script
        assert os.access(path, os.X_OK), f"{script} is not executable"
        subprocess.run(["bash", "-n", str(path)], check=True)
    result = subprocess.run(["bash", str(RUNTIME / "run.sh"), "all", "policy-smoke"], capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 2 and "GPU_INDEX must be a non-negative integer" in result.stderr
    result = subprocess.run(["bash", str(RUNTIME / "run.sh")], capture_output=True, text=True, timeout=60)
    assert result.returncode == 2 and "usage:" in result.stderr


def _fake_docker(bin_dir):
    """A docker stand-in for PATH: knows one image and records the arguments of ``docker run``."""
    bin_dir.mkdir()
    fake = bin_dir / "docker"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "if sys.argv[1:3] == ['image', 'inspect']:\n"
        "    image_id = os.environ.get('FAKE_DOCKER_IMAGE_ID', '')\n"
        "    if image_id:\n"
        "        print(image_id)\n"
        "    sys.exit(0 if image_id else 1)\n"
        "with open(os.environ['FAKE_DOCKER_LOG'], 'w', encoding='utf-8') as log:\n"
        "    json.dump(sys.argv[1:], log)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)


def _pairs(argv):
    return set(zip(argv, argv[1:]))


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_run_sh_builds_the_docker_command(tmp_path):
    _fake_docker(tmp_path / "bin")
    log, home, out = tmp_path / "docker_run.json", tmp_path / "home", tmp_path / "out"
    checkpoint = tmp_path / "pi05_robotwin"
    checkpoint.mkdir()
    image_id = "ab" * 32
    base = {key: value for key, value in os.environ.items() if not key.startswith(("ROBOTWIN_", "WANDB_", "HF_"))}
    base.update(PATH=f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}", HOME=str(home),
                FAKE_DOCKER_LOG=str(log), FAKE_DOCKER_IMAGE_ID=f"sha256:{image_id}", ROBOTWIN_ARTIFACTS=str(out),
                WANDB_API_KEY="not-a-real-key")

    def run_sh(*args, **env):
        if log.exists():
            log.unlink()
        result = subprocess.run(["bash", str(RUNTIME / "run.sh"), *args], env={**base, **env},
                                capture_output=True, text=True, timeout=60)
        return result, json.loads(log.read_text(encoding="utf-8")) if log.exists() else None

    result, argv = run_sh("3", "policy-smoke", "--num-envs", "2")
    assert result.returncode == 0, result.stderr
    assert argv[0] == "run" and argv[-4:] == ["anchorq-robotwin:latest", "policy-smoke", "--num-envs", "2"]
    pairs = _pairs(argv)
    for pair in (("--user", f"{os.getuid()}:{os.getgid()}"), ("--gpus", "device=3"), ("--env", "HF_TOKEN"),
                 ("--volume", f"{out}:/artifacts"), ("--volume", f"{home}/.cache/huggingface:/cache/huggingface"),
                 ("--volume", f"{home}/.cache/anchorq-robotwin/compiler/{image_id}:/cache/compiler")):
        assert pair in pairs, pair
    assert {"--rm", "--init", "--ipc=host"} <= set(argv)
    assert not {"-p", "-P", "--publish", "--publish-all", "--network", "--net", "--privileged"} & set(argv)
    assert not any(arg.startswith(("--publish=", "--network=", "--net=")) for arg in argv)
    assert not any("WANDB" in arg for arg in argv), "W&B variables entered a container with W&B off"
    assert (out).is_dir() and (home / ".cache" / "anchorq-robotwin" / "compiler" / image_id).is_dir()

    result, argv = run_sh("0", "evaluate", ROBOTWIN_WANDB_ENABLED="1", ROBOTWIN_CHECKPOINT=str(checkpoint),
                          ROBOTWIN_CONTAINER_NAME="robotwin-test", ROBOTWIN_MOUNT_SOURCE="1")
    assert result.returncode == 0, result.stderr
    pairs = _pairs(argv)
    for pair in (("--gpus", "device=0"), ("--env", "WANDB_API_KEY"), ("--env", "ROBOTWIN_WANDB_RUN_ID"),
                 ("--env", "ROBOTWIN_WANDB_DIR=/artifacts/wandb"), ("--name", "robotwin-test"),
                 ("--volume", f"{checkpoint}:/checkpoint:ro"),
                 ("--volume", f"{REPO}/anchorq:/opt/anchorq-learning/anchorq:ro")):
        assert pair in pairs, pair
    assert not any("not-a-real-key" in arg for arg in argv), "the API key must not be on the command line"

    result, argv = run_sh("0", "policy-smoke", ROBOTWIN_CONTAINER_NAME="two words")
    assert result.returncode == 2 and argv is None
    result, argv = run_sh("0", "policy-smoke", FAKE_DOCKER_IMAGE_ID="")
    assert result.returncode == 2 and argv is None and "not found" in result.stderr


def _lock_value(text, *path):
    """A scalar from runtime.lock.yaml, following nested two-space indented keys."""
    lines, indent, start = text.splitlines(), 0, 0
    for key in path:
        pattern = re.compile(rf"^{' ' * indent}{re.escape(key)}:(.*)$")
        for index in range(start, len(lines)):
            match = pattern.match(lines[index])
            if match:
                value, start, indent = match.group(1).strip(), index + 1, indent + 2
                break
        else:
            raise KeyError(path)
    return value


def test_dockerfile_matches_the_runtime_lock():
    dockerfile = (RUNTIME / "Dockerfile").read_text(encoding="utf-8")
    lock = (RUNTIME / "runtime.lock.yaml").read_text(encoding="utf-8")
    base = f"{_lock_value(lock, 'base_image', 'reference')}@{_lock_value(lock, 'base_image', 'linux_amd64_digest')}"
    assert f"ARG BASE_IMAGE={base}\n" in dockerfile
    for arg, source in (("ROBOTWIN_REVISION", "robotwin"), ("LEROBOT_REVISION", "lerobot"),
                        ("CUROBO_REVISION", "curobo"), ("PYTORCH3D_REVISION", "pytorch3d")):
        assert f"ARG {arg}={_lock_value(lock, 'sources', source, 'revision')}\n" in dockerfile
    protocol = (ROOT / "configs" / "protocol_model_card.yaml").read_text(encoding="utf-8")
    for key in ("robotwin", "lerobot", "checkpoint"):
        lock_key = {"checkpoint": ("checkpoint", "revision")}.get(key, ("sources", key, "revision"))
        assert f"  {key}: {_lock_value(lock, *lock_key)}" in protocol


def test_image_puts_anchorq_on_the_path_without_installing_it():
    dockerfile = (RUNTIME / "Dockerfile").read_text(encoding="utf-8")
    code = "\n".join(line for line in dockerfile.splitlines() if not line.lstrip().startswith("#"))
    assert "COPY --from=anchorq " in code
    assert "/opt/anchorq-learning/anchorq" in code
    assert "PYTHONPATH=/opt/frs-robotwin-benchmark:/opt/anchorq-learning:/opt/robotwin" in code
    for line in code.splitlines():
        if "pip install" in line:
            assert "anchorq" not in line, line
    assert '"wandb==0.28.0"' in code and "HF_HUB_OFFLINE" not in code
    assert "EXPOSE" not in code
    build = (RUNTIME / "build.sh").read_text(encoding="utf-8")
    assert '--build-context "anchorq=${REPOSITORY_ROOT}/anchorq"' in build
    assert '"${BENCHMARK_ROOT}"' in build


def test_dockerignore_sends_only_the_package_into_the_build():
    lines = [line.strip() for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()]
    rules = [line for line in lines if line and not line.startswith("#")]
    assert rules[0] == "*"
    assert {rule[1:] for rule in rules if rule.startswith("!")} == {
        "pyproject.toml", "robotwin_benchmark", "configs", "runtime",
    }
    assert "**/__pycache__" in rules
