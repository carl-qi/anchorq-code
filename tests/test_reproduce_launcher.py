"""Tests for scripts/reproduce/launch.py (CPU only; no training is started).

The launcher is imported as a module. Planning, demo resolution and GPU
selection are tested directly, scheduling with fake processes on a fake clock.
A few end-to-end tests start tiny stub processes in place of the training
scripts (``--python "<python> -c <stub>"``) to exercise the real process,
log, DONE-marker and Ctrl-C handling.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look up their module while the class is built
    spec.loader.exec_module(module)
    return module


launch = _load_module("reproduce_launch", ROOT / "scripts" / "reproduce" / "launch.py")
LaunchError = launch.LaunchError

LIBERO15 = (13, 31, 35, 41, 43, 44, 49, 52, 69, 73, 74, 75, 78, 79, 81)
HARD10 = (1, 3, 18, 25, 36, 37, 49, 63, 69, 78)
PLANNED_PRESETS = {"anchorq_libero15", "anchorq_hard10", "dsrl_libero15", "dsrl_hard10"}


def plan_for(*argv):
    return launch.make_plan(launch.build_parser().parse_args([str(arg) for arg in argv]))


def demo_arg(run):
    values = [token.split("=", 1)[1] for token in run.command if token.startswith("training.warmstart_demo_path=")]
    return values[0] if values else None


def touch(directory, *names):
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_bytes(b"")


# --------------------------------------------------------------------------- job expansion


def test_suites_and_presets_match_the_paper():
    assert launch.SUITES == {"libero15": LIBERO15, "hard10": HARD10}
    assert launch.DEFAULT_SEEDS == (0, 1, 2, 3)
    assert set(launch.PRESETS) == PLANNED_PRESETS


def test_libero15_expands_to_tasks_times_seeds_seed_by_seed(tmp_path):
    plan = plan_for("--suite", "libero15", "--method", "anchorq", "--output-root", tmp_path)
    assert len(plan.runs) == 15 * 4
    assert [run.seed for run in plan.runs] == [seed for seed in (0, 1, 2, 3) for _ in LIBERO15]
    assert [run.task for run in plan.runs[:15]] == list(LIBERO15)
    assert len({run.name for run in plan.runs}) == 60
    assert len({run.run_dir for run in plan.runs}) == 60


def test_hard10_with_two_methods(tmp_path):
    demos = tmp_path / "demos"
    touch(demos, *(f"task{t}_ep0{suffix}" for t in HARD10 for suffix in ("_raw.npz", "_noise.npz")))
    plan = plan_for("--suite", "hard10", "--method", "anchorq", "--method", "dsrl", "--demo-dir", demos)
    assert len(plan.runs) == 2 * 10 * 4
    assert [preset.name for preset in plan.presets] == ["anchorq_hard10", "dsrl_hard10"]


def test_tasks_seeds_and_methods_subsets(tmp_path):
    plan = plan_for(
        "--suite", "libero15", "--method", "anchorq", "dsrl", "--tasks", "79", "13",
        "--seeds", "0,2", "--seeds", "2", "--output-root", tmp_path,
    )
    assert [(run.seed, run.preset.name, run.task) for run in plan.runs] == [
        (0, "anchorq_libero15", 79),
        (0, "anchorq_libero15", 13),
        (0, "dsrl_libero15", 79),
        (0, "dsrl_libero15", 13),
        (2, "anchorq_libero15", 79),
        (2, "anchorq_libero15", 13),
        (2, "dsrl_libero15", 79),
        (2, "dsrl_libero15", 13),
    ]


def test_command_of_one_run(tmp_path):
    plan = plan_for(
        "--suite", "libero15", "--method", "anchorq", "--tasks", "79", "--seeds", "0",
        "--output-root", tmp_path, "--python", "python3", "--max-decisions", "50000", "--offline",
        "--override", "eval.eval_num_episodes=5", "--group-prefix", "repro_",
    )
    (run,) = plan.runs
    assert run.command == (
        "python3",
        str(ROOT / "scripts" / "train.py"),
        "+experiment=anchorq_libero15",
        "env.task_id=79",
        "training.seed=0",
        "logging.wandb_group=repro_anchorq_libero15",
        "logging.wandb_name=anchorq_libero15_t79_s0",
        f"hydra.run.dir={tmp_path}/anchorq_libero15/t79_s0",
        "training.num_rollouts=50000",
        "logging.wandb_offline=true",
        "eval.eval_num_episodes=5",
    )
    assert run.name == "anchorq_libero15_t79_s0"
    assert run.run_dir == tmp_path / "anchorq_libero15" / "t79_s0"
    assert run.log_path == tmp_path / "logs" / "anchorq_libero15_t79_s0.log"
    assert run.done_marker == run.run_dir / "DONE"


def test_minimal_command_and_defaults(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    plan = plan_for("--suite", "libero15", "--method", "dsrl", "--tasks", "13", "--seeds", "3")
    (run,) = plan.runs
    assert run.command[0] == sys.executable
    assert run.command[1:] == (
        str(ROOT / "scripts" / "train_dsrl.py"),
        "+experiment=dsrl_libero15",
        "env.task_id=13",
        "training.seed=3",
        "logging.wandb_group=dsrl_libero15",
        "logging.wandb_name=dsrl_libero15_t13_s3",
        f"hydra.run.dir={ROOT}/outputs/reproduce/dsrl_libero15/t13_s3",
    )
    assert plan.output_root == launch.DEFAULT_OUTPUT_ROOT == ROOT / "outputs" / "reproduce"


def test_relative_paths_are_relative_to_the_current_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    plan = plan_for("--suite", "libero15", "--method", "anchorq", "--tasks", "13", "--seeds", "0",
                    "--output-root", "runs", "--python", "venv/bin/python")
    (run,) = plan.runs
    assert run.command[0] == str(tmp_path / "venv" / "bin" / "python")
    assert run.run_dir == tmp_path / "runs" / "anchorq_libero15" / "t13_s0"


def test_python_can_be_a_command(tmp_path):
    plan = plan_for("--suite", "libero15", "--method", "anchorq", "--tasks", "13", "--seeds", "0",
                    "--python", "uv run --no-sync python", "--output-root", tmp_path)
    assert plan.runs[0].command[:5] == ("uv", "run", "--no-sync", "python", str(ROOT / "scripts" / "train.py"))


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--tasks", "90"], "out of range"),
        (["--tasks", "x"], "not a non-negative integer"),
        (["--seeds", "-1"], "not a non-negative integer"),
        (["--max-decisions", "0"], "at least 1"),
        (["--group-prefix", "my group"], "--group-prefix"),
    ],
)
def test_invalid_values(tmp_path, argv, message):
    with pytest.raises(LaunchError, match=re.escape(message)):
        plan_for("--suite", "libero15", "--method", "anchorq", "--output-root", tmp_path, *argv)


def test_tasks_outside_the_split_warn(tmp_path):
    plan = plan_for("--suite", "libero15", "--method", "anchorq", "--tasks", "13", "3", "--output-root", tmp_path)
    assert len(plan.runs) == 2 * 4
    assert any("3 are not part of the libero15 split" in warning for warning in plan.warnings)


# --------------------------------------------------------------------------- presets and entry scripts


@pytest.mark.parametrize(
    "suite, method, preset, entry",
    [
        ("libero15", "anchorq", "anchorq_libero15", "train.py"),
        ("libero15", "dsrl", "dsrl_libero15", "train_dsrl.py"),
        ("hard10", "anchorq", "anchorq_hard10", "train.py"),
        ("hard10", "dsrl", "dsrl_hard10", "train_dsrl.py"),
    ],
)
def test_preset_and_entry_script(suite, method, preset, entry):
    (selected,) = launch.select_presets(suite, [method])
    assert selected.name == preset
    assert selected.entry == ROOT / "scripts" / entry
    assert selected.demo == (suite == "hard10")
    assert selected.demo_suffix == ("_noise.npz" if method == "dsrl" else "_raw.npz")
    assert selected.config_file == ROOT / "anchorq" / "configs" / "experiment" / f"{preset}.yaml"


def test_hard10_without_demos_exits_with_an_error(capsys):
    code = launch.main(["--suite", "hard10", "--method", "anchorq", "--dry-run"])
    assert code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error: anchorq_hard10: every run warm-starts from a recorded demo of its task" in captured.err


def test_unknown_method_is_an_argparse_error(capsys):
    with pytest.raises(SystemExit) as excinfo:
        launch.main(["--suite", "libero15", "--method", "ppo", "--dry-run"])
    assert excinfo.value.code == 2
    assert "invalid choice: 'ppo'" in capsys.readouterr().err


def test_every_preset_is_in_the_default_tables_of_paper_tables():
    """The export hints end with paper_tables.py without --methods: its default
    tables must show the curves of every preset."""
    tables = _load_module("paper_tables_for_launcher_tests", ROOT / "scripts" / "paper_tables.py")
    for suite, tasks in launch.SUITES.items():
        assert tables.SUITES[suite]["tasks"] == tuple(map(str, tasks))
    cells = {(suite, method) for spec in tables.TABLES.values() for suite in spec.suites for method in spec.rows}
    for preset in launch.PRESETS.values():
        assert preset.method in tables.METHODS, preset.name
        assert (preset.suite, preset.method) in cells, preset.name


TABLES = "  python scripts/paper_tables.py --curves-dir results/my_curves"


@pytest.mark.parametrize("offline", [False, True])
def test_export_hints_cover_wandb_and_the_run_directories(tmp_path, offline):
    demos = tmp_path / "demos"
    touch(demos, *(f"task{t}_ep0{suffix}" for t in HARD10 for suffix in ("_raw.npz", "_noise.npz")))
    plan = plan_for(
        "--suite", "hard10", "--method", "anchorq", "dsrl", "--demo-dir", demos, "--output-root", tmp_path / "my runs",
        "--group-prefix", "re_", "--dry-run", *(["--offline"] if offline else []),
    )
    lines = launch.export_hints(plan)
    wandb_lines = [line for line in lines if line.startswith("  python scripts/export_wandb_curves.py")]
    local_lines = [line for line in lines if line.startswith("  python scripts/export_local_curves.py")]
    assert len(local_lines) == 2 and len(wandb_lines) == (0 if offline else 2)
    assert [shlex.split(line) for line in local_lines] == [
        ["python", "scripts/export_local_curves.py", str(tmp_path / "my runs"), "--group", f"re_{preset}",
         "--suite", "hard10", "--method", method]
        for preset, method in (("anchorq_hard10", "anchorq"), ("dsrl_hard10", "dsrl"))
    ]
    tables = lines.index(TABLES)
    first_export = lines.index(local_lines[0] if offline else wandb_lines[0])
    assert first_export < tables  # the commands to run come first, in order
    if offline:
        assert "`wandb sync logs/wandb/*/wandb/offline-run-*`" in lines[-1]


def test_the_sync_hint_follows_the_wandb_directory(tmp_path):
    plan = plan_for("--suite", "libero15", "--method", "anchorq", "--offline", "--dry-run",
                    "--override", "logging.wandb_log_dir_base=/data/my wandb")
    assert "`wandb sync '/data/my wandb'/*/wandb/offline-run-*`" in launch.export_hints(plan)[-1]


@pytest.mark.parametrize("suite", ["libero15", "hard10"])
def test_one_table_command_shows_every_preset(tmp_path, suite):
    demos = tmp_path / "demos"
    touch(demos, *(f"task{t}_ep0{suffix}" for t in HARD10 for suffix in ("_raw.npz", "_noise.npz")))
    plan = plan_for("--suite", suite, "--method", "anchorq", "dsrl",
                    *(["--demo-dir", demos] if suite == "hard10" else []), "--dry-run")
    assert [line for line in launch.export_hints(plan) if "paper_tables.py" in line] == [TABLES]


def _hydra_package(text):
    """The ``# @package`` of a config, read like Hydra: only from the leading ``# @`` lines."""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if not re.match(r"#\s*@", line):
            return None
        match = re.fullmatch(r"#\s*@package\s+(\S+)", line)
        if match:
            return match.group(1)
    return None


def test_hydra_package_header_is_read_like_hydra():
    assert _hydra_package("\n# @package _global_\n# about this preset\ntraining: {}\n") == "_global_"
    assert _hydra_package("# about this preset\n# @package _global_\ntraining: {}\n") is None
    assert _hydra_package("training: {}\n") is None


@pytest.mark.skipif(not launch.EXPERIMENT_DIR.is_dir(), reason="the experiment presets are not in this tree yet")
def test_every_preset_has_a_global_config_file():
    missing = [preset.name for preset in launch.PRESETS.values() if not preset.config_file.is_file()]
    assert not missing, f"no {launch.EXPERIMENT_DIR}/<preset>.yaml for {missing}"
    # +experiment=<preset> must set top-level keys; Hydra reads the header only
    # before the first line that is not a '# @' directive.
    nested = [
        preset.name
        for preset in launch.PRESETS.values()
        if _hydra_package(preset.config_file.read_text(encoding="utf-8")) != "_global_"
    ]
    assert not nested, f"these presets must begin with '# @package _global_': {nested}"


# --------------------------------------------------------------------------- warm-start demos


def test_find_demo_stem_takes_the_lowest_episode_number(tmp_path):
    touch(
        tmp_path,
        "task3_ep10_raw.npz",
        "task3_ep2_raw.npz",
        "task3_ep10_noise.npz",
        "task3_ep1_noise.npz",
        "task31_ep0_raw.npz",
        "task3_ep0_raw.npz.bak",
        "task3_ep0.mp4",
        "task3_epx_raw.npz",
        "task3_ep0_extra_raw.npz",
    )
    (tmp_path / "task3_ep0_raw.npz").mkdir()  # not a file
    assert launch.find_demo_stem(tmp_path, 3, "_raw.npz") == tmp_path / "task3_ep2"
    assert launch.find_demo_stem(tmp_path, 3, "_noise.npz") == tmp_path / "task3_ep1"
    assert launch.find_demo_stem(tmp_path, 31, "_raw.npz") == tmp_path / "task31_ep0"
    assert launch.find_demo_stem(tmp_path, 1, "_raw.npz") is None
    assert launch.find_demo_stem(tmp_path / "missing", 3, "_raw.npz") is None


def test_find_demo_stem_with_several_suffixes_needs_all_files_of_one_episode(tmp_path):
    touch(tmp_path, "task3_ep0_raw.npz", "task3_ep1_noise.npz", "task3_ep10_raw.npz", "task3_ep10_noise.npz",
          "task3_ep2_raw.npz")
    both = ("_raw.npz", "_noise.npz")
    assert launch.find_demo_stem(tmp_path, 3, both) == tmp_path / "task3_ep10"
    assert launch.find_demo_stem(tmp_path, 3, ("_raw.npz",)) == tmp_path / "task3_ep0"
    assert launch.find_demo_stem(tmp_path, 1, both) is None


def test_demo_dir_picks_one_recording_per_task_for_all_methods(tmp_path):
    demos = tmp_path / "demos"
    touch(demos, "task1_ep0_raw.npz", "task1_ep0_noise.npz", "task3_ep10_raw.npz", "task3_ep2_raw.npz",
          "task3_ep10_noise.npz")
    plan = plan_for("--suite", "hard10", "--method", "anchorq", "dsrl", "--tasks", "1", "3", "--seeds", "0",
                    "--demo-dir", demos, "--output-root", tmp_path / "out")
    # ep2 of task 3 has no _noise.npz, so both methods take ep10.
    assert {(run.preset.name, run.task): demo_arg(run) for run in plan.runs} == {
        ("anchorq_hard10", 1): f"{demos}/task1_ep0",
        ("anchorq_hard10", 3): f"{demos}/task3_ep10",
        ("dsrl_hard10", 1): f"{demos}/task1_ep0",
        ("dsrl_hard10", 3): f"{demos}/task3_ep10",
    }
    assert plan.warnings == []
    # The demo override comes right after the launcher's own overrides.
    command = plan.runs[0].command
    assert command.index(f"training.warmstart_demo_path={demos}/task1_ep0") == command.index(
        next(token for token in command if token.startswith("hydra.run.dir="))
    ) + 1


def test_methods_launched_separately_get_the_same_recording(tmp_path):
    demos = tmp_path / "demos"
    # ep0's reverse-flow step (which writes _noise.npz) did not finish; ep2 is complete.
    touch(demos, "task3_ep0_raw.npz", "task3_ep2_raw.npz", "task3_ep2_noise.npz")
    for method in ("anchorq", "dsrl"):
        plan = plan_for("--suite", "hard10", "--method", method, "--tasks", "3", "--seeds", "0",
                        "--demo-dir", demos, "--output-root", tmp_path / "out")
        assert [demo_arg(run) for run in plan.runs] == [f"{demos}/task3_ep2"]
        assert plan.warnings == []


def test_task_without_a_complete_recording_falls_back_with_a_warning(tmp_path):
    demos = tmp_path / "demos"
    touch(demos, "task3_ep0_raw.npz", "task3_ep1_noise.npz")
    for method, episode in (("anchorq", 0), ("dsrl", 1)):
        plan = plan_for("--suite", "hard10", "--method", method, "--tasks", "3", "--seeds", "0",
                        "--demo-dir", demos, "--output-root", tmp_path / "out")
        assert [demo_arg(run) for run in plan.runs] == [f"{demos}/task3_ep{episode}"]
        (warning,) = plan.warnings
        assert f"task 3: no episode in {demos} has both task3_ep<K>_raw.npz and task3_ep<K>_noise.npz" in warning
        assert f"using task3_ep{episode} for {method}_hard10" in warning
    # Launched together, the methods need one episode with both files.
    with pytest.raises(LaunchError, match=re.escape("task 3 (anchorq_hard10, dsrl_hard10): no episode has both")):
        plan_for("--suite", "hard10", "--method", "anchorq", "dsrl", "--tasks", "3", "--demo-dir", demos)


def test_explicit_demo_overrides_the_demo_dir(monkeypatch, tmp_path):
    demos = tmp_path / "demos"
    touch(demos, "task1_ep0_raw.npz", "task3_ep0_raw.npz")
    touch(tmp_path / "mine", "best_raw.npz")
    monkeypatch.chdir(tmp_path)
    for flag in ("3=mine/best", "3=mine/best_raw.npz"):
        plan = plan_for("--suite", "hard10", "--method", "anchorq", "--tasks", "1", "3", "--seeds", "0",
                        "--demo-dir", "demos", "--demo", flag)
        assert {run.task: demo_arg(run) for run in plan.runs} == {
            1: f"{demos}/task1_ep0",
            3: f"{tmp_path}/mine/best",
        }


def test_explicit_demos_without_a_demo_dir(tmp_path):
    touch(tmp_path, "a_noise.npz", "b_noise.npz")
    plan = plan_for("--suite", "hard10", "--method", "dsrl", "--tasks", "1", "3", "--seeds", "0",
                    "--demo", f"1={tmp_path}/a", "--demo", f"3={tmp_path}/b", "--output-root", tmp_path / "out")
    assert [demo_arg(run) for run in plan.runs] == [f"{tmp_path}/a", f"{tmp_path}/b"]


def test_missing_demo_names_the_task_and_the_file_pattern(tmp_path):
    demos = tmp_path / "demos"
    touch(demos, "task1_ep0_raw.npz", "task1_ep0_noise.npz", "task3_ep0_raw.npz")
    with pytest.raises(LaunchError) as excinfo:
        plan_for("--suite", "hard10", "--method", "anchorq", "dsrl", "--tasks", "1", "3", "18",
                 "--demo-dir", demos)
    message = str(excinfo.value)
    for task in (3, 18):
        assert (
            f"task {task} (anchorq_hard10, dsrl_hard10): no episode has both files "
            f"{demos}/task{task}_ep<K>_raw.npz and {demos}/task{task}_ep<K>_noise.npz"
        ) in message
    assert "task 1 " not in message
    assert "scripts/frs_libero_mwe.py --task-id <T> --record-demo" in message
    with pytest.raises(LaunchError) as excinfo:
        plan_for("--suite", "hard10", "--method", "dsrl", "--tasks", "1", "3", "--demo-dir", demos)
    message = str(excinfo.value)
    assert f"task 3 (dsrl_hard10): no file {demos}/task3_ep<K>_noise.npz" in message
    assert "task 1 " not in message


def test_missing_explicit_demo_file(tmp_path):
    with pytest.raises(LaunchError, match=re.escape(f"--demo 3={tmp_path}/nope, but {tmp_path}/nope_raw.npz")):
        plan_for("--suite", "hard10", "--method", "anchorq", "--tasks", "3", "--demo", f"3={tmp_path}/nope")


def test_demo_presets_need_a_demo_source(tmp_path):
    with pytest.raises(LaunchError) as excinfo:
        plan_for("--suite", "hard10", "--method", "anchorq", "dsrl", "--output-root", tmp_path)
    message = str(excinfo.value)
    for text in ("anchorq_hard10, dsrl_hard10", "--demo-dir", "task<T>_ep<K>_raw.npz", "task<T>_ep<K>_noise.npz",
                 "--record-demo"):
        assert text in message


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--suite", "libero15", "--method", "anchorq", "--demo-dir", "{demos}"], "libero15 presets do not use"),
        (["--suite", "libero15", "--method", "anchorq", "--demo", "13=x"], "libero15 presets do not use"),
        (["--suite", "hard10", "--method", "dsrl", "--demo-dir", "{demos}/nope"], "is not a directory"),
        (["--suite", "hard10", "--method", "dsrl", "--tasks", "1", "--demo-dir", "{demos}", "--demo", "18=x"],
         "task(s) 18, which are not launched"),
        (["--suite", "hard10", "--method", "dsrl", "--demo", "3"], "expected TASK=STEM"),
        (["--suite", "hard10", "--method", "dsrl", "--demo", "3=a", "--demo", "3=b"], "task 3 is given twice"),
    ],
)
def test_demo_flag_errors(tmp_path, argv, message):
    demos = tmp_path / "demos"
    touch(demos, *(f"task{t}_ep0_noise.npz" for t in HARD10))
    with pytest.raises(LaunchError, match=re.escape(message)):
        plan_for(*[arg.format(demos=demos) for arg in argv])


# --------------------------------------------------------------------------- overrides and quoting


@pytest.mark.parametrize(
    "override, option",
    [
        ("env.task_id=3", "--tasks"),
        ("training.seed=1", "--seeds"),
        ("+experiment=anchorq_hard10", "--method"),
        ("hydra.run.dir=/x", "--output-root"),
        ("training.num_rollouts=5", "--max-decisions"),
        ("logging.wandb_offline=true", "--offline"),
        ("training.warmstart_demo_path=x", "--demo"),
        ("logging.wandb_group=g", "--group-prefix"),
        ("++logging.wandb_name=n", "derived from the preset, task and seed"),
    ],
)
def test_overrides_of_launcher_keys_are_rejected(override, option):
    with pytest.raises(LaunchError, match=re.escape(option)):
        launch.validate_overrides([override])


def test_other_overrides_pass_through():
    overrides = ["online_algorithm.particle_count=16", "+env.extra=1", "~eval.foo", "hydra.searchpath=[file:///x]"]
    assert launch.validate_overrides(overrides) == overrides
    with pytest.raises(LaunchError, match="expected KEY=VALUE"):
        launch.validate_overrides(["online_algorithm.particle_count"])


def test_hydra_value_quotes_only_when_needed():
    assert launch.hydra_value("/data/runs/a-b_c.d/t1_s0") == "/data/runs/a-b_c.d/t1_s0"
    assert launch.hydra_value("/data/my runs/x") == "'/data/my runs/x'"
    assert launch.hydra_value("/data/it's") == "'/data/it\\'s'"
    for bad in ("/data/${oops}", "/data/back\\slash"):
        with pytest.raises(LaunchError):
            launch.hydra_value(bad)


def test_hydra_value_round_trips_through_hydras_parser():
    overrides_parser = pytest.importorskip("hydra.core.override_parser.overrides_parser")
    parser = overrides_parser.OverridesParser.create()
    for path in ("/a/b-c_d.e/t1_s0", "/my runs/x", "/a,b=c/(d)[e]{f}", "/it's/x", "/café/x", "/a~b#c!d&e;f$g"):
        override = parser.parse_override(f"hydra.run.dir={launch.hydra_value(path)}")
        assert override.value() == path


def test_output_root_with_spaces_is_quoted_for_hydra(tmp_path):
    root = tmp_path / "my runs"
    plan = plan_for("--suite", "libero15", "--method", "anchorq", "--tasks", "13", "--seeds", "0",
                    "--output-root", root)
    assert f"hydra.run.dir='{root}/anchorq_libero15/t13_s0'" in plan.runs[0].command


# --------------------------------------------------------------------------- GPUs


def _no_query(fields):
    raise AssertionError("nvidia-smi must not be queried")


def test_gpus_from_the_flag():
    assert launch.resolve_gpus(["0,1", "3"], {"CUDA_VISIBLE_DEVICES": "7"}, query=_no_query) == ["0", "1", "3"]


def test_gpus_from_cuda_visible_devices():
    assert launch.resolve_gpus(None, {"CUDA_VISIBLE_DEVICES": "4, 5,6"}, query=_no_query) == ["4", "5", "6"]


def test_gpus_from_nvidia_smi():
    calls = []

    def query(fields):
        calls.append(list(fields))
        return [["0"], ["1"], ["2"]]

    assert launch.resolve_gpus(None, {}, query=query) == ["0", "1", "2"]
    assert calls == [["index"]]


@pytest.mark.parametrize(
    "requested, environ, query_result, message",
    [
        (None, {}, None, "no GPUs found"),
        (None, {}, [], "nvidia-smi lists no GPUs"),
        (None, {"CUDA_VISIBLE_DEVICES": ""}, None, "set but empty"),
        (None, {"CUDA_VISIBLE_DEVICES": "GPU-8f2a"}, None, "is not a GPU index"),
        (["-1"], {}, None, "is not a GPU index"),
        (["0", "1,0"], {}, None, "GPU 0 more than once; use --jobs-per-gpu"),
    ],
)
def test_gpu_errors(requested, environ, query_result, message):
    with pytest.raises(LaunchError, match=re.escape(message)):
        launch.resolve_gpus(requested, environ, query=lambda fields: query_result)


def test_egl_device_must_match_every_gpu():
    launch.check_egl_device(["0", "1"], {})
    launch.check_egl_device(["2"], {"MUJOCO_EGL_DEVICE_ID": "2"})
    with pytest.raises(LaunchError, match="Unset MUJOCO_EGL_DEVICE_ID"):
        launch.check_egl_device(["0", "1"], {"MUJOCO_EGL_DEVICE_ID": "0"})


def test_free_memory_warnings():
    rows = [["0", "40000"], ["1", "8000"]]
    warnings = launch.free_memory_warnings(["0", "1", "2"], 1, query=lambda fields: rows)
    assert warnings == [
        "GPU 1 has 7.8 GB free; 1 run needs about 10-15 GB",
        "GPU 2 is not listed by nvidia-smi",
    ]
    assert launch.free_memory_warnings(["0"], 3, query=lambda fields: rows) == [
        "GPU 0 has 39.1 GB free; 3 runs need about 30-45 GB"
    ]
    assert launch.free_memory_warnings(["0"], 1, query=lambda fields: None) == []


def test_child_env_pins_one_gpu():
    base = {"PATH": "/usr/bin", "CUDA_VISIBLE_DEVICES": "0,1,2", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}
    env = launch.child_env(base, "2")
    assert env["CUDA_VISIBLE_DEVICES"] == "2"
    assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert env["PATH"] == "/usr/bin"
    assert base["CUDA_VISIBLE_DEVICES"] == "0,1,2"  # not modified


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


class FakeSpawner:
    def __init__(self, clock, jobs_per_gpu, behavior):
        self.clock = clock
        self.jobs_per_gpu = jobs_per_gpu
        self.behavior = behavior  # (run, gpu) -> FakeProcess kwargs
        self.started = []  # (run name, gpu, time)
        self.processes = {}

    def running_on(self, gpu):
        return sum(1 for name, g, _ in self.started if g == gpu and self.processes[name].poll() is None)

    def __call__(self, run, gpu):
        assert self.running_on(gpu) < self.jobs_per_gpu, f"GPU {gpu} is over capacity"
        process = FakeProcess(self.clock, **self.behavior(run, gpu))
        self.started.append((run.name, gpu, self.clock()))
        self.processes[run.name] = process
        return process


def make_runs(tmp_path, tasks=LIBERO15, seeds=(0,)):
    args = ["--suite", "libero15", "--method", "anchorq", "--output-root", tmp_path, "--python", "python3"]
    args += ["--tasks", *map(str, tasks), "--seeds", *map(str, seeds)]
    return plan_for(*args).runs


def make_scheduler(runs, gpus, jobs_per_gpu, behavior, **kwargs):
    clock = FakeClock()
    spawner = FakeSpawner(clock, jobs_per_gpu, behavior)
    messages = []
    kwargs.setdefault("poll_seconds", 1.0)
    scheduler = launch.Scheduler(
        runs, gpus, jobs_per_gpu, spawn=spawner, clock=clock, sleep=clock.sleep, say=messages.append, **kwargs
    )
    return scheduler, spawner, clock, messages


def test_scheduler_spreads_runs_over_gpus_and_keeps_them_busy(tmp_path):
    runs = make_runs(tmp_path, tasks=LIBERO15[:10])
    durations = {run.name: 100 + 37 * index for index, run in enumerate(runs)}
    scheduler, spawner, clock, _ = make_scheduler(
        runs, ["0", "1"], 2, lambda run, gpu: {"duration": durations[run.name]}
    )
    assert scheduler.run() == 0
    assert [gpu for _, gpu, _ in spawner.started[:4]] == ["0", "1", "0", "1"]
    assert all(start == 0 for _, _, start in spawner.started[:4])
    assert len(spawner.started) == 10 and len(scheduler.finished) == 10
    assert not scheduler.failed and not scheduler.pending and not scheduler.active
    # A freed slot is refilled at the next poll.
    ends = sorted(start + durations[name] for name, _, start in spawner.started[:4])
    assert spawner.started[4][2] <= ends[0] + 1
    assert clock.now < sum(durations.values()) / 2
    for run in runs:
        marker = run.done_marker.read_text()
        assert marker.startswith("exit status 0 at ")
        assert f"command: {shlex.join(run.command)}" in marker
        assert spawner.processes[run.name].closed[0] == 0


def test_one_gpu_runs_one_job_at_a_time(tmp_path):
    runs = make_runs(tmp_path, tasks=LIBERO15[:3])
    scheduler, spawner, _, _ = make_scheduler(runs, ["5"], 1, lambda run, gpu: {"duration": 50})
    assert scheduler.run() == 0
    starts = [start for _, _, start in spawner.started]
    assert [gpu for _, gpu, _ in spawner.started] == ["5", "5", "5"]
    assert starts[1] >= starts[0] + 50 and starts[2] >= starts[1] + 50


def test_free_gpu_picks_the_least_loaded_gpu(tmp_path):
    scheduler = launch.Scheduler([], ["0", "1", "2"], 2, spawn=None)
    run = make_runs(tmp_path, tasks=(13,))[0]
    assert scheduler.free_gpu() == "0"
    scheduler.active = [launch._Active(run, "0", None, 0.0), launch._Active(run, "1", None, 0.0)]
    assert scheduler.free_gpu() == "2"
    scheduler.active += [launch._Active(run, "2", None, 0.0), launch._Active(run, "1", None, 0.0)]
    assert scheduler.free_gpu() == "0"
    scheduler.active += [launch._Active(run, "0", None, 0.0), launch._Active(run, "2", None, 0.0)]
    assert scheduler.free_gpu() is None


def test_failed_runs_get_no_done_marker(tmp_path):
    runs = make_runs(tmp_path, tasks=(13, 31, 35))
    scheduler, _, _, messages = make_scheduler(
        runs, ["0"], 1, lambda run, gpu: {"duration": 2000, "returncode": 1 if run.task == 31 else 0}
    )
    assert scheduler.run() == 1
    assert [run.task for run in scheduler.finished] == [13, 35]
    assert [(run.task, why) for run, why in scheduler.failed] == [(31, "exit status 1")]
    assert not runs[1].done_marker.exists()
    assert runs[0].done_marker.exists() and runs[2].done_marker.exists()
    summary = "\n".join(scheduler.summary(skipped=4))
    assert "2 finished, 1 failed, 0 stopped, 0 not started, 4 skipped" in summary
    assert str(runs[1].log_path) in summary
    assert any(message.startswith("FAILED   anchorq_libero15_t31_s0") for message in messages)


def test_spawn_errors_are_failures(tmp_path):
    runs = make_runs(tmp_path, tasks=(13, 31))

    def spawn(run, gpu):
        raise FileNotFoundError(2, "No such file or directory", "python3")

    scheduler = launch.Scheduler(runs, ["0"], 1, spawn=spawn, sleep=lambda s: None, say=lambda m: None)
    assert scheduler.run() == 1
    assert [why.startswith("could not start") for _, why in scheduler.failed] == [True, True]


def test_gpu_with_repeated_quick_failures_is_taken_out(tmp_path):
    runs = make_runs(tmp_path, tasks=LIBERO15[:6])
    behavior = lambda run, gpu: {"duration": 30, "returncode": 1} if gpu == "1" else {"duration": 1000}  # noqa: E731
    scheduler, spawner, _, messages = make_scheduler(runs, ["0", "1"], 1, behavior)
    assert scheduler.run() == 1
    assert [gpu for _, gpu, _ in spawner.started].count("1") == 2
    assert len(scheduler.failed) == 2 and len(scheduler.finished) == 4
    assert scheduler.capacity == {"0": 1, "1": 0}
    assert any("GPU 1: 2 runs in a row failed" in message and "no more runs start" in message for message in messages)


def test_quick_failures_reduce_capacity_one_job_at_a_time(tmp_path):
    runs = make_runs(tmp_path, tasks=LIBERO15[:8])
    # The second concurrent run on a GPU does not fit; one at a time works.
    scheduler, spawner, _, _ = make_scheduler(
        runs, ["0"], 2,
        lambda run, gpu: {"duration": 30, "returncode": 1} if spawner.running_on(gpu) else {"duration": 1000},
    )
    assert scheduler.run() == 1
    assert scheduler.capacity == {"0": 1}
    assert len(scheduler.failed) == 2 and len(scheduler.finished) == 6


def test_slow_failures_and_a_zero_limit_keep_the_gpu(tmp_path):
    runs = make_runs(tmp_path, tasks=LIBERO15[:4])
    scheduler, spawner, _, _ = make_scheduler(
        runs, ["0"], 1, lambda run, gpu: {"duration": 700, "returncode": 1}, quick_failure_seconds=600
    )
    assert scheduler.run() == 1
    assert len(spawner.started) == 4 and scheduler.capacity == {"0": 1}

    runs = make_runs(tmp_path / "zero", tasks=LIBERO15[:4])
    scheduler, spawner, _, _ = make_scheduler(
        runs, ["0"], 1, lambda run, gpu: {"duration": 5, "returncode": 1}, gpu_failure_limit=0
    )
    assert scheduler.run() == 1
    assert len(spawner.started) == 4 and scheduler.capacity == {"0": 1}


def test_all_gpus_out_leaves_runs_not_started(tmp_path):
    runs = make_runs(tmp_path, tasks=LIBERO15[:5])
    scheduler, spawner, _, _ = make_scheduler(runs, ["0"], 1, lambda run, gpu: {"duration": 5, "returncode": 1})
    assert scheduler.run() == 1
    assert len(spawner.started) == 2
    assert len(scheduler.pending) == 3
    assert "not started: anchorq_libero15_t35_s0, anchorq_libero15_t41_s0" in "\n".join(scheduler.summary())


# --------------------------------------------------------------------------- DONE markers


def test_done_runs_are_skipped_unless_forced(tmp_path):
    runs = make_runs(tmp_path, tasks=(13, 31, 35))
    launch.write_done_marker(runs[1], 12.0)
    to_start, skipped, notes = launch.split_done(runs)
    assert [run.task for run in to_start] == [13, 35]
    assert [run.task for run in skipped] == [31]
    assert notes == []
    to_start, skipped, _ = launch.split_done(runs, force=True)
    assert len(to_start) == 3 and not skipped


def test_done_marker_with_other_arguments_is_reported(tmp_path):
    (old,) = plan_for("--suite", "libero15", "--method", "anchorq", "--tasks", "13", "--seeds", "0",
                      "--output-root", tmp_path, "--max-decisions", "300").runs
    launch.write_done_marker(old, 60.0)
    assert launch.recorded_arguments(old.done_marker) == list(old.command[2:])  # from +experiment= on
    (new,) = plan_for("--suite", "libero15", "--method", "anchorq", "--tasks", "13", "--seeds", "0",
                      "--output-root", tmp_path, "--python", "/other/python").runs
    to_start, skipped, notes = launch.split_done([new])
    assert to_start == [] and skipped == [new]
    assert len(notes) == 1 and "anchorq_libero15_t13_s0 finished earlier with different arguments" in notes[0]
    # Another interpreter alone is not a different run.
    (same,) = plan_for("--suite", "libero15", "--method", "anchorq", "--tasks", "13", "--seeds", "0",
                       "--output-root", tmp_path, "--max-decisions", "300", "--python", "/other/python").runs
    assert launch.split_done([same])[2] == []


def _process_with_args(*args):
    """A live process whose command line carries ``args`` (like a run's overrides)."""
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *args], stdin=subprocess.DEVNULL)


def test_runs_that_are_still_alive_are_not_started_again(tmp_path):
    runs = make_runs(tmp_path, tasks=(13, 31, 35))
    alive = _process_with_args(f"logging.wandb_name={runs[1].name}")
    try:
        runs[1].pid_file.parent.mkdir(parents=True)
        runs[1].pid_file.write_text(f"{alive.pid}\n")
        assert launch.live_pid(runs[1]) == alive.pid
        for force in (False, True):
            to_start, skipped, notes = launch.split_done(runs, force=force)
            assert [run.task for run in to_start] == [13, 35] and skipped == []
            assert len(notes) == 1 and f"anchorq_libero15_t31_s0 (pid {alive.pid}) are still running" in notes[0]
    finally:
        alive.kill()
        alive.wait()
    # Once the process is gone, the run starts over.
    assert launch.live_pid(runs[1]) is None
    assert len(launch.split_done(runs)[0]) == 3


def test_a_reused_or_invalid_pid_does_not_block_the_run(tmp_path):
    (run,) = make_runs(tmp_path, tasks=(13,))
    run.pid_file.parent.mkdir(parents=True)
    for text in ("", "garbage\n", "0\n", "-5\n"):
        run.pid_file.write_text(text)
        assert launch.live_pid(run) is None
    if not Path("/proc/self/cmdline").exists():
        pytest.skip("checking the command line of a process needs /proc")
    other = _process_with_args("logging.wandb_name=anchorq_libero15_t31_s0")  # alive, but another run
    try:
        run.pid_file.write_text(f"{other.pid}\n")
        assert launch.live_pid(run) is None
    finally:
        other.kill()
        other.wait()


def test_forced_rerun_removes_the_old_marker_first(tmp_path):
    (run,) = make_runs(tmp_path, tasks=(13,))
    launch.write_done_marker(run, 1.0)
    scheduler, _, _, _ = make_scheduler([run], ["0"], 1, lambda r, gpu: {"duration": 5, "returncode": 1})
    assert scheduler.run() == 1
    assert not run.done_marker.exists()


# --------------------------------------------------------------------------- stopping (fake processes)


def test_stop_request_sends_sigint_and_marks_nothing_done(tmp_path):
    runs = make_runs(tmp_path, tasks=(13, 31, 35))
    scheduler, spawner, clock, messages = make_scheduler(
        runs, ["0", "1"], 1, lambda run, gpu: {"duration": 10_000, "on_signal": {signal.SIGINT: (5, 0)}}
    )
    clock.hooks.append(lambda now: now >= 10 and not scheduler.stop_requests and scheduler.request_stop())
    assert scheduler.run() == 130
    assert len(spawner.started) == 2
    for name, _, _ in spawner.started:
        assert spawner.processes[name].signals == [signal.SIGINT]
    assert len(scheduler.interrupted) == 2 and not scheduler.finished and not scheduler.failed
    assert [run.task for run in scheduler.pending] == [35]
    assert not any(run.done_marker.exists() for run in runs)
    assert any(message.startswith("stopping: sent SIGINT to 2 run(s)") for message in messages)
    assert clock.now < 20


def test_run_that_ended_before_the_stop_keeps_its_status(tmp_path):
    runs = make_runs(tmp_path, tasks=(13, 31))
    durations = {13: 9.5, 31: 10_000}
    scheduler, spawner, clock, _ = make_scheduler(
        runs, ["0", "1"], 1,
        lambda run, gpu: {"duration": durations[run.task], "on_signal": {signal.SIGINT: (1, 0)}},
    )
    clock.hooks.append(lambda now: now >= 10 and not scheduler.stop_requests and scheduler.request_stop())
    assert scheduler.run() == 130
    assert [run.task for run in scheduler.finished] == [13]
    assert runs[0].done_marker.exists() and not runs[1].done_marker.exists()
    assert spawner.processes[runs[0].name].signals == []
    assert spawner.processes[runs[1].name].signals == [signal.SIGINT]


def test_stop_escalates_to_sigterm_after_the_timeout(tmp_path):
    runs = make_runs(tmp_path, tasks=(13,))
    scheduler, spawner, clock, _ = make_scheduler(
        runs, ["0"], 1, lambda run, gpu: {"duration": 10_000, "on_signal": {signal.SIGTERM: (0, -signal.SIGTERM)}},
        stop_timeout=60,
    )
    clock.hooks.append(lambda now: now >= 3 and not scheduler.stop_requests and scheduler.request_stop())
    assert scheduler.run() == 130
    assert spawner.processes[runs[0].name].signals == [signal.SIGINT, signal.SIGTERM]
    assert 60 <= clock.now < 70
    assert spawner.processes[runs[0].name].closed[0] == -signal.SIGTERM


def test_repeated_stop_requests_escalate_immediately(tmp_path):
    runs = make_runs(tmp_path, tasks=(13,))
    scheduler, spawner, clock, messages = make_scheduler(
        runs, ["0"], 1, lambda run, gpu: {"duration": 10_000, "on_signal": {signal.SIGKILL: (0, -signal.SIGKILL)}},
        stop_timeout=300,
    )

    def press_ctrl_c(now):
        if now >= 3 * (scheduler.stop_requests + 1) and scheduler.stop_requests < 3:
            scheduler.request_stop()

    clock.hooks.append(press_ctrl_c)
    assert scheduler.run() == 130
    assert spawner.processes[runs[0].name].signals == [signal.SIGINT, signal.SIGTERM, signal.SIGKILL]
    assert clock.now < 20
    assert any("sent SIGKILL to 1 run(s)" in message for message in messages)


def test_presses_before_the_stop_phase_still_escalate(tmp_path):
    # Two quick Ctrl-C presses can both arrive while the scheduler sleeps.
    runs = make_runs(tmp_path, tasks=(13,))
    scheduler, spawner, clock, _ = make_scheduler(
        runs, ["0"], 1, lambda run, gpu: {"duration": 10_000, "on_signal": {signal.SIGTERM: (0, -signal.SIGTERM)}},
        stop_timeout=300,
    )

    def press_twice(now):
        if now >= 3 and not scheduler.stop_requests:
            scheduler.request_stop()
            scheduler.request_stop()

    clock.hooks.append(press_twice)
    assert scheduler.run() == 130
    assert spawner.processes[runs[0].name].signals == [signal.SIGINT, signal.SIGTERM]
    assert clock.now < 5


def test_stop_gives_up_on_runs_that_never_exit(tmp_path):
    runs = make_runs(tmp_path, tasks=(13,))
    scheduler, spawner, clock, messages = make_scheduler(
        runs, ["0"], 1, lambda run, gpu: {"duration": 10_000}, stop_timeout=30, kill_wait=5
    )
    clock.hooks.append(lambda now: now >= 1 and not scheduler.stop_requests and scheduler.request_stop())
    assert scheduler.run() == 130
    assert spawner.processes[runs[0].name].signals == [signal.SIGINT, signal.SIGTERM, signal.SIGKILL]
    assert scheduler.interrupted == runs and not scheduler.active
    assert any(message.startswith("giving up on 1 run(s)") for message in messages)


def test_stop_handlers_leave_ignored_signals_alone():
    previous_hup = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    previous_int = signal.getsignal(signal.SIGINT)
    previous_term = signal.getsignal(signal.SIGTERM)
    calls = []
    try:
        installed = launch._install_stop_handlers(lambda signum, frame: calls.append(signum))
        assert set(installed) == {signal.SIGINT, signal.SIGTERM}
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        assert calls == [signal.SIGTERM]
        launch._restore_handlers(installed)
        assert signal.getsignal(signal.SIGINT) == previous_int
        assert signal.getsignal(signal.SIGTERM) == previous_term
    finally:
        signal.signal(signal.SIGHUP, previous_hup)
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)


# --------------------------------------------------------------------------- dry run and command line


def test_dry_run_prints_one_shell_quoted_command_per_run(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(launch, "nvidia_smi_query", _no_query)
    root = tmp_path / "my runs"
    argv = ["--suite", "libero15", "--method", "anchorq", "dsrl", "--tasks", "79", "13", "--seeds", "0", "1",
            "--output-root", str(root), "--override", "eval.eval_num_episodes=5"]
    assert launch.main([*argv, "--dry-run"]) == 0
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert len(lines) == 2 * 2 * 2
    assert [shlex.split(line) for line in lines] == [list(run.command) for run in plan_for(*argv).runs]
    assert f"'hydra.run.dir='\"'\"'{root}/anchorq_libero15/t79_s0'\"'\"''" in lines[0]
    assert "dry run: 8 run(s) to start, 0 skipped (DONE)" in captured.err
    assert not root.exists()  # nothing is created


def test_dry_run_skips_done_runs_unless_forced(tmp_path, capsys):
    argv = ["--suite", "libero15", "--method", "anchorq", "--tasks", "79", "13", "--seeds", "0",
            "--output-root", str(tmp_path)]
    launch.write_done_marker(plan_for(*argv).runs[0], 5.0)
    assert launch.main([*argv, "--dry-run"]) == 0
    captured = capsys.readouterr()
    assert [shlex.split(line)[3] for line in captured.out.splitlines()] == ["env.task_id=13"]
    assert "1 run(s) to start, 1 skipped (DONE)" in captured.err
    assert launch.main([*argv, "--dry-run", "--force"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 2


def test_help_documents_methods_presets_and_examples():
    text = launch.build_parser().format_help()
    for method in launch.METHODS:
        assert method in text
    for snippet in ("--demo-dir", "task<T>_ep<K>_raw.npz", "task<T>_ep<K>_noise.npz", "--record-demo",
                    "DONE", "--dry-run", "--max-decisions", "105000", "50000",
                    "examples:", "--suite hard10 --method anchorq"):
        assert snippet in text


def test_launch_refuses_missing_presets(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(launch, "EXPERIMENT_DIR", tmp_path / "experiment")
    code = launch.main(["--suite", "libero15", "--method", "anchorq", "--gpus", "0", "--output-root", str(tmp_path)])
    assert code == 2
    assert f"preset config(s) not found: {tmp_path}/experiment/anchorq_libero15.yaml" in capsys.readouterr().err
    assert not (tmp_path / "logs").exists()


@pytest.mark.parametrize(
    "option, value, message",
    [
        ("--jobs-per-gpu", "0", "--jobs-per-gpu must be at least 1"),
        ("--stop-timeout", "-1", "--stop-timeout must be at least 0"),
        ("--stop-timeout", "nan", "--stop-timeout must be at least 0"),
        ("--gpu-failure-limit", "-1", "--gpu-failure-limit must be at least 0"),
    ],
)
def test_invalid_run_options_are_errors_even_in_a_dry_run(tmp_path, capsys, option, value, message):
    argv = ["--suite", "libero15", "--method", "anchorq", "--output-root", str(tmp_path), option, value]
    assert launch.main([*argv, "--dry-run"]) == 2
    captured = capsys.readouterr()
    assert message in captured.err
    assert captured.out == ""


# --------------------------------------------------------------------------- config check (stub interpreter)


def _stub_python(code):
    return shlex.join([sys.executable, "-c", code])


@pytest.mark.parametrize(
    "stub, message",
    [
        ("import sys; assert sys.argv[-2:] == ['--cfg', 'job']; print('env:\\n  task_id: 13')", None),
        ("print('experiment: anchorq_libero15')", "Hydra did not load the preset"),
        ("print('experiment:\\n  training:\\n    num_rollouts: 7')", "must start with '# @package _global_'"),
        ("import sys; sys.stderr.write('Could not override online_algorithm.foo\\n'); sys.exit(1)",
         "Could not override online_algorithm.foo"),
    ],
    ids=["composes", "experiment-group-missing", "preset-not-global", "hydra-error"],
)
def test_config_check(tmp_path, stub, message):
    runs = plan_for("--suite", "libero15", "--method", "anchorq", "dsrl", "--tasks", "13", "31", "--seeds", "0",
                    "--output-root", tmp_path, "--python", _stub_python(stub)).runs
    if message is None:
        launch.check_composition(runs, timeout=60)
    else:
        with pytest.raises(LaunchError) as excinfo:
            launch.check_composition(runs, timeout=60)
        text = str(excinfo.value)
        assert message in text and "anchorq_libero15" in text and "dsrl_libero15" in text


# --------------------------------------------------------------------------- end to end (stub processes)

# Stands in for scripts/train.py: records its arguments and environment, then
# exits with status 1 for seed 1 and 0 otherwise.
RECORDING_STUB = r"""
import json, os, sys
args = sys.argv[1:]
values = dict(arg.split("=", 1) for arg in args[1:] if "=" in arg)
record = {"args": args, "cwd": os.getcwd(), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
          "xla": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE")}
with open(os.path.join(os.environ["STUB_OUT"], values["logging.wandb_name"] + ".json"), "w") as f:
    json.dump(record, f)
print("stub training", values["logging.wandb_name"])
sys.exit(1 if values["training.seed"] == "1" else 0)
"""

# Waits for Ctrl-C like a training run, then exits with status 130 like
# scripts/train.py and scripts/train_dsrl.py (or with $STUB_SIGINT_EXIT).
SLEEPING_STUB = r"""
import os, sys, time
args = dict(arg.split("=", 1) for arg in sys.argv[2:] if "=" in arg)
name = os.path.join(os.environ["STUB_OUT"], args["logging.wandb_name"])
open(name + ".ready", "w").close()
try:
    time.sleep(60)
except KeyboardInterrupt:
    open(name + ".sigint", "w").close()
    print("saving an interrupted checkpoint")
    sys.exit(int(os.environ.get("STUB_SIGINT_EXIT", "130")))
sys.exit(0)
"""


@pytest.fixture
def stub_env(monkeypatch, tmp_path):
    out = tmp_path / "stub_out"
    out.mkdir()
    monkeypatch.setenv("STUB_OUT", str(out))
    monkeypatch.delenv("MUJOCO_EGL_DEVICE_ID", raising=False)
    monkeypatch.setattr(launch, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(launch, "nvidia_smi_query", lambda fields: None)
    experiment_dir = tmp_path / "experiment"
    touch(experiment_dir, *(f"{name}.yaml" for name in launch.PRESETS))
    monkeypatch.setattr(launch, "EXPERIMENT_DIR", experiment_dir)
    return out


def test_end_to_end_with_stub_runs(stub_env, tmp_path, capsys):
    root = tmp_path / "runs"
    argv = ["--suite", "libero15", "--method", "anchorq", "--tasks", "79", "13", "--seeds", "0", "1",
            "--output-root", str(root), "--gpus", "90", "91", "--skip-check", "--gpu-failure-limit", "0",
            "--python", _stub_python(RECORDING_STUB)]
    assert launch.main(argv) == 1  # the seed-1 runs fail
    output = capsys.readouterr().out
    assert "Summary: 2 finished, 2 failed, 0 stopped, 0 not started" in output
    for task in (79, 13):
        done = root / "anchorq_libero15" / f"t{task}_s0" / "DONE"
        assert done.is_file()
        assert not (root / "anchorq_libero15" / f"t{task}_s1" / "DONE").exists()
        record = json.loads((stub_env / f"anchorq_libero15_t{task}_s0.json").read_text())
        assert record["args"][0] == str(ROOT / "scripts" / "train.py")
        assert f"env.task_id={task}" in record["args"]
        assert record["gpu"] in ("90", "91") and record["xla"] == "false"
        assert record["cwd"] == str(ROOT)
        log = (root / "logs" / f"anchorq_libero15_t{task}_s0.log").read_text()
        assert "starting on GPU" in log and f"stub training anchorq_libero15_t{task}_s0" in log
        assert "exit status 0 after" in log
    assert "exit status 1 after" in (root / "logs" / "anchorq_libero15_t13_s1.log").read_text()

    # A second invocation starts only the unfinished runs, and appends to their logs.
    assert launch.main(argv) == 1
    output = capsys.readouterr().out
    assert "2 run(s) to start, 2 skipped (finished earlier)" in output
    assert "Summary: 0 finished, 2 failed, 0 stopped, 0 not started, 2 skipped (finished earlier)" in output
    assert (root / "logs" / "anchorq_libero15_t13_s1.log").read_text().count("starting on GPU") == 2
    assert (root / "logs" / "anchorq_libero15_t13_s0.log").read_text().count("starting on GPU") == 1


@pytest.mark.parametrize("offline", [False, True])
def test_finished_runs_end_with_the_export_commands(stub_env, tmp_path, capsys, offline):
    argv = ["--suite", "libero15", "--method", "anchorq", "--tasks", "79", "--seeds", "0",
            "--output-root", str(tmp_path / "runs"), "--gpus", "90", "--skip-check",
            "--python", _stub_python(RECORDING_STUB), *(["--offline"] if offline else [])]
    assert launch.main(argv) == 0
    output = capsys.readouterr().out
    assert f"python scripts/export_local_curves.py {tmp_path / 'runs'} --group anchorq_libero15" in output
    assert ("python scripts/export_wandb_curves.py" in output) is not offline


def test_nothing_to_do_when_all_runs_are_done(stub_env, tmp_path, capsys):
    argv = ["--suite", "libero15", "--method", "anchorq", "--tasks", "79", "--seeds", "0",
            "--output-root", str(tmp_path / "runs"), "--gpus", "90", "--skip-check",
            "--python", _stub_python(RECORDING_STUB)]
    assert launch.main(argv) == 0
    assert launch.main(argv) == 0
    assert "Nothing to do" in capsys.readouterr().out


@pytest.mark.parametrize("exit_status", [130, 0])
def test_ctrl_c_stops_real_processes_cleanly(stub_env, tmp_path, monkeypatch, exit_status):
    monkeypatch.setenv("STUB_SIGINT_EXIT", str(exit_status))
    runs = plan_for("--suite", "libero15", "--method", "anchorq", "--tasks", "79", "13", "31", "--seeds", "0",
                    "--output-root", tmp_path / "runs", "--python", _stub_python(SLEEPING_STUB)).runs
    started = time.monotonic()
    scheduler = launch.Scheduler(runs, ["90", "91"], 1, poll_seconds=0.05, stop_timeout=30, say=lambda m: None)

    def sleep(seconds):
        time.sleep(seconds)
        ready = [stub_env / f"{run.name}.ready" for run in runs[:2]]
        if all(path.exists() for path in ready) and not scheduler.stop_requests:
            # While a run is running, its run.pid names its process.
            pids = {entry.run.name: entry.process.pid for entry in scheduler.active}
            for run in runs[:2]:
                assert run.pid_file.read_text() == f"{pids[run.name]}\n"
                assert launch.live_pid(run) == pids[run.name]
            scheduler.request_stop()  # what Ctrl-C does
        assert time.monotonic() - started < 30, "the stub runs did not start or stop"

    scheduler.sleep = sleep
    assert scheduler.run() == 130
    assert [run.task for run in scheduler.interrupted] == [79, 13]
    assert [run.task for run in scheduler.pending] == [31]
    for run in runs[:2]:
        assert (stub_env / f"{run.name}.sigint").exists()  # the run saw Ctrl-C (SIGINT)
        assert not run.done_marker.exists()  # even exit status 0 after a stop is not "finished"
        assert not run.pid_file.exists()  # removed when the run was reaped
        log = run.log_path.read_text()
        assert "saving an interrupted checkpoint" in log and f"exit status {exit_status} after" in log
    assert not runs[2].log_path.exists()


def test_run_interrupted_from_outside_is_not_marked_done(stub_env, tmp_path):
    """kill -INT <pid> on one run: it saves 'interrupted' and exits 130, which is a failure."""
    runs = plan_for("--suite", "libero15", "--method", "anchorq", "--tasks", "79", "13", "--seeds", "0",
                    "--output-root", tmp_path / "runs", "--python", _stub_python(SLEEPING_STUB)).runs
    started = time.monotonic()
    scheduler = launch.Scheduler(runs[:1], ["90"], 1, poll_seconds=0.05, say=lambda m: None)
    sent = []

    def sleep(seconds):
        time.sleep(seconds)
        if (stub_env / f"{runs[0].name}.ready").exists() and not sent:
            os.kill(int(runs[0].pid_file.read_text()), signal.SIGINT)
            sent.append(True)
        assert time.monotonic() - started < 30, "the stub run did not start or stop"

    scheduler.sleep = sleep
    assert scheduler.run() == 1
    assert not scheduler.stop_requests and not scheduler.finished and not scheduler.interrupted
    assert [(run.name, why) for run, why in scheduler.failed] == [(runs[0].name, "exit status 130")]
    assert not runs[0].done_marker.exists() and not runs[0].pid_file.exists()
    assert "saving an interrupted checkpoint" in runs[0].log_path.read_text()
    # The next invocation starts it again.
    assert launch.split_done(runs[:1])[0] == runs[:1]


def test_runs_take_sigint_when_the_launcher_ignores_it(stub_env, tmp_path):
    """A launcher started with ``&`` by a non-interactive shell inherits SIGINT as ignored.

    Its runs must not inherit that, or the stop request (SIGINT) is lost and they are
    killed by SIGTERM after the stop timeout, without an 'interrupted' checkpoint.
    """
    runs = plan_for("--suite", "libero15", "--method", "anchorq", "--tasks", "79", "--seeds", "0",
                    "--output-root", tmp_path / "runs", "--python", _stub_python(SLEEPING_STUB)).runs
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        started = time.monotonic()
        scheduler = launch.Scheduler(runs, ["90"], 1, poll_seconds=0.05, stop_timeout=20, say=lambda m: None)

        def sleep(seconds):
            time.sleep(seconds)
            if (stub_env / f"{runs[0].name}.ready").exists() and not scheduler.stop_requests:
                scheduler.request_stop()  # what SIGTERM to the launcher does
            assert time.monotonic() - started < 15, "the stub run did not take the SIGINT"

        scheduler.sleep = sleep
        assert scheduler.run() == 130
    finally:
        signal.signal(signal.SIGINT, previous)
    assert [run.task for run in scheduler.interrupted] == [79]
    assert (stub_env / f"{runs[0].name}.sigint").exists()
    assert "exit status 130 after" in runs[0].log_path.read_text()
