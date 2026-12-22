"""The local record of a run's evaluations and scripts/export_local_curves.py.

SerialRunner writes one row per evaluation to evaluations.csv, the entry scripts
write the resolved config.yaml next to it (training_utils.start_run_record), and
export_local_curves.py turns these files into the curve CSVs of
scripts/paper_tables.py, as export_wandb_curves.py does for W&B runs.
"""

from __future__ import annotations

import csv
import importlib.util
import pathlib
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
import yaml
from omegaconf import OmegaConf

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look up their module while the class is built
    spec.loader.exec_module(module)
    return module


lc = _load_module("export_local_curves", ROOT / "scripts" / "export_local_curves.py")
pt = _load_module("paper_tables", ROOT / "scripts" / "paper_tables.py")


# --------------------------------------------------------------------------
# What a run writes
# --------------------------------------------------------------------------


class _Rollouts:
    """50 decisions per call; an episode ends every 100 decisions."""

    device = "cpu"
    num_rollouts = 50

    def __init__(self):
        self.total_steps = 0
        self.total_episodes = 0

    def run(self, can_train=False):
        self.total_steps += 50
        self.total_episodes = self.total_steps // 100
        return {"total_steps": self.total_steps}

    def update_actor(self, actor):
        pass


class _Evaluations:
    rates = (0.0, 0.2, 0.6, 1.0)

    def __init__(self, **kwargs):
        self.calls = 0

    def run(self, actor):
        rate = self.rates[min(self.calls, len(self.rates) - 1)]
        self.calls += 1
        return {"success_rate": rate, "avg_reward": -40.0 * (1 - rate), "avg_steps": 40.0 - 10 * rate}


def _runner(path, **kwargs):
    from anchorq.runners.serial_runner import SerialRunner

    return SerialRunner(
        env=None, eval_env=SimpleNamespace(), algorithm=None, buffer=[], actor=None,
        rollout_worker=_Rollouts(), num_rollouts=300, eval_freq=100,
        evaluation_worker_class=_Evaluations, evaluations_path=str(path), **kwargs,
    )


def _rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def test_runner_records_every_evaluation(tmp_path):
    from anchorq.runners.serial_runner import EVALUATION_COLUMNS

    path = tmp_path / "run" / "evaluations.csv"
    path.parent.mkdir()
    path.write_text("an earlier attempt\n")  # a relaunched run starts the file anew
    _runner(path, eval_on_first_step=True).run()
    rows = _rows(path)
    assert tuple(rows[0]) == EVALUATION_COLUMNS
    assert [(r["decision"], r["success_rate"]) for r in rows] == [
        ("0", "0.0"), ("100", "0.2"), ("200", "0.6"), ("300", "1.0"),
    ]
    assert [float(r["avg_reward"]) for r in rows] == pytest.approx([-40.0, -32.0, -16.0, 0.0])
    assert all(r["time"].endswith("+00:00") for r in rows)


def test_runner_without_a_path_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = _runner(tmp_path / "unused.csv")
    runner.evaluations_path = None
    runner.run()
    assert list(tmp_path.iterdir()) == []


def test_a_failed_write_does_not_stop_training(tmp_path):
    from loguru import logger as loguru_logger

    blocker = tmp_path / "not_a_directory"
    blocker.write_text("")
    messages = []
    sink = loguru_logger.add(messages.append, level="WARNING")
    try:
        _runner(blocker / "evaluations.csv", eval_on_first_step=True).run()
    finally:
        loguru_logger.remove(sink)
    assert any("Could not start the evaluations file" in str(m) for m in messages)
    assert any("Could not record the evaluation" in str(m) for m in messages)


_METRICS = {"success_rate": 0.25, "avg_reward": -1.0, "avg_steps": 40.0}


def test_rows_after_a_failed_write_stay_readable(tmp_path):
    path = tmp_path / "evaluations.csv"
    runner = _runner(path)
    runner._start_evaluations_file()
    runner.total_env_steps = 100
    runner._record_evaluation(_METRICS)
    with open(path, "a") as handle:
        handle.write("30")  # the first bytes of the next row, then the write failed
    runner.total_env_steps = 400
    runner._record_evaluation({**_METRICS, "success_rate": 0.5})
    assert lc.read_points(path)[0::2] == ([(100.0, 0.25), (400.0, 0.5)], 1)  # "30" is left out


@pytest.mark.parametrize("state", ["empty", "missing"])
def test_a_file_that_could_not_be_started_gets_its_header(tmp_path, state):
    from anchorq.runners.serial_runner import EVALUATION_COLUMNS

    path = tmp_path / "evaluations.csv"
    if state == "empty":
        path.write_text("")  # created, but writing the header failed
    runner = _runner(path)
    runner.total_env_steps = 100
    runner._record_evaluation(_METRICS)
    assert path.read_text().splitlines()[0] == ",".join(EVALUATION_COLUMNS)
    assert lc.read_points(path)[0] == [(100.0, 0.25)]


def _config(task=13, seed=2, group="g", algorithm="frs_candidate_q"):
    return OmegaConf.create({
        "env": {"task_id": task}, "training": {"seed": seed}, "alg": {"online_alg_name": algorithm},
        "logging": {"wandb_group": group, "wandb_name": "t${env.task_id}_s${training.seed}"},
    })


def test_run_config_is_the_resolved_config(tmp_path):
    from anchorq.utils.training_utils import start_run_record

    path = start_run_record(_config(), str(tmp_path))
    assert path == str(tmp_path / "config.yaml")
    assert yaml.safe_load((tmp_path / "config.yaml").read_text()) == {
        "env": {"task_id": 13}, "training": {"seed": 2}, "alg": {"online_alg_name": "frs_candidate_q"},
        "logging": {"wandb_group": "g", "wandb_name": "t13_s2"},
    }
    assert not (tmp_path / "previous_attempts").exists()


class _Clock:
    """Stands in for datetime in serial_runner: an hour passes per reading."""

    def __init__(self):
        self.time = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def now(self, tz=None):
        self.time += timedelta(hours=1)
        return self.time


def test_a_relaunch_in_place_keeps_the_earlier_attempt(tmp_path, monkeypatch, capsys):
    """The launcher restarts an unfinished AnchorQ run in its directory."""
    import anchorq.runners.serial_runner as serial_runner
    from anchorq.utils.training_utils import start_run_record

    monkeypatch.setattr(serial_runner, "datetime", _Clock())
    run_dir = tmp_path / "runs" / "anchorq_libero15" / "t13_s2"
    run_dir.mkdir(parents=True)

    def attempt(rates):
        start_run_record(_config(), str(run_dir))
        runner = _runner(run_dir / "evaluations.csv")
        runner.evaluation_worker.rates = rates
        runner.run()

    attempt((0.1, 0.2, 0.3))
    start_run_record(_config(), str(run_dir))  # a relaunch that stops before its first evaluation
    _runner(run_dir / "evaluations.csv")._start_evaluations_file()
    attempt((0.4, 0.5, 0.6))

    archived = run_dir / "previous_attempts" / "1"
    assert sorted(p.name for p in archived.iterdir()) == ["config.yaml", "evaluations.csv"]
    assert not (run_dir / "previous_attempts" / "2").exists()  # the attempt without evaluations left nothing
    assert [r["success_rate"] for r in _rows(archived / "evaluations.csv")] == ["0.1", "0.2", "0.3"]
    assert [r["success_rate"] for r in _rows(run_dir / "evaluations.csv")] == ["0.4", "0.5", "0.6"]

    newest = export(tmp_path)
    assert [(r["decision"], r["success_rate"]) for r in newest] == [("100", "0.4"), ("200", "0.5"), ("300", "0.6")]
    note = capsys.readouterr().err
    assert "task 13 seed 2: 2 runs" in note and "previous_attempts/1" in note
    both = export(tmp_path, "--duplicates", "all", "--overwrite")
    assert len(both) == 6 and {r["run"] for r in both} == {str(run_dir), str(archived)}


# --------------------------------------------------------------------------
# export_local_curves.py
# --------------------------------------------------------------------------


def make_run(
    directory, task, seed, *points, group="g", started="2026-01-01T00:00:00+00:00", config=True,
    algorithm="frs_candidate_q",
):
    """A run directory as the entry scripts leave it: config.yaml and evaluations.csv."""
    directory.mkdir(parents=True)
    if config:
        settings = {
            "env": {"task_id": task}, "training": {"seed": seed}, "alg": {"online_alg_name": algorithm},
            "logging": {"wandb_group": group},
        }
        (directory / "config.yaml").write_text(yaml.safe_dump(settings))
    lines = ["decision,success_rate,avg_reward,avg_steps,time"]
    lines += [f"{x},{y},-1.0,40.0,{started}" for x, y in points]
    (directory / "evaluations.csv").write_text("\n".join(lines) + "\n")
    return directory


def export(tmp_path, *argv, root=None):
    out = tmp_path / "curves"
    args = [str(root or tmp_path / "runs"), "--suite", "mysuite", "--method", "mine", "--out-dir", str(out), *argv]
    assert lc.main(args) == 0
    return _rows(out / "mysuite__mine.csv")


def test_round_trip_into_paper_tables(tmp_path):
    runs = tmp_path / "runs"
    make_run(runs / "preset" / "t1_s0", 1, 0, (0, 0.0), (2000, 0.2), (4000, 0.4))
    make_run(runs / "preset" / "t1_s1", 1, 1, (0, 0.0), (2000, 0.3), (4000, 0.5))
    make_run(runs / "preset_t2_s0_2026-01-01_00-00-00", 2, 0, (2000, 0.2), (4000, 0.4))  # DSRL's layout
    make_run(runs / "preset_t2_s1_2026-01-01_00-00-00", 2, 1, (2000, 0.3), (4000, 0.5))
    rows = export(tmp_path, "--group", "g")
    assert list(rows[0]) == list(pt.REQUIRED_COLUMNS)
    assert [(r["task_id"], r["seed"], r["decision"], r["success_rate"]) for r in rows[:3]] == [
        ("1", "0", "0", "0.0"), ("1", "0", "2000", "0.2"), ("1", "0", "4000", "0.4"),
    ]
    assert len(rows) == 10 and {r["kind"] for r in rows} == {"curve"} and {r["method"] for r in rows} == {"mine"}
    data = pt.load_curves(tmp_path / "curves")
    cell = pt.compute_cell(data, "mysuite", "mine", 30_000, "interp", pt.Settings())
    assert cell.mean == pytest.approx(0.35) and cell.n_seeds == 2


def test_the_group_selects_runs_and_mixed_groups_need_it(tmp_path):
    runs = tmp_path / "runs"
    make_run(runs / "a" / "t1_s0", 1, 0, (2000, 0.2), group="anchorq_libero15")
    make_run(runs / "b" / "t1_s0", 1, 0, (2000, 0.9), group="dsrl_libero15")
    with pytest.raises(SystemExit, match="several groups"):
        export(tmp_path)
    rows = export(tmp_path, "--group", "dsrl_libero15")
    assert [(r["decision"], r["success_rate"]) for r in rows] == [("2000", "0.9")]
    with pytest.raises(SystemExit, match="of group"):
        export(tmp_path, "--group", "nothing", "--overwrite")


def test_ungrouped_runs_of_two_algorithms_are_never_mixed(tmp_path):
    runs = tmp_path / "runs"
    make_run(runs / "libero_frs_candidate_q_2026-01-01" , 13, 0, (2000, 0.5), group=None)
    make_run(runs / "train_dsrl_libero_2026-01-01", 13, 0, (2000, 0.1), group=None, algorithm="sac")
    with pytest.raises(SystemExit, match=r"several algorithms \(alg.online_alg_name\) \(frs_candidate_q, sac\)"):
        export(tmp_path)
    rows = export(tmp_path, root=runs / "train_dsrl_libero_2026-01-01")
    assert [r["success_rate"] for r in rows] == ["0.1"]


def test_runs_behind_symbolic_links_are_found_once(tmp_path):
    storage, root = tmp_path / "storage", tmp_path / "runs"
    make_run(storage / "t1_s0", 1, 0, (2000, 0.2))
    root.mkdir()
    (root / "linked").symlink_to(storage, target_is_directory=True)
    (storage / "t1_s0" / "loop").symlink_to(storage, target_is_directory=True)  # a link loop
    rows = export(tmp_path, root=root)
    assert [(r["task_id"], r["decision"]) for r in rows] == [("1", "2000")]


def test_relaunched_runs_follow_the_wandb_rules(tmp_path):
    runs = tmp_path / "runs"
    make_run(runs / "old", 1, 0, (0, 0.0), (2000, 0.1), (4000, 0.2), started="2026-01-01T00:00:00+00:00")
    make_run(runs / "new", 1, 0, (0, 0.0), (2000, 0.5), started="2026-01-02T00:00:00+00:00")
    merged = export(tmp_path)
    assert [(r["decision"], r["success_rate"]) for r in merged] == [("0", "0.0"), ("2000", "0.5")]
    both = export(tmp_path, "--duplicates", "all", "--overwrite")
    assert len(both) == 5 and {pathlib.Path(r["run"]).name for r in both} == {"old", "new"}


def test_runs_without_config_or_evaluations_are_skipped(tmp_path, capsys):
    runs = tmp_path / "runs"
    make_run(runs / "ok", 1, 0, (2000, 0.2))
    make_run(runs / "no_config", 2, 0, (2000, 0.2), config=False)
    make_run(runs / "just_started", 3, 0)
    rows = export(tmp_path)
    assert {r["task_id"] for r in rows} == {"1"}
    err = capsys.readouterr().err
    assert "no_config (no config.yaml)" in err and "just_started (no evaluation yet)" in err


def test_tasks_filter_and_seed_renumbering(tmp_path):
    runs = tmp_path / "runs"
    for task in (1, 2):
        for seed in (3, 7):
            make_run(runs / f"t{task}_s{seed}", task, seed, (2000, 0.5))
    rows = export(tmp_path, "--tasks", "2", "--renumber-seeds")
    assert [(r["task_id"], r["seed"]) for r in rows] == [("2", "0"), ("2", "1")]


@pytest.mark.parametrize(
    "line, message",
    [("2000,1.5", "must be a fraction"), ("2000,abc", "must be numbers"), ("-2,0.5", "non-negative")],
)
def test_bad_evaluation_rows_are_rejected(tmp_path, line, message):
    run = make_run(tmp_path / "runs" / "r", 1, 0)
    with open(run / "evaluations.csv", "a") as handle:
        handle.write(line + ",-1.0,40.0,2026-01-01T00:00:00+00:00\n")
    with pytest.raises(SystemExit, match=message):
        export(tmp_path)


def test_incomplete_rows_and_empty_files_are_left_out(tmp_path, capsys):
    run = make_run(tmp_path / "runs" / "cut", 1, 0, (2000, 0.2), (4000, 0.4))
    with open(run / "evaluations.csv", "a") as handle:
        handle.write("6000,0.6")  # a write that failed after its first bytes
    merged = make_run(tmp_path / "runs" / "merged", 2, 0, (2000, 0.3))
    with open(merged / "evaluations.csv", "a") as handle:  # a cut row followed by the next one
        handle.write("4000,0.56000,0.9,-1.0,40.0,2026-01-01T00:00:00+00:00\n")
    empty = make_run(tmp_path / "runs" / "empty", 3, 0)
    (empty / "evaluations.csv").write_text("")
    rows = export(tmp_path)
    assert [(r["task_id"], r["decision"]) for r in rows] == [("1", "2000"), ("1", "4000"), ("2", "2000")]
    err = capsys.readouterr().err
    assert "1 incomplete row(s) of" in err and "cut" in err and "merged" in err
    assert "empty (no evaluation yet)" in err


def test_unreadable_evaluation_files_are_skipped(tmp_path, capsys):
    runs = tmp_path / "runs"
    make_run(runs / "ok", 1, 0, (2000, 0.2))
    headerless = make_run(runs / "headerless", 2, 0)
    (headerless / "evaluations.csv").write_text("2000,0.3,-1.0,40.0,2026-01-01T00:00:00+00:00\n")
    make_run(runs / "two_runs", 3, 0, (2000, 0.2), (4000, 0.4), (2000, 0.1))
    make_run(runs / "merged", 4, 0, (2000, 0.2), (304000, 0.4), (6000, 0.6))  # "30" and the row of 4000
    rows = export(tmp_path)
    assert {r["task_id"] for r in rows} == {"1"}
    err = capsys.readouterr().err
    assert "headerless/evaluations.csv (missing column(s) decision, success_rate, time)" in err
    assert "two_runs/evaluations.csv (the decision of line 4, 2000, does not follow 4000)" in err
    assert "merged/evaluations.csv (the decision of line 4, 6000, does not follow 304000)" in err


def test_dry_run_writes_nothing(tmp_path, capsys):
    make_run(tmp_path / "runs" / "t1_s0", 1, 0, (2000, 0.2), (4000, 0.3))
    assert lc.main([str(tmp_path / "runs"), "--suite", "s", "--method", "m", "--out-dir", str(tmp_path / "out"),
                    "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "1 run(s), 1 task(s), 1 seed(s)" in out and "4000" in out and "first eval" in out
    assert not (tmp_path / "out").exists()


def test_existing_output_needs_overwrite(tmp_path):
    make_run(tmp_path / "runs" / "t1_s0", 1, 0, (2000, 0.2))
    export(tmp_path)
    with pytest.raises(SystemExit, match="--overwrite"):
        export(tmp_path)
    export(tmp_path, "--overwrite")


def test_missing_paths_and_empty_roots_are_errors(tmp_path):
    with pytest.raises(SystemExit, match="does not exist"):
        export(tmp_path, root=tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="no evaluations.csv"):
        export(tmp_path, root=tmp_path / "empty")


def test_an_evaluations_file_can_be_named_directly(tmp_path):
    run = make_run(tmp_path / "runs" / "t1_s0", 1, 0, (2000, 0.2))
    rows = export(tmp_path, root=run / "evaluations.csv")
    assert [r["decision"] for r in rows] == ["2000"]
