"""Tests for scripts/export_wandb_curves.py against a fake W&B API (no network)."""

from __future__ import annotations

import csv
import importlib.util
import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look up their module while the class is built
    spec.loader.exec_module(module)
    return module


ex = _load_module("export_wandb_curves", ROOT / "scripts" / "export_wandb_curves.py")
pt = _load_module("paper_tables", ROOT / "scripts" / "paper_tables.py")

X, Y = "train/total_chunk_steps", "eval/success_rate"


class FakeRun:
    def __init__(
        self, run_id, name, config, history, group="g", state="finished", created_at="2026-01-01T00:00:00", summary=None
    ):
        self.id, self.name, self.config, self.group, self.state = run_id, name, config, group, state
        self.created_at = created_at
        self.rows = history
        if summary is not None:
            self.summary = summary
        self.failures = 0  # raise this many transient errors first
        self.reads = 0

    def scan_history(self, keys=None, page_size=1000):
        self.reads += 1
        if self.failures:
            self.failures -= 1
            raise ConnectionError("transient")
        return iter([row for row in self.rows if all(k in row for k in keys)])

    def history(self, keys=None, samples=500, pandas=True):
        assert not pandas
        return [row for row in self.rows if all(k in row for k in keys)][:samples]


class FakeApi:
    """Mimics ``wandb.Api`` without lazy loading: ``runs()`` has no ``lazy`` argument."""

    def __init__(self, runs):
        self._runs = runs
        self.queries = []
        self.settings = {"base_url": "https://wandb.example"}

    def runs(self, path, filters=None, order="+created_at", per_page=50):
        self.queries.append((path, filters, order))
        return list(self._runs)  # ignores the filters: the script filters again


def evals(*pairs, extra=True):
    rows = [{X: x, Y: y, "_step": i} for i, (x, y) in enumerate(pairs)]
    if extra:  # training-only rows without an evaluation, and a broken evaluation
        rows += [{X: 1, "_step": 100}, {X: 3, Y: float("nan"), "_step": 101}, {X: 5, Y: None, "_step": 102}]
    return rows


def run_for(task, seed, *pairs, **kw):
    config = {"env": {"task_id": task}, "training": {"seed": seed}}
    return FakeRun(f"id{task}s{seed}{kw.get('created_at', '')}", f"t{task}_s{seed}", config, evals(*pairs), **kw)


def export(tmp_path, runs, *extra, api=None):
    api = api or FakeApi(runs)
    argv = ["me/proj", "--group", "g", "--suite", "mysuite", "--method", "mine", "--out-dir", str(tmp_path), *extra]
    assert ex.main(argv, api=api) == 0
    path = tmp_path / "mysuite__mine.csv"
    with open(path, newline="") as handle:
        return api, list(csv.DictReader(handle))


def test_round_trip_into_paper_tables(tmp_path):
    runs = [
        run_for(1, 0, (2000, 0.2), (4000, 0.4)),
        run_for(1, 1, (2000, 0.3), (4000, 0.5)),
        run_for(2, 0, (2000, 0.2), (4000, 0.4)),
        run_for(2, 1, (2000, 0.3), (4000, 0.5)),
        run_for(3, 0, (2000, 1.0), group="other"),  # another group: excluded
    ]
    api, rows = export(tmp_path, runs)
    assert api.queries == [("me/proj", {"group": {"$in": ["g"]}}, "+created_at")]
    assert list(rows[0]) == list(ex.COLUMNS) == list(pt.REQUIRED_COLUMNS)
    assert [(r["task_id"], r["seed"], r["decision"]) for r in rows[:2]] == [("1", "0", "2000"), ("1", "0", "4000")]
    assert len(rows) == 8 and {r["kind"] for r in rows} == {"curve"}
    data = pt.load_curves(tmp_path)
    cell = pt.compute_cell(data, "mysuite", "mine", 30_000, "interp", pt.Settings())
    assert cell.mean == pytest.approx(0.35) and cell.n_seeds == 2


def test_lazy_listing_is_turned_off_when_supported(tmp_path):
    class LazyApi(FakeApi):
        def runs(self, path, filters=None, order="+created_at", per_page=50, lazy=True):
            self.lazy = lazy
            return super().runs(path, filters, order, per_page)

    api = LazyApi([run_for(1, 0, (2000, 0.2))])
    export(tmp_path, None, api=api)
    assert api.lazy is False


def test_config_keys_flat_wrapped_and_custom():
    run = FakeRun("a", "n", {"env.task_id": 13.0, "training": {"seed": {"value": 2, "desc": None}}}, [])
    assert ex.identify(run, ex.DEFAULT_TASK_KEYS, None) == "13"
    assert ex.identify(run, ex.DEFAULT_SEED_KEYS, None) == "2"
    assert ex.identify(FakeRun("b", "n", {"cfg": {"my_task": "pick"}}, []), ["cfg.my_task"], None) == "pick"
    assert ex.identify(FakeRun("c", "n", {}, []), ex.DEFAULT_TASK_KEYS, None) is None


def test_task_and_seed_from_the_run_name(tmp_path, capsys):
    runs = [
        FakeRun("a", "abl_task7_seed3", {}, evals((2000, 0.5))),
        FakeRun("b", "abl_task8_seed1", {}, evals((2000, 0.5))),
        FakeRun("c", "other_task9_seed0", {}, evals((2000, 0.5))),  # dropped by --name-regex
        FakeRun("d", "abl_unnamed", {}, evals((2000, 0.5))),  # no task in the name
    ]
    extra = ["--name-regex", "^abl_", "--task-from-name", r"task(\d+)", "--seed-from-name", r"seed(\d+)"]
    _api, rows = export(tmp_path, runs, *extra)
    assert sorted((r["task_id"], r["seed"]) for r in rows) == [("7", "3"), ("8", "1")]
    assert "1 run(s) without a task or seed" in capsys.readouterr().err


def test_step_conversion_and_percent(tmp_path):
    runs = [run_for(1, 0, (1561, 50.0), (3123, 100.0))]
    _api, rows = export(tmp_path, runs, "--env-steps-per-x", "16", "--x-offset", "1", "--y-percent")
    assert [(r["decision"], r["success_rate"]) for r in rows] == [("2499.2", "0.5"), ("4998.4", "1.0")]


def test_values_outside_zero_one_are_rejected(tmp_path):
    with pytest.raises(SystemExit, match="--y-percent"):
        export(tmp_path, [run_for(1, 0, (2000, 50.0))])


def test_duplicate_runs(tmp_path):
    def attempts():
        old = run_for(1, 0, (2000, 0.1), (4000, 0.2), (6000, 0.3), created_at="2026-01-01T00:00:00")
        new = run_for(1, 0, (4000, 0.5), (6000, 0.6), (8000, 0.7), created_at="2026-01-02T00:00:00")
        return [new, old]

    _api, merged = export(tmp_path, attempts())
    assert [(r["decision"], r["success_rate"]) for r in merged] == [
        ("2000", "0.1"),
        ("4000", "0.5"),
        ("6000", "0.6"),
        ("8000", "0.7"),
    ]
    _api, latest = export(tmp_path, attempts(), "--duplicates", "latest", "--overwrite")
    assert [r["decision"] for r in latest] == ["4000", "6000", "8000"]
    _api, both = export(tmp_path, attempts(), "--duplicates", "all", "--overwrite")
    assert len(both) == 6 and len({r["run"] for r in both}) == 2


def test_robotwin_sweeps_pool_into_the_best_four_runs_per_task(tmp_path):
    # RoboTwin DSRL decisions execute 50 env steps. Two sweeps share the first
    # task; paper_tables.py keeps its 4 runs with the best final value.
    tasks = pt.SUITES["robotwin6"]["tasks"]
    first = [run_for(t, s, (5000, 0.2), (10000, 0.4), group="a") for t in tasks for s in range(4)]
    later = {"group": "b", "created_at": "2026-01-02T00:00:00"}
    second = [run_for(tasks[0], s, (5000, 0.6), (10000, 0.8), **later) for s in range(4)]
    argv = ["me/proj", "--group", "a", "--group", "b", "--suite", "robotwin6", "--method", "dsrl"]
    argv += ["--out-dir", str(tmp_path), "--env-steps-per-x", "50", "--duplicates", "all"]
    assert ex.main(argv, api=FakeApi(first + second)) == 0
    with open(tmp_path / "robotwin6__dsrl.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {r["decision"] for r in rows} == {"25000", "50000"}  # 250k and 500k env steps
    assert len({r["run"] for r in rows if r["task_id"] == tasks[0]}) == 8
    data = pt.load_curves(tmp_path)
    settings = pt.curve_settings(data, "robotwin6", "dsrl")
    assert settings.best_runs_per_task == 4
    cell = pt.compute_cell(data, "robotwin6", "dsrl", 500_000, "interp", settings)
    assert cell.mean == pytest.approx((0.8 + 5 * 0.4) / 6) and cell.n_seeds == 4


def test_constant_runs_keep_their_last_evaluation(tmp_path):
    runs = [
        FakeRun("a", "zs1", {"env": {"task_id": 1}, "seed": 0}, [{Y: 0.1}, {"other": 1}, {Y: 0.2}]),
        FakeRun("b", "zs2", {"env": {"task_id": 2}, "seed": 0}, [{Y: 0.6}]),
    ]
    _api, rows = export(tmp_path, runs, "--kind", "constant")
    assert [(r["task_id"], r["decision"], r["success_rate"], r["kind"]) for r in rows] == [
        ("1", "", "0.2", "constant"),
        ("2", "", "0.6", "constant"),
    ]


def test_constant_runs_prefer_the_summary_value(tmp_path):
    runs = [
        # the summary holds the final rate and no history is read
        FakeRun("a", "zs1", {"env": {"task_id": 1}, "seed": 0}, [{Y: 0.1}], summary={Y: 0.4}),
        # only the summary has it (e.g. ``wandb.run.summary[...] = rate``)
        FakeRun("b", "zs2", {"env": {"task_id": 2}, "seed": 0}, [], summary={Y: 0.3, "other": "x"}),
        # a summary without a usable number falls back to the history
        FakeRun("c", "zs3", {"env": {"task_id": 3}, "seed": 0}, [{Y: 0.7}], summary={Y: float("nan")}),
    ]
    _api, rows = export(tmp_path, runs, "--kind", "constant")
    assert [(r["task_id"], r["success_rate"]) for r in rows] == [("1", "0.4"), ("2", "0.3"), ("3", "0.7")]
    assert [run.reads for run in runs] == [0, 0, 1]


def test_seed_renumbering_and_task_filter(tmp_path):
    runs = [run_for(1, 1234, (2000, 0.1)), run_for(1, 42, (2000, 0.2)), run_for(5, 42, (2000, 0.3))]
    _api, rows = export(tmp_path, runs, "--renumber-seeds", "--tasks", "1")
    assert [(r["seed"], r["success_rate"]) for r in rows] == [("0", "0.2"), ("1", "0.1")]


def test_transient_errors_are_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "RETRY_BACKOFF_SECONDS", 0.0)
    run = run_for(1, 0, (2000, 0.2))
    run.failures = 2
    _api, rows = export(tmp_path, [run], "--retries", "2")
    assert run.reads == 3 and len(rows) == 1
    flaky = run_for(1, 0, (2000, 0.2))
    flaky.failures = 5
    with pytest.raises(SystemExit, match="could not read the history"):
        export(tmp_path, [flaky], "--retries", "1", "--overwrite")


def test_dry_run_reads_no_history(tmp_path, capsys):
    run = run_for(1, 0, (2000, 0.2))
    argv = ["me/proj", "--suite", "s", "--method", "m", "--out-dir", str(tmp_path), "--dry-run"]
    assert ex.main(argv, FakeApi([run])) == 0
    out = capsys.readouterr().out
    assert run.reads == 0 and "would write" in out and not list(tmp_path.iterdir())


def test_existing_output_needs_overwrite(tmp_path):
    (tmp_path / "mysuite__mine.csv").write_text("keep me\n")
    with pytest.raises(SystemExit, match="--overwrite"):
        export(tmp_path, [run_for(1, 0, (2000, 0.2))])
    assert (tmp_path / "mysuite__mine.csv").read_text() == "keep me\n"


@pytest.mark.parametrize(
    "argv",
    [
        ["proj", "--suite", "s", "--method", "m"],  # no entity
        ["me/proj", "--suite", "a__b", "--method", "m"],  # '__' separates suite and method
        ["me/proj", "--suite", "s", "--method", "m/../x"],
        ["me/proj", "--suite", "s", "--method", "m", "--task-from-name", "task\\d+"],  # no capture group
    ],
)
def test_bad_arguments_are_rejected(argv):
    with pytest.raises(SystemExit):
        ex.parse_args(argv)


def test_make_api_uses_wandb_ai_unless_wandb_base_url_is_set(monkeypatch):
    created = []
    fake_wandb = types.ModuleType("wandb")
    fake_wandb.Api = lambda **kwargs: created.append(kwargs) or object()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    ex.make_api(timeout=30)
    monkeypatch.setenv("WANDB_BASE_URL", "https://wandb.example.org/")
    ex.make_api(timeout=30)
    assert created == [
        {"overrides": {}, "timeout": 30},
        {"overrides": {"base_url": "https://wandb.example.org"}, "timeout": 30},
    ]


def test_suite_task_lists_match_paper_tables():
    assert ex.KNOWN_SUITES == {name: spec["tasks"] for name, spec in pt.SUITES.items()}
