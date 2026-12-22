"""Tests for scripts/paper_tables.py on small synthetic curves (CPU only, no network)."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import importlib.util
import io
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "paper_tables.py"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look up their module while the class is built
    spec.loader.exec_module(module)
    return module


pt = _load_module("paper_tables", SCRIPT)

BUDGETS = (250_000, 500_000)
LIBERO15, ROBOTWIN6 = pt.SUITES["libero15"]["tasks"], pt.SUITES["robotwin6"]["tasks"]


def P(task, seed, decision, value, run=""):
    return pt.Point(str(task), str(seed), None if decision is None else float(decision), float(value), run)


def cell_of(result, method, suite, budget):
    return dict(result.rows)[method][result.columns.index((suite, budget))]


def linear(suite, method, last=50_000):
    """Two seeds per task, evaluated every 2,000 decisions: seed s reads 0.1 s + decision / 100,000."""
    tasks = pt.SUITES[suite]["tasks"]
    points = [P(t, s, x, 0.1 * s + x / 100_000) for t in tasks for s in (0, 1) for x in range(2000, last + 1, 2000)]
    return pt.Curves(suite, method, "curve", points)


def write_csv(path, rows, header=pt.REQUIRED_COLUMNS):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


@pytest.fixture
def my_curves(tmp_path):
    """A directory as the export scripts write it, with two seeds per run unless noted.

    libero15: pi05_zeroshot (0.1 everywhere) and AnchorQ; hard10: DSRL, without a
    zero-shot file; the curves are ``linear``. robotwin6: AnchorQ at 30 env steps
    per decision, last evaluated at 480k env steps, and DSRL at 50 env steps per
    decision, pooled from two sweeps of 4 seeds (runs 1-4 on every task at 0.2,
    runs 5-8 on the first three tasks at 0.6).
    """
    out = tmp_path / "my_curves"
    out.mkdir()
    rows = [("pi05_zeroshot", t, s, "", 0.1, "constant") for t in LIBERO15 for s in (0, 1)]
    write_csv(out / "libero15__pi05_zeroshot.csv", rows)
    for suite, method in (("libero15", "anchorq"), ("hard10", "dsrl")):
        rows = [(method, p.task, p.seed, int(p.decision), p.value, "curve") for p in linear(suite, method).points]
        write_csv(out / f"{suite}__{method}.csv", rows)
    steps = range(2000, 16_001, 2000)
    rows = [("anchorq", t, s, x, 0.5 + 0.1 * s, "curve", 30) for t in ROBOTWIN6 for s in (0, 1) for x in steps]
    write_csv(out / "robotwin6__anchorq.csv", rows, (*pt.REQUIRED_COLUMNS, "env_steps_per_decision"))
    steps = range(1000, 10_001, 1000)
    rows = [("dsrl", t, s, x, 0.2, "curve", 50, s + 1) for t in ROBOTWIN6 for s in range(4) for x in steps]
    rows += [("dsrl", t, s, x, 0.6, "curve", 50, s + 5) for t in ROBOTWIN6[:3] for s in range(4) for x in steps]
    write_csv(out / "robotwin6__dsrl.csv", rows, (*pt.REQUIRED_COLUMNS, "env_steps_per_decision", "run"))
    return out


# ---------------------------------------------------------------------------
# tables and reading rules
# ---------------------------------------------------------------------------


def test_rule_paper_reads_each_table_with_its_own_rule():
    data = {(s, "anchorq"): linear(s, "anchorq") for s in ("libero15", "hard10", "robotwin6")}
    for key, own in (("1", "interp"), ("robotwin", "bins")):
        spec = pt.TABLES[key]
        assert spec.paper_rule == own
        paper = pt.build_table(data, spec, "paper", BUDGETS, spec.suites)
        assert paper.rule == own and {c.rule for _m, cells in paper.rows for c in cells} == {own}
        assert [c.mean for _m, cells in paper.rows for c in cells] == pytest.approx([0.3, 0.55] * len(spec.suites))
        hint = f"--rule paper reads {pt.table_name(spec)} with --rule {own} instead."
        other = "bins" if own == "interp" else "interp"
        assert hint in pt.build_table(data, spec, other, BUDGETS, spec.suites).notes
        for rule in ("paper", own):
            notes = pt.build_table(data, spec, rule, BUDGETS, spec.suites).notes
            assert not any("--rule paper" in note for note in notes), (key, rule)


def test_rule_paper_reads_a_methods_row_with_the_rule_of_the_first_table_that_lists_it():
    rows, suites = ("anchorq", "dsrl", "mine"), ("libero15", "robotwin6")
    data = {(s, m): linear(s, m) for s in suites for m in rows}
    spec = pt.TableSpec("custom", "t", rows, suites)
    result = pt.build_table(data, spec, "paper", BUDGETS, suites)
    assert result.rule == "paper"
    # Each row's cells: libero15 at 250k and 500k, then robotwin6 at 250k and 500k.
    listed = ["interp"] * 2 + ["bins"] * 2
    assert [c.rule for _m, cells in result.rows for c in cells] == listed * 2 + ["interp"] * 4
    assert (
        "--rule paper reads each row with the rule of the table that lists it: bins (Table 1's RoboTwin column)"
        " for AnchorQ (ours) (RoboTwin-6T); DSRL (RoboTwin-6T), interp for the other cells." in result.notes
    )
    assert {r["rule"] for r in pt.csv_rows(result)} == {"interp", "bins"}
    # One suite: the note names the rows without it.
    one = pt.TableSpec("custom", "t", ("anchorq", "mine"), ("robotwin6",))
    result = pt.build_table(data, one, "paper", BUDGETS, ("robotwin6",))
    assert [c.rule for _m, cells in result.rows for c in cells] == ["bins"] * 2 + ["interp"] * 2
    assert (
        "--rule paper reads each row with the rule of the table that lists it: bins (Table 1's RoboTwin column)"
        " for AnchorQ (ours), interp for the other cells." in result.notes
    )
    assert pt.paper_rule_for("anchorq", "robotwin6") == "bins"
    assert pt.paper_rule_for("dsrl", "hard10") == "interp"
    assert pt.paper_rule_for("mine", "robotwin6") == "interp"  # in no table


def test_bins_reads_a_curve_that_ends_one_bin_early_at_its_last_bin():
    # Evaluated every 2,000 decisions of 30 env steps, the last time at 16,000 (480k env steps).
    points = [P(t, s, 3 * x, 0.5 + 0.1 * s) for t in ROBOTWIN6 for s in (0, 1) for x in range(2000, 16_001, 2000)]
    data = {("robotwin6", "anchorq"): pt.Curves("robotwin6", "anchorq", "curve", points)}
    spec = pt.TABLES["robotwin"]
    paper = pt.build_table(data, spec, "paper", BUDGETS, spec.suites)
    cell = cell_of(paper, "anchorq", "robotwin6", 500_000)
    assert cell.ok and cell.read_at == 480_000 and pt.cell_marks(paper, "anchorq", "robotwin6", cell) == "‡"
    assert (pt.pct(cell.mean), pt.pct(cell.sem)) == ("55.0", "5.0")
    assert "‡ AnchorQ (ours), RoboTwin-6T 500k: read at 480k, the last bin of the curve" in paper.notes
    interp = pt.build_table(data, spec, "interp", BUDGETS, spec.suites)
    missing = cell_of(interp, "anchorq", "robotwin6", 500_000)
    assert not missing.ok and missing.missing == "curve ends at 480k env steps"
    assert f"{pt.MISSING} AnchorQ (ours), RoboTwin-6T 500k: curve ends at 480k env steps" in interp.notes


def test_min_task_frac_averages_the_tasks_still_running():
    # The first five tasks stop at 300k env steps; with --min-task-frac 0.66 a seed needs 10 of the 15 tasks.
    stops = {t: 30_000 if i < 5 else 50_000 for i, t in enumerate(LIBERO15)}
    points = [P(t, s, x, 0.5) for t in LIBERO15 for s in (0, 1) for x in range(2000, stops[t] + 1, 2000)]
    data = {("libero15", "anchorq"): pt.Curves("libero15", "anchorq", "curve", points)}
    args = pt.parse_args(["--min-task-frac", "0.66"])
    assert pt.curve_settings(data, "libero15", "anchorq", args).min_task_frac == 0.66
    result = pt.build_table(data, pt.TABLES["1"], "bins", BUDGETS, ("libero15",), args)
    late = cell_of(result, "anchorq", "libero15", 500_000)
    assert late.ok and late.partial and (late.min_tasks, late.n_tasks) == (10, 15)
    assert pt.cell_marks(result, "anchorq", "libero15", late) == "*"
    assert not cell_of(result, "anchorq", "libero15", 250_000).partial
    assert (
        "* AnchorQ (ours), LIBERO-15T 500k: averages as few as 10 of 15 tasks per seed;"
        " the other tasks have no data at this budget (min_task_frac=0.66)" in result.notes
    )
    assert pt.curve_settings(data, "libero15", "anchorq").min_task_frac == 1.0
    default = pt.build_table(data, pt.TABLES["1"], "bins", BUDGETS, ("libero15",))
    assert not cell_of(default, "anchorq", "libero15", 500_000).ok  # needs all 15 tasks


def test_pooled_robotwin_rows_keep_the_best_four_runs_per_task():
    points = [P(t, s, x, 0.2, run=str(s + 1)) for t in ROBOTWIN6 for s in range(4) for x in (25_000, 50_000)]
    points += [P(t, s, x, 0.6, run=str(s + 5)) for t in ROBOTWIN6[:3] for s in range(4) for x in (25_000, 50_000)]
    data = {("robotwin6", "dsrl"): pt.Curves("robotwin6", "dsrl", "curve", points)}
    assert pt.curve_settings(data, "robotwin6", "dsrl").best_runs_per_task == 4
    assert pt.max_runs_per_task(data[("robotwin6", "dsrl")], ROBOTWIN6) == 8
    result = pt.build_table(data, pt.TABLES["robotwin"], "interp", BUDGETS, ("robotwin6",))
    cell = cell_of(result, "dsrl", "robotwin6", 500_000)
    assert cell.mean == pytest.approx((3 * 0.6 + 3 * 0.2) / 6) and cell.sem == pytest.approx(0.0)
    assert cell.n_seeds == 4
    assert (
        "DSRL, RoboTwin-6T: of up to 8 pooled runs per task, the 4 with the highest final value are kept"
        " and paired by rank." in result.notes
    )
    # Without run labels the runs of a (task, seed) are averaged instead.
    plain = [dataclasses.replace(p, run="") for p in points]
    unpooled = {("robotwin6", "dsrl"): pt.Curves("robotwin6", "dsrl", "curve", plain)}
    settings = pt.curve_settings(unpooled, "robotwin6", "dsrl")
    assert settings.best_runs_per_task is None
    cell = pt.compute_cell(unpooled, "robotwin6", "dsrl", 500_000, "interp", settings)
    assert cell.mean == pytest.approx((3 * 0.4 + 3 * 0.2) / 6)
    notes = pt.build_table(unpooled, pt.TABLES["robotwin"], "interp", BUDGETS, ("robotwin6",)).notes
    assert not any("pooled" in note for note in notes)


def test_default_selection_adds_the_robotwin_table_only_when_its_curves_exist():
    def selection(data, *argv):
        return [(spec.key, suites) for spec, suites in pt.selected_tables(pt.parse_args(list(argv)), data)]

    data = {(s, "anchorq"): pt.Curves(s, "anchorq", "curve", []) for s in ("libero15", "hard10", "robotwin6")}
    libero = [("1", ("libero15", "hard10"))]
    assert selection(data) == selection(data, "--table", "all") == [*libero, ("robotwin", ("robotwin6",))]
    without = {key: curves for key, curves in data.items() if key[0] != "robotwin6"}
    assert selection(without) == libero
    assert selection(data, "--suite", "robotwin6") == [("robotwin", ("robotwin6",))]
    assert selection(data, "--suite", "hard10") == [("1", ("hard10",))]
    assert selection(data, "--table", "1") == libero
    assert selection(data, "--table", "robotwin") == [("robotwin", ("robotwin6",))]
    with pytest.raises(SystemExit, match="no curves for suite"):
        selection(without, "--suite", "robotwin6")


# ---------------------------------------------------------------------------
# aggregation semantics
# ---------------------------------------------------------------------------


def test_interp_run_is_linear_inside_and_undefined_outside():
    xs, ys = np.array([2000.0, 4000.0]), np.array([0.2, 0.4])
    out = pt.interp_run(xs, ys, np.array([0.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0]))
    assert np.isnan(out[[0, 1, 5]]).all()
    np.testing.assert_allclose(out[2:5], [0.2, 0.3, 0.4])


def test_interp_run_tolerates_float_noise_at_both_ends():
    xs, ys = np.array([2000.0, 49999.99999999999]), np.array([0.2, 0.6])
    out = pt.interp_run(xs, ys, np.array([1999.9999999999998, 50000.0, 50000.01]))
    np.testing.assert_allclose(out[:2], [0.2, 0.6])
    assert np.isnan(out[2])


def test_a_run_ending_a_float_ulp_before_the_budget_still_reads_it():
    points = [P("a", s, x, 0.5) for s in (0, 1) for x in (25000, 49999.99999999999)]
    data = {("s", "m"): pt.Curves("s", "m", "curve", points)}
    for rule in ("interp", "bins"):
        cell = pt.compute_cell(data, "s", "m", 500_000, rule, pt.Settings())
        assert cell.ok and cell.read_at is None and cell.rule == rule, rule
        assert cell.mean == pytest.approx(0.5)


def test_anchor_replaces_the_step_zero_point():
    xs, ys = np.array([0.0, 2000.0]), np.array([0.9, 0.2])
    out = pt.interp_run(xs, ys, np.array([0.0, 1000.0, 2000.0]), anchor=0.1)
    np.testing.assert_allclose(out, [0.1, 0.15, 0.2])


def test_baseline_anchors_are_per_task_zero_shot_means():
    base = [P("a", 0, None, 0.1), P("a", 1, None, 0.3), P("b", 0, None, 0.5)]
    data = {("s", pt.BASELINE_METHOD): pt.Curves("s", pt.BASELINE_METHOD, "constant", base)}
    anchors, fallback = pt.baseline_anchors(data, "s", ["a", "b"])
    assert anchors == pytest.approx({"a": 0.2, "b": 0.5})
    assert fallback == pytest.approx(0.35)


def test_the_anchor_does_nothing_without_zero_shot_curves():
    points = [P("a", s, x, 0.2 + 0.1 * s) for s in (0, 1) for x in (2000, 4000)]
    data = {("s", "m"): pt.Curves("s", "m", "curve", points)}
    assert pt.baseline_anchors(data, "s", ["a"]) is None
    for budget in (10_000, 20_000, 30_000, 50_000):
        for rule in ("interp", "bins"):
            anchored = pt.compute_cell(data, "s", "m", budget, rule, pt.Settings())
            plain = pt.compute_cell(data, "s", "m", budget, rule, pt.Settings(), anchor=False)
            assert repr(anchored) == repr(plain), (budget, rule)
    early = pt.compute_cell(data, "s", "m", 10_000, "interp", pt.Settings())
    assert not early.ok and early.missing == "no data before 20k env steps"
    # A zero-shot file of the suite defines the curve from step 0 on.
    data[("s", pt.BASELINE_METHOD)] = pt.Curves("s", pt.BASELINE_METHOD, "constant", [P("a", 0, None, 0.0)])
    early = pt.compute_cell(data, "s", "m", 10_000, "interp", pt.Settings())
    assert early.ok and early.mean == pytest.approx((0.1 + 0.15) / 2)


def test_zero_shot_rows_of_two_sweeps_are_averaged():
    # Task b, seed 0 was evaluated by two sweeps, exported into one file with --duplicates all.
    base = [P("a", 0, None, 0.2, run="x"), P("b", 0, None, 0.4, run="x"), P("b", 0, None, 0.8, run="y")]
    data = {("s", pt.BASELINE_METHOD): pt.Curves("s", pt.BASELINE_METHOD, "constant", base)}
    anchors, fallback = pt.baseline_anchors(data, "s", ["a", "b"])
    assert anchors == pytest.approx({"a": 0.2, "b": 0.6}) and fallback == pytest.approx(0.4)
    agg = pt.aggregate_constant(base, ["a", "b"], pt.Settings(min_seeds=1))
    assert agg["mean"] == pytest.approx(0.4) and agg["n_seeds"] == 1


def test_by_seed_averages_repeated_evaluations_and_drops_other_tasks():
    points = [P(1, 0, 2000, 0.2), P(1, 0, 2000, 0.4), P(1, 0, 4000, 0.5), P(2, 0, 2000, 1.0)]
    out = pt.by_seed(points, ["1"])
    assert set(out) == {"0"} and set(out["0"]) == {"1"}
    xs, ys = out["0"]["1"]
    np.testing.assert_allclose(xs, [2000, 4000])
    np.testing.assert_allclose(ys, [0.3, 0.5])


def test_aggregate_curve_averages_tasks_within_a_seed_first():
    # seed 0: (0.2 + 0.6) / 2 = 0.4; seed 1: (0.4 + 1.0) / 2 = 0.7
    points = [P("a", 0, 10, 0.2), P("b", 0, 10, 0.6), P("a", 1, 10, 0.4), P("b", 1, 10, 1.0)]
    agg = pt.aggregate_curve(points, ["a", "b"], [10.0], pt.Settings())
    assert agg["mean"][0] == pytest.approx(0.55)
    assert agg["sem"][0] == pytest.approx(np.std([0.4, 0.7], ddof=1) / np.sqrt(2))
    assert (agg["n_seeds"][0], agg["min_tasks"][0], agg["n_tasks"]) == (2, 2, 2)


def test_min_task_frac_and_min_seeds():
    # At decision 20, seed 1 has data for task a only.
    points = [
        P("a", 0, 10, 0.2),
        P("a", 0, 20, 0.2),
        P("b", 0, 10, 0.6),
        P("b", 0, 20, 0.6),
        P("a", 1, 10, 0.4),
        P("a", 1, 20, 0.4),
        P("b", 1, 10, 1.0),
    ]
    tasks, at = ["a", "b"], [20.0]
    strict = pt.aggregate_curve(points, tasks, at, pt.Settings())
    assert np.isnan(strict["mean"][0]) and strict["n_seeds"][0] == 1  # one complete seed < min_seeds
    one_seed = pt.aggregate_curve(points, tasks, at, pt.Settings(min_seeds=1))
    assert one_seed["mean"][0] == pytest.approx(0.4) and one_seed["sem"][0] == 0.0
    half = pt.aggregate_curve(points, tasks, at, pt.Settings(min_task_frac=0.5))
    assert half["mean"][0] == pytest.approx(0.4)  # seed 1 counts with its one task
    assert (half["n_seeds"][0], half["min_tasks"][0]) == (2, 1)


def test_needed_tasks():
    assert pt.needed_tasks(1.0, 15) == 15
    assert pt.needed_tasks(0.66, 15) == 10
    assert pt.needed_tasks(0.7, 10) == 7  # 0.7 * 10 is 7.000000000000001 in floating point


def test_aggregate_constant_is_seed_first():
    points = [P("a", 0, None, 0.1), P("b", 0, None, 0.3), P("a", 1, None, 0.3), P("b", 1, None, 0.5)]
    agg = pt.aggregate_constant(points, ["a", "b"], pt.Settings())
    assert agg["mean"] == pytest.approx(0.3)
    assert agg["sem"] == pytest.approx(np.std([0.2, 0.4], ddof=1) / np.sqrt(2))
    assert agg["n_seeds"] == 2 and not agg["partial"]


def test_bins_rule_interpolates_the_aggregate_not_the_runs():
    # The two seeds cross between the 24k and 26k bins. At 250k their
    # interpolated runs agree (SEM 0), while both bins have SEM 0.2.
    points = [P("a", 0, 24000, 0.2), P("a", 0, 26000, 0.6), P("a", 1, 24000, 0.6), P("a", 1, 26000, 0.2)]
    data = {("s", "m"): pt.Curves("s", "m", "curve", points)}
    interp = pt.compute_cell(data, "s", "m", 250_000, "interp", pt.Settings())
    bins = pt.compute_cell(data, "s", "m", 250_000, "bins", pt.Settings())
    assert interp.mean == pytest.approx(0.4) and interp.sem == pytest.approx(0.0)
    assert bins.mean == pytest.approx(0.4) and bins.sem == pytest.approx(0.2)


def test_bins_rule_reads_the_last_bin_at_most_one_bin_early():
    def cell(last_eval):
        points = [P("a", s, x, 0.5) for s in (0, 1) for x in range(5001, last_eval + 1, 2000)]
        data = {("s", "m"): pt.Curves("s", "m", "curve", points)}
        return pt.compute_cell(data, "s", "m", 500_000, "bins", pt.Settings())

    near = cell(49001)
    assert near.ok and near.read_at == 480_000 and near.mean == pytest.approx(0.5)
    far = cell(45001)
    assert not far.ok and far.missing == "curve ends at 450.01k env steps"


def test_missing_cells_say_why():
    points = [P("a", 0, 2000, 0.5), P("a", 0, 4000, 0.5)]
    data = {("s", "m"): pt.Curves("s", "m", "curve", points)}
    cell = pt.compute_cell(data, "s", "m", 30_000, "interp", pt.Settings())
    assert cell.missing == "only 1 seed(s) have data (--min-seeds 2)"
    early = pt.compute_cell(data, "s", "m", 10_000, "interp", pt.Settings(min_seeds=1), anchor=False)
    assert early.missing == "no data before 20k env steps"


def test_missing_cells_name_the_tasks_without_runs():
    points = [P("a", s, x, 0.5) for s in (0, 1) for x in (20_000, 30_000)]
    other = [P("b", 0, 1, 0.0)]  # another method's run puts task b into the suite
    data = {("s", "m"): pt.Curves("s", "m", "curve", points), ("s", "o"): pt.Curves("s", "o", "curve", other)}
    cell = pt.compute_cell(data, "s", "m", 250_000, "interp", pt.Settings())
    assert cell.missing == "no runs for 1 of the 2 tasks (b); min_task_frac=1 needs 2"
    assert pt.compute_cell(data, "s", "m", 250_000, "interp", pt.Settings(min_task_frac=0.5)).ok
    # every task has runs, but no single seed has all of them
    split = [P("a", 0, x, 0.5) for x in (20_000, 30_000)] + [P("b", 1, x, 0.5) for x in (20_000, 30_000)]
    data = {("s", "m"): pt.Curves("s", "m", "curve", split)}
    cell = pt.compute_cell(data, "s", "m", 250_000, "interp", pt.Settings())
    assert cell.missing == "no seed has runs for 2 of the 2 tasks (at most 1); min_task_frac=1"


def test_zero_shot_note_names_the_real_problem():
    one_seed = [P("a", 0, None, 0.2), P("b", 0, None, 0.4)]
    data = {("s", "zs"): pt.Curves("s", "zs", "constant", one_seed)}
    spec = pt.TableSpec("custom", "t", ("zs",), ("s",))
    notes = pt.build_table(data, spec, "interp", [250_000], ("s",)).notes
    assert "* zs, s 250k: only 1 seed(s) (--min-seeds 2), so its SEM is not defined" in notes
    two_seeds = [*one_seed, P("a", 1, None, 0.3)]
    data = {("s", "zs"): pt.Curves("s", "zs", "constant", two_seeds)}
    notes = pt.build_table(data, spec, "interp", [250_000], ("s",)).notes
    assert "* zs, s 250k: some seeds cover only 1 of 2 tasks" in notes


def test_best_runs_per_task_keeps_the_best_complete_runs():
    points = [
        P("a", 0, 10, 0.1, run="r1"),
        P("a", 0, 20, 0.2, run="r1"),
        P("a", 0, 10, 0.5, run="r2"),
        P("a", 0, 20, 0.9, run="r2"),
        P("a", 1, 10, 1.0, run="r3"),  # best final value, but stops before x_cap
    ]
    settings = pt.Settings(min_seeds=1, best_runs_per_task=1, x_cap=20)
    agg = pt.aggregate_curve(points, ["a"], [20.0], settings)
    assert agg["mean"][0] == pytest.approx(0.9)


def test_best_runs_break_ties_by_run_label_whatever_the_row_order():
    # Runs 9 and 10 tie on their final value; 9 sorts first (natural order) and takes rank 0.
    rows = [
        P("a", 0, 10, 0.2, run="10"),
        P("a", 0, 20, 0.5, run="10"),
        P("a", 0, 10, 0.4, run="9"),
        P("a", 0, 20, 0.5, run="9"),
    ]
    for order in (rows, rows[::-1]):
        best = pt.select_best_runs(pt.by_seed(order, ["a"], run_level=True), 2)
        assert [float(best[rank]["a"][1][0]) for rank in ("rank0", "rank1")] == [0.4, 0.2]


def test_pooled_best_of_n_needs_a_run_column_and_a_pooled_method():
    assert pt.method_settings("dsrl", None, "robotwin6", pooled=True).best_runs_per_task == 4
    assert pt.method_settings("dsrl", None, "robotwin6").best_runs_per_task is None
    assert pt.method_settings("dsrl", None, "hard10", pooled=True).best_runs_per_task is None
    assert pt.method_settings("anchorq", None, "robotwin6", pooled=True).best_runs_per_task is None
    args = pt.parse_args(["--best-runs-per-task", "2"])
    assert pt.method_settings("dsrl", args, "robotwin6", pooled=True).best_runs_per_task == 2


# ---------------------------------------------------------------------------
# formatting and input parsing
# ---------------------------------------------------------------------------


def test_pct_rounds_half_up():
    assert pt.pct(0.0725) == "7.3"  # f"{7.25:.1f}" would give 7.2
    assert pt.pct(0.0625) == "6.3"  # f"{6.25:.1f}" rounds half to even: 6.2
    assert pt.pct(0.57) == "57.0"  # 0.57 * 100 is 56.99999999999999
    assert pt.pct(0.0) == "0.0"


@pytest.mark.parametrize(
    ("text", "steps"),
    [("250k", 250_000), ("0.5M", 500_000), ("250_000", 250_000), ("1,000", 1000), (" 20K ", 20_000)],
)
def test_parse_budget(text, steps):
    assert pt.parse_budget(text) == steps


@pytest.mark.parametrize("text", ["abc", "-5k", "inf", ""])
def test_parse_budget_rejects_non_budgets(text):
    with pytest.raises(argparse.ArgumentTypeError):
        pt.parse_budget(text)


def test_the_docstring_documents_the_input_format():
    # scripts/export_wandb_curves.py and scripts/export_local_curves.py point to this section.
    section = pt.__doc__.partition("Input format\n------------\n")[2]
    assert ", ".join(pt.REQUIRED_COLUMNS) in section
    for column in ("decision", "success_rate", "kind", "suite", "env_steps_per_decision", "run"):
        assert f"``{column}``" in section, column


def test_load_curves_takes_suite_and_method_from_the_file_name(tmp_path):
    (tmp_path / "mysuite__mymethod.csv").write_text(
        "task_id,seed,decision,success_rate,kind\n7,0,2000,0.5,curve\n7.0,1,2000,0.7,curve\n"
    )
    data = pt.load_curves(tmp_path)
    curves = data[("mysuite", "mymethod")]
    assert curves.kind == "curve" and [p.task for p in curves.points] == ["7", "7"]
    assert pt.suite_tasks("mysuite", data) == ["7"]


def test_load_curves_converts_decisions_of_other_lengths(tmp_path):
    (tmp_path / "s__m.csv").write_text(
        "method,task_id,seed,decision,success_rate,kind,env_steps_per_decision,run\n"
        "m,a,0,2000,0.5,curve,30,1\n"
        "m,a,0,2000,0.6,curve,,2\n"  # empty: 10 env steps per decision
        "m,a,0,1000,0.7,curve,50,\n"
    )
    curves = pt.load_curves(tmp_path)[("s", "m")]
    assert [(p.decision, p.run) for p in curves.points] == [(6000.0, "1"), (2000.0, "2"), (5000.0, "")]
    assert curves.pooled


@pytest.mark.parametrize("value", ["0", "-30", "nan", "inf"])
def test_load_curves_rejects_bad_env_steps_per_decision(tmp_path, value):
    (tmp_path / "s__m.csv").write_text(
        f"method,task_id,seed,decision,success_rate,kind,env_steps_per_decision\nm,a,0,2000,0.5,curve,{value}\n"
    )
    with pytest.raises(SystemExit, match="env_steps_per_decision must be positive"):
        pt.load_curves(tmp_path)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("method,task_id,seed,decision,success_rate,kind\nm,1,0,2000,1.5,curve\n", "fraction"),
        ("method,task_id,seed,decision,success_rate,kind\nm,1,0,,0.5,curve\n", "finite decision"),
        ("method,task_id,seed,decision,success_rate,kind\nm,1,0,2000,0.5,curve\nm,2,0,,0.5,constant\n", "mixes"),
        ("method,task_id,seed,decision,success_rate,kind\nm,1,0,2000,0.5,trained\n", "kind must be"),
        ("method,task_id,seed,success_rate,kind\nm,1,0,0.5,curve\n", "missing column"),
    ],
)
def test_load_curves_rejects_bad_files(tmp_path, body, message):
    (tmp_path / "s__m.csv").write_text(body)
    with pytest.raises(SystemExit, match=message):
        pt.load_curves(tmp_path)


def test_the_default_curves_dir_is_where_the_export_scripts_write():
    exporter = _load_module("export_wandb_curves_for_paper_tables_tests", ROOT / "scripts" / "export_wandb_curves.py")
    assert pt.DEFAULT_CURVES_DIR == ROOT / "results" / "my_curves" == exporter.DEFAULT_OUT_DIR
    assert pt.parse_args([]).curves_dir == str(pt.DEFAULT_CURVES_DIR)


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------


def run_cli(*args, script=SCRIPT):
    return subprocess.run(
        [sys.executable, str(script), *map(str, args)], capture_output=True, text=True, check=False, timeout=300
    )


def test_cli_without_exported_curves_says_how_to_export_them(tmp_path):
    root = tmp_path.resolve()
    script = root / "scripts" / "paper_tables.py"  # a checkout without results/my_curves
    script.parent.mkdir()
    shutil.copy(SCRIPT, script)
    hint = "export curves first with scripts/export_wandb_curves.py (W&B runs) or scripts/export_local_curves.py"
    default = root / "results" / "my_curves"
    for argv in ((), ("--list",)):
        proc = run_cli(*argv, script=script)
        assert proc.returncode == 1 and proc.stdout == ""
        assert proc.stderr.startswith(f"curves directory {default} not found; {hint}"), proc.stderr
    default.mkdir(parents=True)
    (default / "notes.txt").write_text("not a curve\n")
    proc = run_cli(script=script)
    assert proc.returncode == 1 and proc.stderr.startswith(f"no *.csv curves in {default}; {hint}"), proc.stderr
    elsewhere = tmp_path / "elsewhere"
    proc = run_cli("--curves-dir", elsewhere, script=script)
    assert proc.returncode == 1 and proc.stderr.startswith(f"curves directory {elsewhere} not found; {hint}")


def test_cli_prints_every_table_that_has_curves(my_curves):
    proc = run_cli("--curves-dir", my_curves)
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert f"| π0.5 zero-shot | 10.0 ± 0.0 | 10.0 ± 0.0 | {pt.MISSING} | {pt.MISSING} |" in out
    assert f"| DSRL | {pt.MISSING} | {pt.MISSING} | 30.0 ± 5.0 † | 55.0 ± 5.0 † |" in out
    assert f"| AnchorQ (ours) | 30.0 ± 5.0 | 55.0 ± 5.0 | {pt.MISSING} | {pt.MISSING} |" in out
    assert "† DSRL+FRS: DSRL with its replay buffer pre-filled with flow-reversed demonstrations." in out
    assert f"| AnchorQ (ours) | 55.0 ± 5.0 | {pt.MISSING} |" in out
    assert "| DSRL | 40.0 ± 0.0 | 40.0 ± 0.0 |" in out
    assert "--rule paper reads Table 1's RoboTwin column with --rule bins instead." in out
    assert out.index("Table 1:") < out.index("Table 1, RoboTwin-6T column")
    # hard10 has no zero-shot file: its curves are not anchored, and nothing says so
    assert proc.stderr.splitlines() == ["[note] Table 1's RoboTwin column: no curves for pi05_zeroshot"]


def test_cli_rule_paper_and_the_robotwin_table(my_curves):
    proc = run_cli("--curves-dir", my_curves, "--table", "robotwin", "--rule", "paper")
    assert proc.returncode == 0, proc.stderr
    assert "LIBERO" not in proc.stdout and "(rule: bins)" in proc.stdout
    assert "| AnchorQ (ours) | 55.0 ± 5.0 | 55.0 ± 5.0 ‡ |" in proc.stdout
    assert "‡ AnchorQ (ours), RoboTwin-6T 500k: read at 480k, the last bin of the curve" in proc.stdout
    assert "DSRL, RoboTwin-6T: of up to 8 pooled runs per task, the 4 with the highest final value" in proc.stdout
    assert "Seeds per cell: 2, except DSRL (4)." in proc.stdout  # the 4 pseudo seeds of the pooled runs
    hard = run_cli("--curves-dir", my_curves, "--suite", "hard10")
    assert hard.returncode == 0 and "RoboTwin" not in hard.stdout, hard.stderr


def test_a_table_without_curves_is_skipped(tmp_path):
    # Only RoboTwin curves: the default selection still builds Table 1, which then has no rows.
    data = {("robotwin6", "anchorq"): linear("robotwin6", "anchorq")}
    for rule, applied in (("paper", "interp"), ("bins", "bins")):
        empty = pt.build_table(data, pt.TABLES["1"], rule, BUDGETS, ("libero15", "hard10"))
        assert empty.rows == [] and empty.skipped == ["pi05_zeroshot", "dsrl", "anchorq"]
        assert empty.rule == applied and pt.seed_note(empty) is None
    out = tmp_path / "curves"
    out.mkdir()
    steps = range(2000, 16_001, 2000)
    rows = [("anchorq", t, s, x, 0.5, "curve", 30) for t in ROBOTWIN6 for s in (0, 1) for x in steps]
    write_csv(out / "robotwin6__anchorq.csv", rows, (*pt.REQUIRED_COLUMNS, "env_steps_per_decision"))
    proc = run_cli("--curves-dir", out)
    assert proc.returncode == 0, proc.stderr
    assert "[note] Table 1: no curves for pi05_zeroshot, dsrl, anchorq" in proc.stderr
    assert "Table 1:" not in proc.stdout and "Table 1, RoboTwin-6T column" in proc.stdout


def test_cli_csv_and_latex_formats(my_curves):
    proc = run_cli("--curves-dir", my_curves, "--table", "robotwin", "--rule", "paper", "--format", "csv")
    assert proc.returncode == 0, proc.stderr
    rows = list(csv.DictReader(io.StringIO(proc.stdout)))
    assert list(rows[0]) == list(pt.CSV_FIELDS)
    assert len(rows) == 4 and {r["rule"] for r in rows} == {"bins"} and {r["table"] for r in rows} == {"robotwin"}
    late = next(r for r in rows if r["method"] == "anchorq" and r["budget_env_steps"] == "500000")
    assert (late["mean_pct"], late["read_at_env_steps"], late["flags"]) == ("55.0000", "480000", "‡")
    latex = run_cli("--curves-dir", my_curves, "--rule", "paper", "--format", "latex")
    assert latex.returncode == 0, latex.stderr
    assert "\\begin{tabular}" in latex.stdout and "\\bottomrule" in latex.stdout
    assert r"\multicolumn{2}{c}{10.0$\pm$0.0}" in latex.stdout  # a zero-shot row spans its budgets
    assert r"30.0$\pm$5.0$^{\dagger}$" in latex.stdout and r"55.0$\pm$5.0$^{\ddagger}$" in latex.stdout


def test_cli_lists_the_curves_found(my_curves):
    proc = run_cli("--curves-dir", my_curves, "--list")
    assert proc.returncode == 0, proc.stderr
    lines = {tuple(line.split()[:2]): line.split() for line in proc.stdout.splitlines()[1:]}
    assert set(lines) == {
        ("libero15", "pi05_zeroshot"),
        ("libero15", "anchorq"),
        ("hard10", "dsrl"),
        ("robotwin6", "anchorq"),
        ("robotwin6", "dsrl"),
    }
    assert lines[("libero15", "anchorq")][2:] == ["curve", "15/15", "2", "500k", "1"]
    assert lines[("robotwin6", "anchorq")][2:] == ["curve", "6/6", "2", "480k", "robotwin"]
    assert lines[("robotwin6", "dsrl")][2:] == ["curve", "6/6", "4", "500k", "robotwin"]


def test_cli_on_a_user_directory(tmp_path):
    rows = ["method,task_id,seed,decision,success_rate,kind"]
    rows += [f"mine,{t},{s},{x},{0.1 * s + x / 10_000},curve" for t in (1, 2) for s in (0, 1) for x in (2000, 4000)]
    (tmp_path / "mysuite__mine.csv").write_text("\n".join(rows) + "\n")
    proc = run_cli("--curves-dir", str(tmp_path), "--methods", "all", "--budgets", "20k,40k,60k")
    assert proc.returncode == 0, proc.stderr
    assert f"| mine | 25.0 ± 5.0 | 45.0 ± 5.0 | {pt.MISSING} |" in proc.stdout
    assert "curve ends at 40k env steps" in proc.stdout


def test_plot_writes_one_figure_per_table(my_curves, tmp_path, capsys):
    pytest.importorskip("matplotlib")
    figs = tmp_path / "figs"
    assert pt.main(["--curves-dir", str(my_curves), "--rule", "paper", "--plot", str(figs)]) == 0
    names = ["table1_curves.png", "table1_robotwin_curves.png"]
    assert sorted(p.name for p in figs.iterdir()) == names
    assert "Table 1" in capsys.readouterr().out
