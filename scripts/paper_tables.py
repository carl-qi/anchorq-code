#!/usr/bin/env python3
"""Tabulate success rates from the learning curves of your runs.

Reads the curve CSVs that scripts/export_wandb_curves.py (W&B runs) and
scripts/export_local_curves.py (local run directories) write to
results/my_curves/, and prints the success rate (%) at env-step budgets: mean
± SEM over seeds of each seed's average over the suite's tasks. The default
output has the layout of Table 1 (LIBERO-90 15-task and hard-10 splits) and
of its RoboTwin column (--table robotwin), with the rows that have curves;
--methods builds one table of any methods. A run's step-0 value is its task's
pi05_zeroshot rate if the suite has a pi05_zeroshot file (--no-anchor turns
this off). Needs numpy, and matplotlib for --plot.

Examples
--------
    python scripts/paper_tables.py                  # every table with curves in results/my_curves
    python scripts/paper_tables.py --rule paper     # each table read with its own rule (see --rule)
    python scripts/paper_tables.py --table robotwin --rule paper
    python scripts/paper_tables.py --methods anchorq,dsrl --suite hard10 --budgets 100k,250k,500k
    python scripts/paper_tables.py --format latex > tables.tex
    python scripts/paper_tables.py --list           # the curves found
    python scripts/paper_tables.py --plot figs/     # also one curve figure per table

Input format
------------
One CSV per (suite, method), named ``<suite>__<method>.csv``, with the columns

    method, task_id, seed, decision, success_rate, kind

``decision``      when the evaluation ran, in policy decisions (W&B
                  ``train/total_chunk_steps``); one LIBERO decision executes
                  10 env steps. Empty for ``kind=constant``.
``success_rate``  fraction in [0, 1].
``kind``          ``curve`` (training run, one row per evaluation) or
                  ``constant`` (evaluation-only zero-shot run, one row per
                  task and seed).

Optional columns:

``suite``         overrides the file-name prefix.
``env_steps_per_decision``
                  env steps one decision executes (default 10; RoboTwin: 30
                  for AnchorQ, 50 for DSRL). Decisions are converted to 10 env
                  steps on loading.
``run``           tells apart several runs of one (task, seed), as exported
                  with ``--duplicates all``. Only best-of-N uses it: the
                  robotwin6 ``dsrl`` row, which pools two sweeps, keeps the 4
                  runs of each task with the best final value and pairs them
                  by rank into pseudo seeds; --best-runs-per-task N does this
                  for every curve.

Rows that share (task, seed, decision) are averaged. The suites libero15,
hard10 and robotwin6 have fixed task lists; any other suite takes its tasks
from the data.
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib
import re
import sys
import warnings
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

MISSING = "\N{EN DASH}"  # an empty table cell

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_CURVES_DIR = REPO_ROOT / "results" / "my_curves"  # where the two export scripts write
EXPORT_HINT = (
    "export curves first with scripts/export_wandb_curves.py (W&B runs)"
    " or scripts/export_local_curves.py (local run directories)"
)

# The x unit everywhere below: one LIBERO decision, a 10-step action chunk. Files
# whose decisions execute another number of env steps (env_steps_per_decision)
# are converted to it on loading.
ENV_STEPS_PER_DECISION = 10
BIN_DECISIONS = 2000  # native evaluation cadence and the figures' x grid
X_TOL = 1e-6  # decisions: float noise allowed at a run's first and last evaluation
DEFAULT_X_MAX_DECISIONS = 50_000  # 500k env steps: the figures' x range
DEFAULT_BUDGETS = (250_000, 500_000)  # env steps
BASELINE_METHOD = "pi05_zeroshot"  # source of the step-0 anchor
DEFAULT_MIN_SEEDS = 2
RULES = ("interp", "bins", "paper")
REQUIRED_COLUMNS = ("method", "task_id", "seed", "decision", "success_rate", "kind")
KINDS = ("curve", "constant")

SUITES = {
    "libero15": {
        "label": "LIBERO-15T",
        "title": "LIBERO-90 15-task",
        "tasks": ("13", "31", "35", "41", "43", "44", "49", "52", "69", "73", "74", "75", "78", "79", "81"),
    },
    "hard10": {
        "label": "LIBERO Hard-10",
        "title": "LIBERO-90 hard-10",
        "tasks": ("1", "3", "18", "25", "36", "37", "49", "63", "69", "78"),
    },
    # RoboTwin 2.0, 6 bimanual tasks (task names, not ids).
    "robotwin6": {
        "label": "RoboTwin-6T",
        "title": "RoboTwin 2.0 6-task",
        "tasks": (
            "handover_block",
            "handover_mic",
            "place_cans_plasticbox",
            "lift_pot",
            "place_can_basket",
            "move_can_pot",
        ),
        # DSRL pools two 10-task sweeps, which share three of these tasks (up
        # to 8 runs per task): keep the 4 runs of each task with the best final
        # value. Applied only to files with a ``run`` column.
        "pooled_best_runs_per_task": {"dsrl": 4},
    },
}

# Label, LaTeX label and plot style of each method.
METHODS = {
    "pi05_zeroshot": {
        "label": "π0.5 zero-shot",
        "latex": r"$\pi_{0.5}$ zero-shot",
        "color": "#383835",
        "dash": (3, 1.6),
    },
    "dsrl": {"label": "DSRL", "color": "#D55E00"},
    "anchorq": {"label": "AnchorQ (ours)", "latex": r"\textsc{AnchorQ} (ours)", "color": "#009E73"},
}
FALLBACK_COLORS = ("#E69F00", "#000000", "#999999", "#F0E442", "#8C564B")


@dataclass(frozen=True)
class TableSpec:
    key: str
    title: str
    rows: tuple[str, ...]
    suites: tuple[str, ...]
    paper_rule: str = "interp"  # the rule --rule paper reads this table with
    marks: dict = field(default_factory=dict)  # (method, suite) or (method, suite, budget) -> static marker
    notes: dict = field(default_factory=dict)  # static marker -> footnote
    name: str = ""  # how notes name the table; default "Table <key>"
    figure: str = ""  # file stem of its --plot figure (without _curves); default "table<key>"
    own_suites_only: bool = False  # the default selection shows it only on its own suites


TABLES = {
    "1": TableSpec(
        key="1",
        title="Table 1: success rate (%) on the LIBERO-90 splits, mean ± SEM over seeds",
        rows=("pi05_zeroshot", "dsrl", "anchorq"),
        suites=("libero15", "hard10"),
        paper_rule="interp",
        marks={("dsrl", "hard10"): "†"},
        notes={"†": "DSRL+FRS: DSRL with its replay buffer pre-filled with flow-reversed demonstrations."},
    ),
    # Table 1's RoboTwin column, a table of its own so that the LIBERO table
    # keeps its layout.
    "robotwin": TableSpec(
        key="robotwin",
        title="Table 1, RoboTwin-6T column: success rate (%) on RoboTwin 2.0, mean ± SEM over seeds",
        rows=("pi05_zeroshot", "dsrl", "anchorq"),
        suites=("robotwin6",),
        paper_rule="bins",
        name="Table 1's RoboTwin column",
        figure="table1_robotwin",
        own_suites_only=True,
    ),
}


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Point:
    task: str
    seed: str
    decision: float | None  # None for kind=constant
    value: float
    run: str = ""


@dataclass
class Curves:
    """Every row of one method on one suite."""

    suite: str
    method: str
    kind: str
    points: list = field(default_factory=list)

    @property
    def pooled(self):
        """Whether rows carry ``run`` labels, i.e. several runs may share a (task, seed)."""
        return any(p.run for p in self.points)


def norm_id(text):
    """'13', '13.0' and ' 13 ' all mean task 13; other text is kept as given."""
    text = str(text).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    if math.isfinite(number) and number == int(number):
        return str(int(number))
    return text


def natural_key(text):
    return [(0, int(part), "") if part.isdigit() else (1, 0, part) for part in re.split(r"(\d+)", str(text)) if part]


def load_curves(directory):
    """``{(suite, method): Curves}`` from every ``*.csv`` in ``directory``."""
    directory = pathlib.Path(directory)
    if not directory.is_dir():
        raise SystemExit(f"curves directory {directory} not found; {EXPORT_HINT}")
    paths = sorted(directory.glob("*.csv"))
    if not paths:
        raise SystemExit(f"no *.csv curves in {directory}; {EXPORT_HINT}")
    data = {}
    for path in paths:
        stem_suite, sep, stem_method = path.stem.partition("__")
        with open(path, newline="") as handle:
            reader = csv.DictReader(handle)
            missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
            if missing and not (sep and missing == ["method"]):
                raise SystemExit(f"{path}: missing column(s) {', '.join(missing)} (need {', '.join(REQUIRED_COLUMNS)})")
            for line, rec in enumerate(reader, start=2):
                where = f"{path}:{line}"
                suite = (rec.get("suite") or "").strip() or (stem_suite if sep else "")
                method = (rec.get("method") or "").strip() or (stem_method if sep else "")
                if not suite or not method:
                    raise SystemExit(f"{where}: cannot tell the suite and method (name files <suite>__<method>.csv)")
                kind = (rec.get("kind") or "").strip() or "curve"
                if kind not in KINDS:
                    raise SystemExit(f"{where}: kind must be one of {', '.join(KINDS)}, got {kind!r}")
                task, seed = norm_id(rec.get("task_id") or ""), norm_id(rec.get("seed") or "")
                if not task or not seed:
                    raise SystemExit(f"{where}: empty task_id or seed")
                try:
                    value = float(rec["success_rate"])
                    raw_x = (rec.get("decision") or "").strip()
                    decision = float(raw_x) if kind == "curve" and raw_x else None
                    raw_per = (rec.get("env_steps_per_decision") or "").strip()
                    per_decision = float(raw_per) if kind == "curve" and raw_per else ENV_STEPS_PER_DECISION
                except (TypeError, ValueError) as exc:
                    raise SystemExit(f"{where}: {exc}") from None
                if kind == "curve" and (decision is None or not math.isfinite(decision)):
                    raise SystemExit(f"{where}: a curve row needs a finite decision")
                if not (math.isfinite(per_decision) and per_decision > 0):
                    raise SystemExit(f"{where}: env_steps_per_decision must be positive, got {raw_per!r}")
                if kind == "curve" and per_decision != ENV_STEPS_PER_DECISION:
                    decision = decision * per_decision / ENV_STEPS_PER_DECISION  # to 10-env-step decisions
                if not 0.0 <= value <= 1.0:
                    raise SystemExit(f"{where}: success_rate must be a fraction in [0, 1], got {value}")
                curves = data.setdefault((suite, method), Curves(suite, method, kind))
                if curves.kind != kind:
                    raise SystemExit(f"{where}: {suite}/{method} mixes kind={curves.kind} and kind={kind}")
                curves.points.append(Point(task, seed, decision, value, (rec.get("run") or "").strip()))
    return data


def suite_tasks(suite, data):
    """The registered task list, or every task seen for an unregistered suite."""
    if suite in SUITES:
        return list(SUITES[suite]["tasks"])
    seen = {p.task for (s, _m), curves in data.items() if s == suite for p in curves.points}
    return sorted(seen, key=natural_key)


def suite_order(suite):
    return (0, list(SUITES).index(suite), "") if suite in SUITES else (1, 0, suite)


def method_order(method):
    return (0, list(METHODS).index(method), "") if method in METHODS else (1, 0, method)


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    min_task_frac: float = 1.0
    min_seeds: int = DEFAULT_MIN_SEEDS
    best_runs_per_task: int | None = None
    x_cap: float = DEFAULT_X_MAX_DECISIONS  # best-of-N ranks only runs reaching this decision


def method_settings(method, args=None, suite=None, pooled=False):
    """The aggregation settings of ``method``: the defaults, overridden by the command line.

    ``pooled`` (the curves have ``run`` labels) adds the suite's best-of-N
    setting for the method, if it has one (RoboTwin DSRL).
    """
    frac, best = 1.0, None
    if pooled:
        best = SUITES.get(suite, {}).get("pooled_best_runs_per_task", {}).get(method)
    min_seeds, x_cap = DEFAULT_MIN_SEEDS, DEFAULT_X_MAX_DECISIONS
    if args is not None:
        frac = args.min_task_frac if args.min_task_frac is not None else frac
        best = args.best_runs_per_task if args.best_runs_per_task is not None else best
        min_seeds = args.min_seeds
        x_cap = args.x_max / ENV_STEPS_PER_DECISION
    return Settings(float(frac), int(min_seeds), int(best) if best else None, float(x_cap))


def curve_settings(data, suite, method, args=None):
    """``method_settings`` for the curves of ``method`` on ``suite``."""
    curves = data.get((suite, method))
    return method_settings(method, args, suite, bool(curves is not None and curves.pooled))


def by_seed(points, tasks, run_level=False):
    """``{seed: {task: (decisions, values)}}`` for the given tasks.

    Rows that share (seed, task, decision) are averaged. Constant rows sit at
    decision 0. With ``run_level`` every (run, seed) stays a separate key.
    """
    wanted = set(tasks)
    buckets = {}
    for p in points:
        if p.task not in wanted:
            continue
        seed = f"{p.run}:{p.seed}" if run_level else p.seed
        x = 0.0 if p.decision is None else float(p.decision)
        buckets.setdefault((seed, p.task), {}).setdefault(x, []).append(p.value)
    out = {}
    for (seed, task), steps in buckets.items():
        xs = np.array(sorted(steps), dtype=float)
        ys = np.array([float(np.mean(steps[x])) for x in xs], dtype=float)
        out.setdefault(seed, {})[task] = (xs, ys)
    return out


def select_best_runs(per_run, best_n, require_x=None):
    """Keep the ``best_n`` runs per task with the highest final value.

    Rank r becomes pseudo seed ``rank<r>``, so each pseudo seed holds one run
    of every task. Only runs that reach ``require_x`` are ranked, provided at
    least ``best_n`` of them do.
    """
    by_task = {}
    for run_key in sorted(per_run, key=natural_key):
        for task, series in per_run[run_key].items():
            by_task.setdefault(task, []).append(series)
    out = {}
    for task, entries in by_task.items():
        pool = entries
        if require_x is not None:
            full = [series for series in entries if series[0][-1] >= require_x - X_TOL]
            if len(full) >= best_n:
                pool = full
        pool = sorted(pool, key=lambda series: float(series[1][-1]), reverse=True)
        for rank, series in enumerate(pool[:best_n]):
            out.setdefault(f"rank{rank}", {})[task] = series
    return out


def interp_run(xs, ys, at, anchor=None):
    """One run linearly interpolated at ``at``; NaN outside its evaluations.

    ``anchor`` replaces every point at x <= 0 by the single point (0, anchor).
    A point within ``X_TOL`` outside either end takes that end's value.
    """
    if anchor is not None:
        keep = xs > 0
        xs = np.concatenate(([0.0], xs[keep]))
        ys = np.concatenate(([float(anchor)], ys[keep]))
    out = np.full(at.shape, np.nan)
    inside = (at >= xs[0] - X_TOL) & (at <= xs[-1] + X_TOL)
    if inside.any():
        out[inside] = np.interp(at[inside], xs, ys)  # np.interp clamps to the end values
    return out


def needed_tasks(min_task_frac, n_tasks):
    # The epsilon only absorbs float error, e.g. 0.7 * 10 = 7.000000000000001.
    return max(1, math.ceil(min_task_frac * n_tasks - 1e-9))


def aggregate_curve(points, tasks, at, settings, anchors=None):
    """Seed-first mean and SEM of the suite average at the decisions ``at``.

    Returns arrays ``mean``, ``sem`` (fractions; NaN where undefined),
    ``n_seeds`` and ``min_tasks`` (fewest tasks behind any contributing seed),
    plus ``n_tasks``.
    """
    at = np.atleast_1d(np.asarray(at, dtype=float))
    n_tasks = len(tasks)
    best = settings.best_runs_per_task
    per_seed = by_seed(points, tasks, run_level=bool(best))
    if best:
        per_seed = select_best_runs(per_seed, best, settings.x_cap)
    if not per_seed or not n_tasks:
        return {
            "mean": np.full(at.shape, np.nan),
            "sem": np.full(at.shape, np.nan),
            "n_seeds": np.zeros(at.shape, int),
            "min_tasks": np.zeros(at.shape, int),
            "n_tasks": n_tasks,
        }
    anchor_map, anchor_default = anchors if anchors else ({}, None)
    need = needed_tasks(settings.min_task_frac, n_tasks)
    seed_means, seed_cover = [], []
    for seed in sorted(per_seed, key=natural_key):
        stacked = np.full((n_tasks, at.size), np.nan)
        for i, task in enumerate(tasks):
            if task in per_seed[seed]:
                xs, ys = per_seed[seed][task]
                stacked[i] = interp_run(xs, ys, at, anchor_map.get(task, anchor_default))
        covered = np.sum(~np.isnan(stacked), axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(stacked, axis=0)
        seed_means.append(np.where(covered >= need, mean, np.nan))
        seed_cover.append(covered)
    stack, cover = np.vstack(seed_means), np.vstack(seed_cover).astype(float)
    n = np.sum(~np.isnan(stack), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(stack, axis=0)
        std = np.nanstd(stack, axis=0, ddof=1)
        cover[np.isnan(stack)] = np.nan
        min_tasks = np.nan_to_num(np.nanmin(cover, axis=0), nan=0.0).astype(int)
    enough = n >= max(settings.min_seeds, 1)
    sem = np.where(n >= 2, std / np.sqrt(np.maximum(n, 1)), 0.0)
    return {
        "mean": np.where(enough, mean, np.nan),
        "sem": np.where(enough, sem, np.nan),
        "n_seeds": n,
        "min_tasks": np.where(enough, min_tasks, 0),
        "n_tasks": n_tasks,
    }


def aggregate_constant(points, tasks, settings):
    """Zero-shot rows: per seed the mean over the tasks it has, then mean and SEM."""
    per_seed = by_seed(points, tasks)
    if not per_seed:
        return None
    arr = np.array([np.mean([ys[-1] for _xs, ys in per_seed[s].values()]) for s in per_seed], dtype=float)
    min_tasks = min(len(task_map) for task_map in per_seed.values())
    return {
        "mean": float(arr.mean()),
        "sem": float(arr.std(ddof=1) / math.sqrt(arr.size)) if arr.size >= 2 else 0.0,
        "n_seeds": int(arr.size),
        "min_tasks": min_tasks,
        "n_tasks": len(tasks),
        "partial": arr.size < max(settings.min_seeds, 1) or min_tasks < len(tasks),
    }


def baseline_anchors(data, suite, tasks):
    """Per-task zero-shot rate (mean over seeds) and the suite mean as fallback."""
    base = data.get((suite, BASELINE_METHOD))
    if base is None:
        return None
    by_task = {}
    for task_map in by_seed(base.points, tasks).values():
        for task, (_xs, ys) in task_map.items():
            by_task.setdefault(task, []).append(float(ys[-1]))
    anchors = {task: float(np.mean(vals)) for task, vals in by_task.items()}
    if not anchors:
        return None
    return anchors, float(np.mean(list(anchors.values())))


def curve_span(points, tasks, settings, anchors=None):
    """(first, last) decision at which the aggregate is defined, or None."""
    xs = {p.decision for p in points if p.decision is not None} | ({0.0} if anchors else set())
    xs = np.array(sorted(xs), dtype=float)
    valid = ~np.isnan(aggregate_curve(points, tasks, xs, settings, anchors)["mean"])
    return (float(xs[valid][0]), float(xs[valid][-1])) if valid.any() else None


# ---------------------------------------------------------------------------
# table cells
# ---------------------------------------------------------------------------


@dataclass
class Cell:
    mean: float = math.nan  # fraction
    sem: float = math.nan
    n_seeds: int = 0
    min_tasks: int = 0
    n_tasks: int = 0
    constant: bool = False
    partial: bool = False  # some seed lacks tasks (or, for zero-shot rows, too few seeds)
    read_at: float | None = None  # env steps actually read, if not the budget
    missing: str = ""  # why there is no value
    rule: str = ""  # the --rule this cell was read with (interp or bins)
    budget: int | None = None  # the budget (env steps) of the column

    @property
    def ok(self):
        return not math.isnan(self.mean)


def _cell_from(agg, i):
    return Cell(
        float(agg["mean"][i]),
        float(agg["sem"][i]),
        int(agg["n_seeds"][i]),
        int(agg["min_tasks"][i]),
        agg["n_tasks"],
        partial=int(agg["min_tasks"][i]) < agg["n_tasks"],
    )


def read_bins(points, tasks, x, settings, anchors):
    """``--rule bins``: the 2,000-decision binned aggregate read at decision ``x``."""
    hi = math.ceil(x / BIN_DECISIONS - 1e-9) * BIN_DECISIONS
    grid = np.arange(0.0, hi + BIN_DECISIONS / 2, BIN_DECISIONS)
    agg = aggregate_curve(points, tasks, grid, settings, anchors)
    mean, sem = agg["mean"], agg["sem"]
    i_hi = grid.size - 1
    on_grid = abs(grid[i_hi] - x) < 1e-6
    i_lo = i_hi if on_grid else i_hi - 1
    if not (np.isnan(mean[i_lo]) or np.isnan(mean[i_hi])):
        if on_grid:
            return _cell_from(agg, i_hi)
        w = (x - grid[i_lo]) / BIN_DECISIONS
        cell = _cell_from(agg, i_lo)
        cell.mean = float((1 - w) * mean[i_lo] + w * mean[i_hi])
        cell.sem = float((1 - w) * sem[i_lo] + w * sem[i_hi])
        cell.n_seeds = int(min(agg["n_seeds"][i_lo], agg["n_seeds"][i_hi]))
        cell.min_tasks = int(min(agg["min_tasks"][i_lo], agg["min_tasks"][i_hi]))
        cell.partial = cell.min_tasks < cell.n_tasks
        return cell
    # The curve stops before the budget: read its last bin, at most one bin early.
    for i in range(int(np.flatnonzero(grid <= x + 1e-6)[-1]), -1, -1):
        if not np.isnan(mean[i]):
            if x - grid[i] <= BIN_DECISIONS + 1e-6:
                cell = _cell_from(agg, i)
                cell.read_at = float(grid[i] * ENV_STEPS_PER_DECISION)
                return cell
            break
    return Cell(n_tasks=agg["n_tasks"])


def coverage_problem(points, tasks, settings):
    """Why no seed can ever average enough of the suite's tasks, or '' if one can."""
    need = needed_tasks(settings.min_task_frac, len(tasks))
    wanted = set(tasks)
    per_seed = {}
    for p in points:
        if p.task in wanted:
            per_seed.setdefault(p.seed, set()).add(p.task)
    seen = set().union(*per_seed.values()) if per_seed else set()
    if len(seen) < need:
        absent = [t for t in tasks if t not in seen]
        listed = ", ".join(absent[:8]) + (", ..." if len(absent) > 8 else "")
        return (
            f"no runs for {len(absent)} of the {len(tasks)} tasks ({listed});"
            f" min_task_frac={settings.min_task_frac:g} needs {need}"
        )
    most = max(len(found) for found in per_seed.values())
    if not settings.best_runs_per_task and most < need:
        return (
            f"no seed has runs for {need} of the {len(tasks)} tasks (at most {most});"
            f" min_task_frac={settings.min_task_frac:g}"
        )
    return ""


def compute_cell(data, suite, method, budget, rule, settings, anchor=True):
    """One table cell: ``method`` on ``suite`` at ``budget`` env steps under ``rule``."""
    cell = _compute_cell(data, suite, method, budget, rule, settings, anchor)
    cell.rule = rule
    cell.budget = budget
    return cell


def _compute_cell(data, suite, method, budget, rule, settings, anchor):
    curves = data.get((suite, method))
    tasks = suite_tasks(suite, data)
    if curves is None:
        return Cell(n_tasks=len(tasks), missing="no curves")
    if curves.kind == "constant":
        agg = aggregate_constant(curves.points, tasks, settings)
        if agg is None:
            return Cell(n_tasks=len(tasks), missing="no rows for this suite's tasks")
        return Cell(
            agg["mean"],
            agg["sem"],
            agg["n_seeds"],
            agg["min_tasks"],
            agg["n_tasks"],
            constant=True,
            partial=agg["partial"],
        )
    anchors = baseline_anchors(data, suite, tasks) if anchor else None
    x = budget / ENV_STEPS_PER_DECISION
    if rule == "bins":
        cell = read_bins(curves.points, tasks, x, settings, anchors)
    else:
        cell = _cell_from(aggregate_curve(curves.points, tasks, [x], settings, anchors), 0)
    if not cell.ok:
        loose = Settings(settings.min_task_frac, 1, settings.best_runs_per_task, settings.x_cap)
        alone = aggregate_curve(curves.points, tasks, [x], loose, anchors)
        problem = coverage_problem(curves.points, tasks, settings)
        if problem:
            cell.missing = problem
        elif not np.isnan(alone["mean"][0]):
            cell.missing = f"only {int(alone['n_seeds'][0])} seed(s) have data (--min-seeds {settings.min_seeds})"
        else:
            span = curve_span(curves.points, tasks, settings, anchors)
            if span is None:
                cell.missing = "no data"
            elif x < span[0]:
                cell.missing = f"no data before {budget_label(span[0] * ENV_STEPS_PER_DECISION)} env steps"
            elif x > span[1]:
                cell.missing = f"curve ends at {budget_label(span[1] * ENV_STEPS_PER_DECISION)} env steps"
            else:
                cell.missing = "no data at this budget"
    return cell


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------


def parse_budget(text):
    """'250k', '0.5M', '250000' or '250_000' -> env steps (int)."""
    raw = str(text).strip().lower().replace("_", "").replace(",", "")
    scale = 1
    if raw.endswith("k"):
        raw, scale = raw[:-1], 1_000
    elif raw.endswith("m"):
        raw, scale = raw[:-1], 1_000_000
    try:
        value = float(raw) * scale
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a budget: {text!r} (try 250k or 500000)") from None
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"a budget is a non-negative number of env steps, got {text!r}")
    return round(value)


def budget_label(steps):
    steps = float(steps)
    if steps >= 1_000_000:
        return f"{steps / 1_000_000:g}M"
    if steps >= 1_000:
        return f"{steps / 1_000:g}k"
    return f"{steps:g}"


def pct(fraction, digits=1):
    """Percent, rounded half up after dropping float noise (0.0725 -> 7.3, not 7.2)."""
    value = Decimal(repr(round(fraction * 100.0, 9)))
    return str(value.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def latex_escape(text):
    return re.sub(r"([_%&#$])", r"\\\1", text)


def method_label(method, latex=False):
    spec = METHODS.get(method, {})
    if latex:
        return spec.get("latex") or latex_escape(spec.get("label", method))
    return spec.get("label", method)


def suite_label(suite):
    return SUITES.get(suite, {}).get("label", suite)


@dataclass
class TableResult:
    spec: TableSpec
    rule: str  # the rule actually applied; "paper" if the rows use different rules (see Cell.rule)
    budgets: tuple
    suites: tuple
    rows: list  # [(method, [Cell per (suite, budget), suite-major])]
    skipped: list  # methods without any curves
    notes: list  # footnote lines

    @property
    def columns(self):
        return [(s, b) for s in self.suites for b in self.budgets]


def table_name(spec):
    return spec.name or f"Table {spec.key}"


def paper_spec_for(method, suite):
    """The first table of TABLES that lists ``method`` on ``suite``, or None."""
    for spec in TABLES.values():
        if method in spec.rows and suite in spec.suites:
            return spec
    return None


def paper_rule_for(method, suite):
    """``--rule paper`` for a --methods row: the rule of the first table that lists it; interp if none does."""
    spec = paper_spec_for(method, suite)
    return spec.paper_rule if spec is not None else "interp"


def pooled_best(data, suite, method, args=None):
    """N if the suite's best-of-N setting applies to these curves (not one from --best-runs-per-task)."""
    if args is not None and args.best_runs_per_task is not None:
        return None
    curves = data.get((suite, method))
    if curves is None or curves.kind != "curve" or not curves.pooled:
        return None
    return SUITES.get(suite, {}).get("pooled_best_runs_per_task", {}).get(method)


def max_runs_per_task(curves, tasks):
    wanted = set(tasks)
    runs = {}
    for p in curves.points:
        if p.task in wanted:
            runs.setdefault(p.task, set()).add((p.run, p.seed))
    return max((len(found) for found in runs.values()), default=0)


def build_table(data, spec, rule, budgets, suites, args=None):
    anchor = not (args is not None and args.no_anchor)
    columns = [(s, b) for s in suites for b in budgets]

    def cell_rule(method, suite):
        if rule != "paper":
            return rule
        return spec.paper_rule if spec.key in TABLES else paper_rule_for(method, suite)

    rows, skipped = [], []
    for method in spec.rows:
        if not any((s, method) in data for s in suites):
            skipped.append(method)
            continue
        cells = []
        for s, b in columns:
            settings = curve_settings(data, s, method, args)
            cells.append(compute_cell(data, s, method, b, cell_rule(method, s), settings, anchor))
        rows.append((method, cells))
    applied = sorted({cell_rule(m, s) for m, _cells in rows for s in suites})
    if len(applied) == 1:
        effective = applied[0]
    elif applied:
        effective = "paper"  # a --methods table whose rows come from tables with different rules
    else:
        effective = spec.paper_rule if rule == "paper" else rule
    result = TableResult(spec, effective, tuple(budgets), tuple(suites), rows, skipped, [])

    used = {
        mark
        for m, cells in rows
        for (s, b), c in zip(columns, cells, strict=True)
        if c.ok
        for mark in (spec.marks.get((m, s)), spec.marks.get((m, s, b)))
    }
    notes = [f"{mark} {text}" for mark, text in spec.notes.items() if mark in used]
    for method, cells in rows:
        label = method_label(method)
        for (s, b), cell in zip(columns, cells, strict=True):
            settings = curve_settings(data, s, method, args)
            frac = settings.min_task_frac
            where = f"{label}, {suite_label(s)} {budget_label(b)}"
            if not cell.ok:
                if (s, method) in data:
                    notes.append(f"{MISSING} {where}: {cell.missing}")
                continue
            if cell.partial and cell.constant:
                why = []
                if cell.n_seeds < max(settings.min_seeds, 1):
                    why.append(
                        f"only {cell.n_seeds} seed(s) (--min-seeds {settings.min_seeds})"
                        + (", so its SEM is not defined" if cell.n_seeds < 2 else "")
                    )
                if cell.min_tasks < cell.n_tasks:
                    why.append(f"some seeds cover only {cell.min_tasks} of {cell.n_tasks} tasks")
                notes.append(f"* {where}: " + "; ".join(why))
            elif cell.partial:
                notes.append(
                    f"* {where}: averages as few as {cell.min_tasks} of {cell.n_tasks} tasks per seed;"
                    f" the other tasks have no data at this budget (min_task_frac={frac:g})"
                )
            if cell.read_at is not None:
                notes.append(f"‡ {where}: read at {budget_label(cell.read_at)}, the last bin of the curve")
    for method, cells in rows:
        for i, s in enumerate(suites):
            best = pooled_best(data, s, method, args)
            if best and any(c.ok for c in cells[i * len(budgets) : (i + 1) * len(budgets)]):
                pool = max_runs_per_task(data[(s, method)], suite_tasks(s, data))
                notes.append(
                    f"{method_label(method)}, {suite_label(s)}: of up to {pool} pooled runs per task, the"
                    f" {best} with the highest final value are kept and paired by rank."
                )
    seeds = seed_note(result)
    if seeds:
        notes.append(seeds)
    if any(c.constant and c.ok for _m, cells in rows for c in cells):
        notes.append("Zero-shot rows do not train, so they show the same value at every budget.")
    if spec.key in TABLES and rule != "paper" and effective != spec.paper_rule:
        notes.append(f"--rule paper reads {table_name(spec)} with --rule {spec.paper_rule} instead.")
    if effective == "paper":
        binned = {}  # the table a row's rule comes from -> its binned rows
        for m, _cells in rows:
            for s in suites:
                if cell_rule(m, s) == "bins":
                    source = table_name(paper_spec_for(m, s))
                    entry = method_label(m) + (f" ({suite_label(s)})" if len(suites) > 1 else "")
                    binned.setdefault(source, []).append(entry)
        parts = [f"bins ({source}) for {'; '.join(entries)}" for source, entries in binned.items()]
        notes.append(
            "--rule paper reads each row with the rule of the table that lists it: "
            + ", ".join(parts)
            + ", interp for the other cells."
        )
    result.notes = notes
    return result


def seed_note(result):
    """'Seeds per cell: 4, except DSRL (3).' -- the n behind each SEM."""
    entries = {
        method: [(s, b, c.n_seeds) for (s, b), c in zip(result.columns, cells, strict=True) if c.ok]
        for method, cells in result.rows
    }
    counts = [n for cells in entries.values() for _s, _b, n in cells]
    if not counts:
        return None
    common = max(sorted(set(counts)), key=counts.count)
    exceptions = []
    for method, cells in entries.items():
        odd = [(s, b, n) for s, b, n in cells if n != common]
        if not odd:
            continue
        label = method_label(method)
        if len(odd) == len(cells) and len({n for _s, _b, n in odd}) == 1:
            exceptions.append(f"{label} ({odd[0][2]})")
        else:
            where = ", ".join(f"{suite_label(s)} {budget_label(b)} ({n})" for s, b, n in odd)
            exceptions.append(f"{label} at {where}")
    return f"Seeds per cell: {common}" + (f", except {'; '.join(exceptions)}" if exceptions else "") + "."


def cell_marks(result, method, suite, cell):
    if not cell.ok:
        return ""
    marks = result.spec.marks.get((method, suite), "") + result.spec.marks.get((method, suite, cell.budget), "")
    if cell.partial:
        marks += "*"
    if cell.read_at is not None:
        marks += "‡"
    return marks


def render_markdown(result):
    head = ["Method"] + [f"{suite_label(s)} {budget_label(b)}" for s, b in result.columns]
    lines = [f"**{result.spec.title}** (rule: {result.rule})", ""]
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|:--|" + "--:|" * (len(head) - 1))
    for method, cells in result.rows:
        texts = []
        for (s, _b), cell in zip(result.columns, cells, strict=True):
            text = f"{pct(cell.mean)} ± {pct(cell.sem)}" if cell.ok else MISSING
            marks = cell_marks(result, method, s, cell)
            texts.append(f"{text} {marks}" if marks else text)
        lines.append("| " + " | ".join([method_label(method), *texts]) + " |")
    if result.notes:
        lines.append("")
        lines.extend(f"{note}  " for note in result.notes)  # two spaces: markdown line break
    return "\n".join(lines)


LATEX_MARKS = {"†": r"\dagger", "*": "*", "‡": r"\ddagger"}


def latex_cell(result, method, suite, cell):
    if not cell.ok:
        return "--"
    marks = "".join(LATEX_MARKS.get(m, "") for m in cell_marks(result, method, suite, cell))
    return f"{pct(cell.mean)}$\\pm${pct(cell.sem)}" + (f"$^{{{marks}}}$" if marks else "")


def render_latex(result):
    n_b = len(result.budgets)
    lines = [
        f"% {result.spec.title} (rule: {result.rule})",
        "\\begin{tabular}{l" + (" " + "c" * n_b) * len(result.suites) + "}",
        r"\toprule",
    ]
    groups = [f"\\multicolumn{{{n_b}}}{{c}}{{{latex_escape(suite_label(s))}}}" for s in result.suites]
    lines.append(" & " + " & ".join(groups) + r" \\")
    lines.append("".join(f"\\cmidrule(lr){{{2 + i * n_b}-{1 + (i + 1) * n_b}}}" for i in range(len(result.suites))))
    lines.append("Method & " + " & ".join(budget_label(b) for _s, b in result.columns) + r" \\")
    lines.append(r"\midrule")
    for method, cells in result.rows:
        texts = []
        for i, suite in enumerate(result.suites):
            block = cells[i * n_b : (i + 1) * n_b]
            if n_b > 1 and all(c.constant and c.ok for c in block):
                texts.append(f"\\multicolumn{{{n_b}}}{{c}}{{{latex_cell(result, method, suite, block[0])}}}")
            else:
                texts.extend(latex_cell(result, method, suite, c) for c in block)
        lines.append(" & ".join([method_label(method, latex=True), *texts]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    lines.extend(f"% {note}" for note in result.notes)
    return "\n".join(lines)


CSV_FIELDS = (
    "table",
    "rule",
    "suite",
    "method",
    "label",
    "budget_env_steps",
    "mean_pct",
    "sem_pct",
    "n_seeds",
    "min_tasks",
    "n_tasks",
    "read_at_env_steps",
    "flags",
)


def csv_rows(result):
    for method, cells in result.rows:
        for (s, b), cell in zip(result.columns, cells, strict=True):
            yield {
                "table": result.spec.key,
                "rule": cell.rule or result.rule,
                "suite": s,
                "method": method,
                "label": method_label(method),
                "budget_env_steps": b,
                "mean_pct": f"{100 * cell.mean:.4f}" if cell.ok else "",
                "sem_pct": f"{100 * cell.sem:.4f}" if cell.ok else "",
                "n_seeds": cell.n_seeds if cell.ok else 0,
                "min_tasks": cell.min_tasks if cell.ok else 0,
                "n_tasks": cell.n_tasks,
                "read_at_env_steps": "" if cell.read_at is None else int(cell.read_at),
                "flags": cell_marks(result, method, s, cell) if cell.ok else f"missing: {cell.missing}",
            }


# ---------------------------------------------------------------------------
# inventory and plots
# ---------------------------------------------------------------------------


def print_inventory(data, out=None):
    out = out or sys.stdout
    print(f"{'suite':<10} {'method':<32} {'kind':<8} {'tasks':>7} {'seeds':>5} {'last eval':>10}  tables", file=out)
    for (suite, method), curves in sorted(data.items(), key=lambda kv: (suite_order(kv[0][0]), method_order(kv[0][1]))):
        tasks = set(suite_tasks(suite, data))
        seen = {p.task for p in curves.points if p.task in tasks}
        seeds = {p.seed for p in curves.points}
        xs = [p.decision for p in curves.points if p.decision is not None]
        last = budget_label(max(xs) * ENV_STEPS_PER_DECISION) if xs else "-"
        tables = ",".join(k for k, t in TABLES.items() if method in t.rows and suite in t.suites) or "-"
        print(
            f"{suite:<10} {method:<32} {curves.kind:<8} {len(seen):>3}/{len(tasks):<3} {len(seeds):>5}"
            f" {last:>10}  {tables}",
            file=out,
        )


def figure_name(spec):
    """File stem of a table's --plot figure: table1, table1_robotwin, or selected."""
    if spec.key not in TABLES:
        return "selected"
    return spec.figure or f"table{spec.key}"


def plot_tables(data, results, out_dir, args):
    """One figure per table: suite-average success rate vs env steps, one panel per suite.

    Draws what ``--rule bins`` reads: mean +/- SEM on the 2,000-decision bins,
    zero-shot rows as dashed reference lines.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FuncFormatter
    except ImportError:
        raise SystemExit("--plot needs matplotlib (pip install matplotlib)") from None
    surface, ink, title_ink, grid_ink, spine_ink = "#fcfcfb", "#52514e", "#0b0b0b", "#e1e0d9", "#c3c2b7"
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x_max = args.x_max / ENV_STEPS_PER_DECISION
    grid = np.arange(0.0, x_max + BIN_DECISIONS / 2, BIN_DECISIONS)
    # A color belongs to a method, not to its position in a figure: registered
    # methods keep their color, others get a fallback by sorted name.
    unregistered = sorted({m for _s, m in data if not METHODS.get(m, {}).get("color")}, key=natural_key)
    colors = {m: spec["color"] for m, spec in METHODS.items()}
    colors.update({m: FALLBACK_COLORS[i % len(FALLBACK_COLORS)] for i, m in enumerate(unregistered)})
    written = []
    for result in results:
        methods = [m for m, _cells in result.rows]
        suites = [s for s in result.suites if any((s, m) in data for m in methods)]
        if not suites:
            continue
        fig, axes = plt.subplots(1, len(suites), figsize=(3.6 * len(suites), 3.4), squeeze=False, sharey=True)
        fig.patch.set_facecolor(surface)
        handles = {}
        for ax, suite in zip(axes[0], suites, strict=True):
            tasks = suite_tasks(suite, data)
            anchors = None if args.no_anchor else baseline_anchors(data, suite, tasks)
            for method in methods:
                curves = data.get((suite, method))
                if curves is None:
                    continue
                dash = METHODS.get(method, {}).get("dash")
                settings = curve_settings(data, suite, method, args)
                if curves.kind == "constant":
                    agg = aggregate_constant(curves.points, tasks, settings)
                    if agg is None:
                        continue
                    lo, mid, hi = (100 * (agg["mean"] + d * agg["sem"]) for d in (-1, 0, 1))
                    line = ax.axhline(mid, color=colors[method], linewidth=1.3, zorder=2)
                    line.set_dashes(list(dash or (5, 2)))
                    ax.axhspan(lo, hi, color=colors[method], alpha=0.08, linewidth=0, zorder=1)
                else:
                    agg = aggregate_curve(curves.points, tasks, grid, settings, anchors)
                    valid = ~np.isnan(agg["mean"])
                    if not valid.any():
                        continue
                    x = grid[valid] * ENV_STEPS_PER_DECISION
                    mean, sem = 100 * agg["mean"][valid], 100 * agg["sem"][valid]
                    (line,) = ax.plot(x, mean, color=colors[method], linewidth=1.6, solid_capstyle="round", zorder=3)
                    if dash:
                        line.set_dashes(list(dash))
                    ax.fill_between(x, mean - sem, mean + sem, color=colors[method], alpha=0.12, linewidth=0, zorder=2)
                handles.setdefault(method_label(method), line)
            ax.set_facecolor(surface)
            ax.set_xlim(0, x_max * ENV_STEPS_PER_DECISION)
            ax.set_ylim(0, 100)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: "0" if v == 0 else budget_label(v)))
            ax.grid(color=grid_ink, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(spine_ink)
                ax.spines[side].set_linewidth(0.8)
            ax.tick_params(colors=ink, labelsize=7.5, length=2.5)
            ax.set_title(SUITES.get(suite, {}).get("title", suite), color=title_ink, fontsize=9)
            ax.set_xlabel("Environment step", color=ink, fontsize=8)
        axes[0][0].set_ylabel("Success rate (%)", color=ink, fontsize=8)
        legend = fig.legend(
            list(handles.values()),
            list(handles),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=max(1, min(len(handles), 3 * len(suites) - 1)),
            frameon=False,
            fontsize=7.5,
            handlelength=2.6,
            columnspacing=1.2,
        )
        for text in legend.get_texts():
            text.set_color(ink)
        # Size the figure to the legend actually drawn: widen it if the legend
        # would be clipped, and reserve exactly the legend's height below the axes.
        fig.canvas.draw()
        box = legend.get_window_extent()
        width_in, height_in = box.width / fig.dpi, box.height / fig.dpi
        if width_in + 0.2 > fig.get_figwidth():
            fig.set_figwidth(width_in + 0.2)
        fig.tight_layout(rect=(0, min(0.6, (height_in + 0.08) / fig.get_figheight()), 1, 1))
        path = out_dir / f"{figure_name(result.spec)}_curves.{args.plot_format}"
        fig.savefig(path, dpi=200, facecolor=surface)
        plt.close(fig)
        written.append(path)
    return written


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------


def parse_list(text):
    return [item.strip() for item in str(text).split(",") if item.strip()]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--curves-dir",
        default=str(DEFAULT_CURVES_DIR),
        help="directory of <suite>__<method>.csv curves, as the export scripts write them (default: %(default)s)",
    )
    parser.add_argument(
        "--table",
        choices=(*TABLES, "all"),
        help="which table to print; robotwin is the RoboTwin-6T column of Table 1 (default: all)",
    )
    parser.add_argument(
        "--methods",
        help="comma-separated method keys for ONE table instead of tables 1 and robotwin; 'all' takes every"
        " method found",
    )
    parser.add_argument("--suite", help="comma-separated suites to show (default: each table's own)")
    parser.add_argument(
        "--budgets",
        default=",".join(budget_label(b) for b in DEFAULT_BUDGETS),
        help="comma-separated env-step budgets, e.g. 100k,250k,500k (default: %(default)s)",
    )
    parser.add_argument(
        "--rule",
        choices=RULES,
        default="interp",
        help="how a budget is read: interp interpolates every run at it; bins interpolates the aggregate of"
        " 2,000-decision (20k env-step) bins, the curves --plot draws, and reads a curve that ends at most one"
        " bin early at its last bin (‡); paper reads each row with the rule of the first table that lists it"
        " (interp for Table 1's LIBERO columns, bins for its RoboTwin column), interp if none does"
        " (default: interp)",
    )
    parser.add_argument("--format", choices=("markdown", "csv", "latex"), default="markdown")
    parser.add_argument("--list", action="store_true", help="list the curves found and exit")
    parser.add_argument("--min-seeds", type=int, default=DEFAULT_MIN_SEEDS, help="seeds a cell needs (default: 2)")
    parser.add_argument(
        "--min-task-frac",
        type=float,
        help="fraction of the suite's tasks a seed needs data for, for every method (default: 1)",
    )
    parser.add_argument(
        "--best-runs-per-task",
        type=int,
        help="keep the N runs of each task with the best final value, paired by rank (default: off; robotwin6"
        " dsrl files with a run column: 4)",
    )
    parser.add_argument(
        "--no-anchor", action="store_true", help="do not set each run's step-0 value to its task's pi05_zeroshot rate"
    )
    parser.add_argument("--plot", metavar="DIR", help="also write one curve figure per table into DIR (matplotlib)")
    parser.add_argument("--plot-format", choices=("png", "pdf", "svg"), default="png")
    parser.add_argument(
        "--x-max",
        type=parse_budget,
        default=DEFAULT_X_MAX_DECISIONS * ENV_STEPS_PER_DECISION,
        help="x range of --plot in env steps; best-of-N ranks the runs reaching it (default: 500k)",
    )
    args = parser.parse_args(argv)
    if args.methods and args.table:
        parser.error("use either --table or --methods")
    try:
        args.budget_list = [parse_budget(b) for b in parse_list(args.budgets)]
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    if not args.budget_list:
        parser.error("--budgets is empty")
    if args.min_seeds < 1:
        parser.error("--min-seeds must be at least 1")
    if args.min_task_frac is not None and not 0.0 < args.min_task_frac <= 1.0:
        parser.error("--min-task-frac must be in (0, 1]")
    if args.best_runs_per_task is not None and args.best_runs_per_task < 1:
        parser.error("--best-runs-per-task must be at least 1")
    if args.x_max <= 0:
        parser.error("--x-max must be positive")
    return args


def selected_tables(args, data):
    """[(TableSpec, suites)] for the tables of TABLES or for --methods."""
    present = sorted({s for s, _m in data}, key=suite_order)
    wanted = parse_list(args.suite) if args.suite else None
    if wanted:
        unknown = [s for s in wanted if s not in present]
        if unknown:
            raise SystemExit(f"no curves for suite(s) {', '.join(unknown)}; found: {', '.join(present)}")
    if args.methods:
        if args.methods.strip() == "all":
            pool = wanted or present
            rows = sorted({m for s, m in data if s in pool}, key=method_order)
        else:
            rows = parse_list(args.methods)
            found = {m for _s, m in data}
            unknown = [m for m in rows if m not in found]
            if unknown:
                raise SystemExit(f"no curves for method(s) {', '.join(unknown)}; found: {', '.join(sorted(found))}")
        suites = tuple(wanted or [s for s in present if any((s, m) in data for m in rows)])
        spec = TableSpec("custom", "Success rate (%), mean ± SEM over seeds", tuple(rows), suites)
        return [(spec, suites)]
    if args.table not in (None, "all"):
        spec = TABLES[args.table]
        return [(spec, tuple(wanted) if wanted else spec.suites)]
    # Every table. A table marked own_suites_only (the RoboTwin column) shows only
    # its own suites, and only those with curves; the LIBERO table shows every
    # other requested suite.
    claimed = {s for spec in TABLES.values() if spec.own_suites_only for s in spec.suites}
    out = []
    for spec in TABLES.values():
        if spec.own_suites_only:
            suites = tuple(s for s in (wanted or spec.suites) if s in spec.suites and s in present)
        else:
            suites = tuple(s for s in wanted if s not in claimed) if wanted else spec.suites
        if suites:
            out.append((spec, suites))
    return out


def main(argv=None):
    args = parse_args(argv)
    data = load_curves(args.curves_dir)
    if args.list:
        print_inventory(data)
        return 0
    results = []
    for spec, suites in selected_tables(args, data):
        result = build_table(data, spec, args.rule, args.budget_list, suites, args)
        if result.skipped:
            print(f"[note] {table_name(spec)}: no curves for {', '.join(result.skipped)}", file=sys.stderr)
        if result.rows:
            results.append(result)
    if not results:
        raise SystemExit(f"nothing to tabulate: none of the requested methods has curves in {args.curves_dir}")
    if args.format == "csv":
        writer = csv.DictWriter(sys.stdout, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for result in results:
            writer.writerows(csv_rows(result))
    else:
        render = render_latex if args.format == "latex" else render_markdown
        print("\n\n".join(render(result) for result in results))
    if args.plot:
        for path in plot_tables(data, results, args.plot, args):
            print(f"wrote {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
