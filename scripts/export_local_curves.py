#!/usr/bin/env python3
"""Export learning curves from local LIBERO runs for ``scripts/paper_tables.py``.

The local counterpart of ``scripts/export_wandb_curves.py``, for runs that did
not log to W&B or that are not synced yet. The training scripts
(``scripts/train.py`` and ``scripts/train_dsrl.py``) write two files into the
directory of a run, next to its ``checkpoints/``:

- ``evaluations.csv``: one row per evaluation, with ``decision`` (the decision
  counter, ``train/total_chunk_steps`` in W&B), ``success_rate`` (a fraction),
  ``avg_reward``, ``avg_steps`` and ``time`` (UTC, when the evaluation ended);
- ``config.yaml``: the resolved config, which W&B logs as the run config.

A run started again in the same directory (the launcher restarts an unfinished
AnchorQ run in place) moves the two files of the earlier attempt to
``previous_attempts/<n>/`` first. The evaluation scripts write no
``evaluations.csv``.

The script finds every ``evaluations.csv`` under the given paths (following
symbolic links), reads the task and the seed of its run from the
``config.yaml`` next to it (``env.task_id`` and ``training.seed``) and writes
``<out-dir>/<suite>__<method>.csv`` (format: the "Input format" section of
``scripts/paper_tables.py``), with the CSV writer of ``export_wandb_curves.py``.
Several attempts of one (task, seed) are handled as there (``--duplicates``);
the attempt whose first evaluation is the latest counts as the newest.

``--group`` keeps the runs whose ``logging.wandb_group`` is one of the given
groups. The launcher (``scripts/reproduce/launch.py``) sets the group of a run
to ``<group prefix><preset>``. Without ``--group``, the runs found must belong
to a single group; give the runs you start by hand a ``logging.wandb_group``
too, or point the paths at the runs of one preset only. Runs of different
algorithms (``alg.online_alg_name``) are never exported together. The script
only reads the runs.

A note on stderr (``[skip]``) lists what is left out: runs without a
``config.yaml`` or an evaluation, incomplete rows (from a failed write), and
evaluations files without their header or whose decisions do not increase
(rows of two runs in one file).

Examples
--------
    # runs of the launcher, in its default output root
    python scripts/export_local_curves.py outputs/reproduce --group anchorq_libero15 \\
        --suite libero15 --method anchorq
    python scripts/export_local_curves.py outputs/reproduce --group dsrl_libero15 \\
        --suite libero15 --method dsrl
    # list the runs that would be exported
    python scripts/export_local_curves.py outputs/reproduce --group dsrl_hard10 \\
        --suite hard10 --method dsrl --dry-run
    # then tabulate results/my_curves
    python scripts/paper_tables.py

Runs of releases before this script do not have these files. The RoboTwin runs
(``robotwin/``) do not write them either; export those from W&B.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import os
import pathlib
import re
import sys

import yaml

EVALUATIONS_FILE = "evaluations.csv"
CONFIG_FILE = "config.yaml"
GROUP_KEY = "logging.wandb_group"
ALGORITHM_KEY = "alg.online_alg_name"
# The ``time`` that SerialRunner writes last in every row; a row without it is
# incomplete (for example after a failed write).
TIME_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[+-]\d{2}:\d{2}|Z)")


def _load_wandb_exporter():
    """scripts/export_wandb_curves.py, which owns the CSV format and the duplicate rules."""
    name = "export_wandb_curves"
    if name in sys.modules:
        return sys.modules[name]
    path = pathlib.Path(__file__).resolve().with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look up their module while the class is built
    spec.loader.exec_module(module)
    return module


wc = _load_wandb_exporter()


def _walk(root):
    """Every evaluations file under ``root``, following symbolic links to
    directories, each directory once (also through a link loop)."""
    found, visited = [], set()
    for directory, subdirs, files in os.walk(root, followlinks=True):
        real = os.path.realpath(directory)
        if real in visited:
            subdirs[:] = []
            continue
        visited.add(real)
        subdirs.sort()
        if EVALUATIONS_FILE in files:
            found.append(pathlib.Path(directory) / EVALUATIONS_FILE)
    return found


def find_evaluation_files(paths):
    """Every evaluations file at or under ``paths``, each once, in a stable order."""
    found, seen = [], set()
    for text in paths:
        path = pathlib.Path(text)
        if path.is_dir():
            candidates = _walk(path)
        elif path.is_file() and path.name == EVALUATIONS_FILE:
            candidates = [path]
        elif path.exists():
            raise SystemExit(f"{path}: not a directory or an {EVALUATIONS_FILE}")
        else:
            raise SystemExit(f"{path} does not exist")
        for candidate in candidates:
            key = candidate.resolve()
            if key not in seen:
                seen.add(key)
                found.append(candidate)
    return found


def read_config(run_dir):
    """The run's config as a dict, or raise ValueError with the reason."""
    path = run_dir / CONFIG_FILE
    if not path.is_file():
        raise ValueError(f"no {CONFIG_FILE}")
    try:
        config = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"{CONFIG_FILE} is not valid YAML ({exc})") from None
    if not isinstance(config, dict):
        raise ValueError(f"{CONFIG_FILE} does not hold a mapping")
    return config


class Unreadable(ValueError):
    """An evaluations file that cannot be read as one run's evaluations."""


def read_points(path):
    """``(points, first_time, incomplete)``: the (decision, success_rate) rows of an
    evaluations file, the time of its first evaluation (None without rows) and the
    number of incomplete rows that were left out. Raises Unreadable for a file
    without its header or whose decisions do not increase."""
    points, first_time, incomplete, previous = [], None, 0, None
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return points, first_time, incomplete  # an empty file: started, no evaluation yet
        missing = [c for c in ("decision", "success_rate", "time") if c not in reader.fieldnames]
        if missing:
            raise Unreadable(f"missing column(s) {', '.join(missing)}")
        for line, row in enumerate(reader, start=2):
            if None in row or not TIME_PATTERN.fullmatch((row.get("time") or "").strip()):
                incomplete += 1  # cut off or merged with the next row
                continue
            try:
                decision = float(row["decision"])
                value = float(row["success_rate"]) if (row.get("success_rate") or "").strip() else None
            except (TypeError, ValueError):
                raise SystemExit(f"{path}:{line}: decision and success_rate must be numbers") from None
            if not (math.isfinite(decision) and decision >= 0):
                raise SystemExit(f"{path}:{line}: decision must be a non-negative number, not {row['decision']}")
            # One run evaluates at increasing decisions; anything else means rows of
            # two runs in one file, or two rows merged into one.
            if previous is not None and decision <= previous:
                raise Unreadable(f"the decision of line {line}, {row['decision']}, does not follow {wc.fmt_number(previous)}")
            previous = decision
            if value is None:
                continue  # the evaluation returned no success rate
            if not (math.isfinite(value) and 0.0 <= value <= 1.0):
                raise SystemExit(f"{path}:{line}: success_rate must be a fraction in [0, 1], not {row['success_rate']}")
            if first_time is None:
                first_time = row["time"].strip()
            points.append((decision, value))
    return points, first_time, incomplete


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("paths", nargs="+", help=f"run directories, directories to search, or {EVALUATIONS_FILE} files")
    parser.add_argument("--group", action="append", default=[], help=f"keep runs with this {GROUP_KEY} (repeatable)")
    parser.add_argument("--suite", required=True, help="suite name for the output: libero15 or hard10")
    parser.add_argument("--method", required=True, help="method key for the output, e.g. anchorq")
    parser.add_argument(
        "--task-key",
        action="append",
        default=[],
        help=f"config key holding the task, dotted (repeatable; default: {', '.join(wc.DEFAULT_TASK_KEYS)})",
    )
    parser.add_argument(
        "--seed-key",
        action="append",
        default=[],
        help=f"config key holding the seed, dotted (repeatable; default: {', '.join(wc.DEFAULT_SEED_KEYS)})",
    )
    parser.add_argument("--tasks", help="comma-separated tasks to keep (default: all)")
    parser.add_argument("--duplicates", choices=("merge", "latest", "all"), default="merge")
    parser.add_argument("--renumber-seeds", action="store_true", help="relabel seeds 0, 1, ... in sorted order")
    parser.add_argument("--out-dir", default=str(wc.DEFAULT_OUT_DIR), help="output directory (default: %(default)s)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    parser.add_argument("--dry-run", action="store_true", help="list the matching runs and exit")
    args = parser.parse_args(argv)
    if not wc.NAME_PATTERN.fullmatch(args.suite) or "__" in args.suite:
        parser.error("--suite must be letters, digits, '.', '-' or '_', without '__'")
    if not wc.NAME_PATTERN.fullmatch(args.method):
        parser.error("--method must be letters, digits, '.', '-' or '_'")
    args.task_key = args.task_key or list(wc.DEFAULT_TASK_KEYS)
    args.seed_key = args.seed_key or list(wc.DEFAULT_SEED_KEYS)
    args.task_list = [wc.as_id(t) for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    return args


def first_id(config, keys):
    for key in keys:
        found = wc.as_id(wc.lookup(config, key))
        if found is not None:
            return found
    return None


def _optional_text(config, key):
    value = wc.lookup(config, key)
    return None if value is None else str(value)


def _several(label, values):
    listed = ", ".join(sorted("none" if v is None else v for v in values))
    return f"the runs belong to several {label} ({listed})"


def main(argv=None):
    args = parse_args(argv)
    out_path = pathlib.Path(args.out_dir) / f"{args.suite}__{args.method}.csv"
    if out_path.exists() and not (args.overwrite or args.dry_run):
        raise SystemExit(f"{out_path} exists; pass --overwrite to replace it")
    files = find_evaluation_files(args.paths)
    if not files:
        raise SystemExit(f"no {EVALUATIONS_FILE} under {', '.join(args.paths)}")

    curves, skipped, groups, algorithms = [], [], set(), set()
    for path in files:
        run_dir = path.parent
        try:
            config = read_config(run_dir)
        except ValueError as exc:
            skipped.append(f"{run_dir} ({exc})")
            continue
        group = _optional_text(config, GROUP_KEY)
        if args.group and group not in args.group:
            continue
        task, seed = first_id(config, args.task_key), first_id(config, args.seed_key)
        if task is None or seed is None:
            skipped.append(f"{run_dir} (no task or seed in {CONFIG_FILE})")
            continue
        if args.task_list and task not in args.task_list:
            continue
        try:
            points, first_time, incomplete = read_points(path)
        except Unreadable as exc:
            skipped.append(f"{path} ({exc})")
            continue
        if incomplete:
            skipped.append(f"{incomplete} incomplete row(s) of {path}")
        if not points:
            skipped.append(f"{run_dir} (no evaluation yet)")
            continue
        curves.append(wc.RunCurve(str(run_dir), str(run_dir), first_time or "", task, seed, None, points))
        groups.add(group)
        algorithms.add(_optional_text(config, ALGORITHM_KEY))
    for note in skipped:
        print(f"[skip] {note}", file=sys.stderr)
    if not curves:
        which = f" of group(s) {', '.join(args.group)}" if args.group else ""
        raise SystemExit(f"none of the {len(files)} {EVALUATIONS_FILE} file(s) belongs to a run{which} to export")
    if len(algorithms) > 1:
        raise SystemExit(_several(f"algorithms ({ALGORITHM_KEY})", algorithms) + "; select one with --group or the paths")
    if len(groups) > 1 and not args.group:
        raise SystemExit(_several("groups", groups) + "; choose with --group (repeatable)")

    if args.dry_run:
        print(f"{'task':>6} {'seed':>6} {'evals':>6} {'last':>8}  {'first eval':<25}  run")
        for c in sorted(curves, key=lambda c: (wc.natural_key(c.task), wc.natural_key(c.seed), c.created_at)):
            last = wc.fmt_number(max(x for x, _y in c.points))
            print(f"{c.task:>6} {c.seed:>6} {len(c.points):>6} {last:>8}  {c.created_at:<25}  {c.id}")
        tasks, seeds = {c.task for c in curves}, {c.seed for c in curves}
        print(f"{len(curves)} run(s), {len(tasks)} task(s), {len(seeds)} seed(s) -> would write {out_path}")
        return 0

    wc.write_curves(curves, out_path, args.method, "curve", args.suite, args.duplicates, args.renumber_seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
