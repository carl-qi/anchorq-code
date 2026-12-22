#!/usr/bin/env python3
"""Export learning curves from your own W&B runs for ``scripts/paper_tables.py``.

For every run of the selected group(s), reads one evaluation metric (default
``eval/success_rate``) against one step metric (default
``train/total_chunk_steps``) and writes ``<out-dir>/<suite>__<method>.csv``
(format: the "Input format" section of ``scripts/paper_tables.py``). Each run
must be one (task, seed); both are read from the run config (``env.task_id``
and ``training.seed`` by default) or from the run name. For ``--kind constant``
(evaluation-only runs) the value is the metric in the run summary, i.e. its
final value, or else the last value in the run history.

The script is read-only: it lists runs and reads their config and history
through the public W&B API, and never writes to W&B. It talks to
https://api.wandb.ai unless WANDB_BASE_URL points at another server. Log in
with ``wandb login`` or set WANDB_API_KEY. Needs ``pip install wandb``.

Examples
--------
    # training runs: one CSV per (suite, method), one invocation each
    python scripts/export_wandb_curves.py ENTITY/PROJECT --group my_anchorq_libero15 \\
        --suite libero15 --method anchorq
    # evaluation-only zero-shot runs: one constant row per (task, seed)
    python scripts/export_wandb_curves.py ENTITY/PROJECT --group my_pi05_eval \\
        --suite libero15 --method pi05_zeroshot --kind constant
    # check what would be exported, without reading any history
    python scripts/export_wandb_curves.py ENTITY/PROJECT --group my_dsrl --suite hard10 --method dsrl --dry-run
    # RoboTwin DSRL pooled from two sweeps (decisions of 50 env steps)
    python scripts/export_wandb_curves.py ENTITY/PROJECT --group my_dsrl_a --group my_dsrl_b \\
        --suite robotwin6 --method dsrl --env-steps-per-x 50 --duplicates all
    # then tabulate results/my_curves
    python scripts/paper_tables.py

Step axis
---------
The ``decision`` column counts 10-env-step LIBERO decisions. A row's decision
is ``(x + --x-offset) * --env-steps-per-x / 10``, where x is the step metric.
The defaults (offset 0, 10 env steps per x) fit ``train/total_chunk_steps``
of LIBERO runs. RoboTwin decisions execute 30 env steps (AnchorQ) or 50
(DSRL): pass ``--env-steps-per-x 30`` or ``50``. Use ``--env-steps-per-x 1``
for a metric that counts env steps.

Several runs of one (task, seed)
--------------------------------
These are typically a crashed attempt and its relaunch. ``--duplicates``
selects what happens:

- ``merge`` (default): the newest run wins. Older runs only fill in
  evaluations from before the newest run's first one.
- ``latest``: keep the newest run only.
- ``all``: keep every run, with an extra ``run`` column holding the run id.
  Only best-of-N selection in ``paper_tables.py`` tells such runs apart:
  ``--best-runs-per-task N``, or by default the robotwin6 ``dsrl`` row,
  which pools two sweeps.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import math
import numbers
import os
import pathlib
import re
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "my_curves"
COLUMNS = ("method", "task_id", "seed", "decision", "success_rate", "kind")
ENV_STEPS_PER_DECISION = 10  # the decision axis of paper_tables.py
DEFAULT_X_METRIC = "train/total_chunk_steps"
DEFAULT_Y_METRIC = "eval/success_rate"
DEFAULT_TASK_KEYS = ("env.task_id", "task_id")
DEFAULT_SEED_KEYS = ("training.seed", "seed")
# Task lists of the registered suites, as in paper_tables.SUITES (a test keeps them equal).
KNOWN_SUITES = {
    "libero15": ("13", "31", "35", "41", "43", "44", "49", "52", "69", "73", "74", "75", "78", "79", "81"),
    "hard10": ("1", "3", "18", "25", "36", "37", "49", "63", "69", "78"),
    "robotwin6": (
        "handover_block",
        "handover_mic",
        "place_cans_plasticbox",
        "lift_pot",
        "place_can_basket",
        "move_can_pot",
    ),
}
NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
RETRY_BACKOFF_SECONDS = 2.0  # first retry waits this long, then doubles


@dataclass
class RunCurve:
    """One W&B run, identified as (task, seed), with its converted points."""

    id: str
    name: str
    created_at: str
    task: str
    seed: str
    run: object = field(repr=False)
    points: list = field(default_factory=list)  # [(decision or None, success_rate)]


def natural_key(text):
    return [(0, int(part), "") if part.isdigit() else (1, 0, part) for part in re.split(r"(\d+)", str(text)) if part]


def unwrap(value):
    """W&B sometimes stores config entries as ``{"value": v, "desc": ...}``."""
    if isinstance(value, Mapping) and "value" in value and set(value) <= {"value", "desc"}:
        return value["value"]
    return value


def lookup(config, key):
    """The config value at a dotted key, nested (``env: {task_id: 3}``) or flat (``"env.task_id": 3``)."""
    config = unwrap(config)
    if not isinstance(config, Mapping):
        return None
    if key in config:
        return unwrap(config[key])
    head, dot, rest = key.partition(".")
    if dot and head in config:
        return lookup(config[head], rest)
    return None


def as_id(value):
    """A task or seed label: 3, 3.0 and '3' all become '3'. None if unusable."""
    if value is None or isinstance(value, (bool, Mapping, list, tuple)):
        return None
    text = str(value).strip()
    if not text or text.lower() in ("none", "null", "nan"):
        return None
    try:
        number = float(text)
    except ValueError:
        return text
    if math.isfinite(number) and number == int(number):
        return str(int(number))
    return text


def as_number(value):
    """A finite float, or None for missing, non-numeric or non-finite values."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def fmt_number(value):
    value = float(value)
    return str(int(value)) if value == int(value) else repr(value)


def identify(run, keys, name_pattern):
    """The run's task or seed, from ``name_pattern``'s first group if given, else the first config key found."""
    if name_pattern is not None:
        match = name_pattern.search(getattr(run, "name", "") or "")
        return as_id(match.group(1)) if match else None
    config = getattr(run, "config", None) or {}
    for key in keys:
        found = as_id(lookup(config, key))
        if found is not None:
            return found
    return None


def make_api(timeout):
    """A read-only ``wandb.Api``; public wandb.ai unless WANDB_BASE_URL is set."""
    try:
        import wandb
    except ImportError:
        raise SystemExit("export_wandb_curves.py needs the wandb package: pip install wandb") from None
    overrides = {}
    base_url = os.environ.get("WANDB_BASE_URL", "").strip()
    if base_url:
        overrides["base_url"] = base_url.rstrip("/")
    try:
        return wandb.Api(overrides=overrides, timeout=timeout)
    except Exception as exc:  # e.g. no API key configured
        raise SystemExit(f"cannot create a W&B API client: {exc} (run `wandb login` or set WANDB_API_KEY)") from None


def list_runs(api, project, groups, states, name_regex, per_page=100):
    """Runs of ``project`` in ``groups`` with a state in ``states`` and a name matching ``name_regex``.

    The filters go to the server and are applied again here, so a server that
    ignores one still yields the right runs.
    """
    filters = {}
    if groups:
        filters["group"] = {"$in": list(groups)}
    if states:
        filters["state"] = {"$in": list(states)}
    query = {"filters": filters or None, "order": "+created_at", "per_page": per_page}
    try:
        # Load each run's config with the listing instead of one request per run.
        runs = api.runs(project, lazy=False, **query)
    except TypeError:  # wandb clients before lazy loading have no such argument
        runs = api.runs(project, **query)
    out = []
    for run in runs:
        if groups and (getattr(run, "group", None) or "") not in groups:
            continue
        if states and (getattr(run, "state", None) or "") not in states:
            continue
        if name_regex is not None and not name_regex.search(getattr(run, "name", "") or ""):
            continue
        out.append(run)
    return out


def read_history(run, keys, samples=None, page_size=1000, retries=3):
    """History rows (dicts) of one run, retrying transient API errors with exponential backoff."""
    for attempt in range(retries + 1):
        try:
            if samples:
                return list(run.history(keys=list(keys), samples=samples, pandas=False))
            return list(run.scan_history(keys=list(keys), page_size=page_size))
        except Exception:  # the W&B client raises many unrelated types on network errors
            if attempt >= retries:
                raise
            time.sleep(RETRY_BACKOFF_SECONDS * 2**attempt)
    return []


def curve_points(rows, x_metric, y_metric, x_offset=0.0, env_steps_per_x=10.0, y_percent=False):
    """[(decision, success_rate)] from history rows that have both metrics."""
    points = []
    for row in rows:
        x, y = as_number(row.get(x_metric)), as_number(row.get(y_metric))
        if x is None or y is None:
            continue
        decision = (x + x_offset) * env_steps_per_x / ENV_STEPS_PER_DECISION
        points.append((decision, y / 100.0 if y_percent else y))
    return points


def constant_points(rows, y_metric, y_percent=False):
    """[(None, last logged success_rate)] for an evaluation-only run."""
    values = [v for v in (as_number(row.get(y_metric)) for row in rows) if v is not None]
    if not values:
        return []
    return [(None, values[-1] / 100.0 if y_percent else values[-1])]


def summary_value(run, key):
    """The run summary's finite number at ``key``, or None (no summary, missing, or not a number)."""
    summary = getattr(run, "summary", None)
    if summary is None:
        return None
    try:
        value = summary.get(key)
    except Exception:  # the W&B client can raise while loading a summary
        return None
    return as_number(unwrap(value))


def resolve_duplicates(curves, mode):
    """One series per (task, seed), unless ``mode == 'all'``. Returns (kept, notes)."""
    by_key = {}
    for curve in curves:
        by_key.setdefault((curve.task, curve.seed), []).append(curve)
    kept, notes = [], []
    for (task, seed), members in by_key.items():
        if len(members) == 1 or mode == "all":
            kept.extend(members)
            continue
        members.sort(key=lambda c: (c.created_at or "", natural_key(c.name), c.id))
        newest = members[-1]
        points = list(newest.points)
        if mode == "merge" and all(x is not None for x, _y in points):
            start = min(x for x, _y in points)
            for older in reversed(members[:-1]):
                prefix = [(x, y) for x, y in older.points if x is not None and x < start]
                if prefix:
                    points = prefix + points
                    start = min(x for x, _y in prefix)
        kept.append(RunCurve(newest.id, newest.name, newest.created_at, task, seed, newest.run, points))
        names = ", ".join(c.name or c.id for c in members)
        notes.append(f"task {task} seed {seed}: {len(members)} runs ({names}); {mode} -> {newest.name or newest.id}")
    return kept, notes


def csv_rows(curves, method, kind, renumber_seeds=False, with_run=False):
    seeds = sorted({c.seed for c in curves}, key=natural_key)
    seed_map = {s: str(i) for i, s in enumerate(seeds)} if renumber_seeds else {s: s for s in seeds}
    rows = []
    for curve in curves:
        for decision, value in curve.points:
            row = {
                "method": method,
                "task_id": curve.task,
                "seed": seed_map[curve.seed],
                "decision": "" if decision is None else fmt_number(decision),
                "success_rate": repr(float(value)),
                "kind": kind,
            }
            if with_run:
                row["run"] = curve.id
            rows.append(row)
    # A stable sort keeps the logged order of repeated evaluations within a run.
    rows.sort(
        key=lambda r: (natural_key(r["task_id"]), natural_key(r["seed"]), float(r["decision"] or 0), r.get("run", ""))
    )
    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project", help="W&B project as ENTITY/PROJECT")
    parser.add_argument("--group", action="append", default=[], help="W&B run group (repeatable; default: all runs)")
    parser.add_argument("--name-regex", help="keep only runs whose display name matches this regex")
    parser.add_argument(
        "--state",
        action="append",
        default=[],
        help="keep only runs in this state, e.g. finished, crashed, failed, running (repeatable; default: all)",
    )
    parser.add_argument("--suite", required=True, help="suite name for the output, e.g. libero15, hard10 or robotwin6")
    parser.add_argument("--method", required=True, help="method key for the output, e.g. anchorq")
    parser.add_argument("--kind", choices=("curve", "constant"), default="curve")
    parser.add_argument("--x-metric", default=DEFAULT_X_METRIC, help="step metric (default: %(default)s)")
    parser.add_argument("--y-metric", default=DEFAULT_Y_METRIC, help="success-rate metric (default: %(default)s)")
    parser.add_argument("--x-offset", type=float, default=0.0, help="added to the step metric first (default: 0)")
    parser.add_argument(
        "--env-steps-per-x",
        type=float,
        default=float(ENV_STEPS_PER_DECISION),
        help="env steps per unit of the step metric (default: 10, one LIBERO decision; RoboTwin: 30 or 50)",
    )
    parser.add_argument("--y-percent", action="store_true", help="the metric is in percent; divide it by 100")
    parser.add_argument(
        "--task-key",
        action="append",
        help=f"config key holding the task, dotted (repeatable; default: {', '.join(DEFAULT_TASK_KEYS)})",
    )
    parser.add_argument(
        "--seed-key",
        action="append",
        help=f"config key holding the seed, dotted (repeatable; default: {', '.join(DEFAULT_SEED_KEYS)})",
    )
    parser.add_argument("--task-from-name", metavar="REGEX", help="read the task from the run name: group 1 of REGEX")
    parser.add_argument("--seed-from-name", metavar="REGEX", help="read the seed from the run name: group 1 of REGEX")
    parser.add_argument("--tasks", help="comma-separated tasks to keep (default: all)")
    parser.add_argument("--duplicates", choices=("merge", "latest", "all"), default="merge")
    parser.add_argument("--renumber-seeds", action="store_true", help="relabel seeds 0, 1, ... in sorted order")
    parser.add_argument("--samples", type=int, help="read a W&B-sampled history of N rows instead of the full one")
    parser.add_argument("--workers", type=int, default=4, help="runs read in parallel (default: 4)")
    parser.add_argument("--retries", type=int, default=3, help="retries per run on API errors (default: 3)")
    parser.add_argument("--timeout", type=int, default=60, help="W&B API timeout in seconds (default: 60)")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="output directory (default: %(default)s)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    parser.add_argument("--dry-run", action="store_true", help="list the matching runs and exit")
    args = parser.parse_args(argv)
    if args.project.count("/") != 1 or not all(args.project.split("/")):
        parser.error("project must be ENTITY/PROJECT")
    if not NAME_PATTERN.fullmatch(args.suite) or "__" in args.suite:
        parser.error("--suite must be letters, digits, '.', '-' or '_', without '__'")
    if not NAME_PATTERN.fullmatch(args.method):
        parser.error("--method must be letters, digits, '.', '-' or '_'")
    for flag in ("name_regex", "task_from_name", "seed_from_name"):
        text = getattr(args, flag)
        try:
            pattern = re.compile(text) if text else None
        except re.error as exc:
            parser.error(f"--{flag.replace('_', '-')}: {exc}")
        if pattern is not None and flag != "name_regex" and pattern.groups < 1:
            parser.error(f"--{flag.replace('_', '-')} needs a capture group, e.g. 'task(\\d+)'")
        setattr(args, flag, pattern)
    if args.samples is not None and args.samples < 1:
        parser.error("--samples must be positive")
    if args.workers < 1 or args.retries < 0:
        parser.error("--workers must be at least 1 and --retries at least 0")
    if not (math.isfinite(args.env_steps_per_x) and args.env_steps_per_x > 0):
        parser.error("--env-steps-per-x must be positive")
    args.task_key = args.task_key or list(DEFAULT_TASK_KEYS)
    args.seed_key = args.seed_key or list(DEFAULT_SEED_KEYS)
    args.state = [s.strip() for text in args.state for s in text.split(",") if s.strip()]
    args.task_list = [as_id(t) for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    return args


def id_source(keys, pattern):
    return f"name regex {pattern.pattern!r}" if pattern is not None else f"config {' or '.join(keys)}"


def main(argv=None, api=None):
    args = parse_args(argv)
    out_path = pathlib.Path(args.out_dir) / f"{args.suite}__{args.method}.csv"
    if out_path.exists() and not (args.overwrite or args.dry_run):
        raise SystemExit(f"{out_path} exists; pass --overwrite to replace it")
    api = api if api is not None else make_api(args.timeout)
    host = (getattr(api, "settings", None) or {}).get("base_url", "")
    where = args.project + (f" (groups: {', '.join(args.group)})" if args.group else "")
    print(f"listing runs of {where}" + (f" on {host}" if host else ""), file=sys.stderr)
    runs = list_runs(api, args.project, args.group, args.state, args.name_regex)
    if not runs:
        raise SystemExit(f"no runs match in {where}")

    curves, unknown = [], []
    for run in runs:
        task = identify(run, args.task_key, args.task_from_name)
        seed = identify(run, args.seed_key, args.seed_from_name)
        name = getattr(run, "name", "") or ""
        if task is None or seed is None:
            unknown.append(name or str(run.id))
            continue
        if args.task_list and task not in args.task_list:
            continue
        curves.append(RunCurve(str(run.id), name, str(getattr(run, "created_at", "") or ""), task, seed, run))
    if unknown:
        shown = ", ".join(unknown[:5]) + (", ..." if len(unknown) > 5 else "")
        print(
            f"[skip] {len(unknown)} run(s) without a task or seed (task from"
            f" {id_source(args.task_key, args.task_from_name)}; seed from"
            f" {id_source(args.seed_key, args.seed_from_name)}): {shown}",
            file=sys.stderr,
        )
    if not curves:
        raise SystemExit(f"none of the {len(runs)} matching run(s) has a task and a seed to export")

    if args.dry_run:
        print(f"{'task':>6} {'seed':>6}  {'state':<9} {'created':<20}  run")
        for c in sorted(curves, key=lambda c: (natural_key(c.task), natural_key(c.seed), c.created_at)):
            print(f"{c.task:>6} {c.seed:>6}  {getattr(c.run, 'state', '') or '':<9} {c.created_at[:19]:<20}  {c.name}")
        tasks, seeds = {c.task for c in curves}, {c.seed for c in curves}
        print(f"{len(curves)} run(s), {len(tasks)} task(s), {len(seeds)} seed(s) -> would write {out_path}")
        return 0

    keys = [args.y_metric] if args.kind == "constant" else [args.x_metric, args.y_metric]

    def fetch(curve):
        if args.kind == "constant":
            final = summary_value(curve.run, args.y_metric)
            if final is not None:  # the final value; no history request needed
                return [(None, final / 100.0 if args.y_percent else final)]
        rows = read_history(curve.run, keys, samples=args.samples, retries=args.retries)
        if args.kind == "constant":
            return constant_points(rows, args.y_metric, args.y_percent)
        return curve_points(rows, args.x_metric, args.y_metric, args.x_offset, args.env_steps_per_x, args.y_percent)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, c): c for c in curves}
        for future in concurrent.futures.as_completed(futures):
            curve = futures[future]
            try:
                curve.points = future.result()
            except Exception as exc:
                raise SystemExit(f"could not read the history of run {curve.name} ({curve.id}): {exc}") from None

    empty = [c.name or c.id for c in curves if not c.points]
    if empty:
        print(
            f"[skip] {len(empty)} run(s) logged no {' with '.join(keys)}: {', '.join(empty[:5])}"
            + (", ..." if len(empty) > 5 else ""),
            file=sys.stderr,
        )
    curves = [c for c in curves if c.points]
    if not curves:
        raise SystemExit(f"no run logged {' with '.join(keys)}; check --x-metric and --y-metric")
    bad = [(c.name, y) for c in curves for _x, y in c.points if not 0.0 <= y <= 1.0]
    if bad:
        hint = "" if args.y_percent else " (pass --y-percent if the metric is in percent)"
        raise SystemExit(f"{args.y_metric} must be a fraction in [0, 1]; run {bad[0][0]} logged {bad[0][1]}{hint}")

    write_curves(curves, out_path, args.method, args.kind, args.suite, args.duplicates, args.renumber_seeds)
    return 0


def write_curves(curves, out_path, method, kind, suite, duplicates="merge", renumber_seeds=False):
    """Resolve duplicate (task, seed) runs, write ``out_path`` and print a summary
    (also used by scripts/export_local_curves.py)."""
    curves, notes = resolve_duplicates(curves, duplicates)
    for note in notes:
        print(f"[duplicates] {note}", file=sys.stderr)
    rows = csv_rows(curves, method, kind, renumber_seeds, with_run=duplicates == "all")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as handle:
        fields = COLUMNS + (("run",) if duplicates == "all" else ())
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    tasks = sorted({c.task for c in curves}, key=natural_key)
    seeds = sorted({c.seed for c in curves}, key=natural_key)
    print(f"wrote {out_path}: {len(rows)} rows, {len(tasks)} task(s) x {len(seeds)} seed(s)", file=sys.stderr)
    missing = [t for t in KNOWN_SUITES.get(suite, ()) if t not in tasks]
    if missing:
        print(f"[note] {suite} tasks without runs: {', '.join(missing)}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
