#!/usr/bin/env python3
"""Summarize LIBERO-15T and Hard-10 evaluations exported by the curve scripts.

Input files are <suite>__<method>.csv with task_id, seed, decision,
success_rate, kind and run columns. A decision represents ten environment steps.
For a training run, interpolate between measured evaluations at the requested
budget. For pi0.5 zero-shot, use its single success rate at every budget.
Each seed contributes the mean over every task in the split. Report the mean
and sample standard error across seeds 0–3. A missing evaluation, task or seed
leaves the cell empty. Each task and seed must identify a single run.
"""

from __future__ import annotations

import argparse
import bisect
import csv
from decimal import Decimal, ROUND_HALF_UP
import math
from pathlib import Path
import statistics
import sys

# The exporters are standalone scripts too. Share their suite and step definitions.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_wandb_curves import DEFAULT_OUT_DIR, ENV_STEPS_PER_DECISION, KNOWN_SUITES

METHODS = {"pi05_zeroshot": "π0.5 zero-shot", "dsrl": "DSRL", "anchorq": "AnchorQ"}
SUITE_LABELS = {"libero15": "LIBERO-15T", "hard10": "LIBERO Hard-10"}
SEEDS = ("0", "1", "2", "3")
COLUMNS = {"task_id", "seed", "decision", "success_rate", "kind", "run"}


def load_curves(directory: Path):
    curves = {}
    for suite, tasks in KNOWN_SUITES.items():
        for method in METHODS:
            path = directory / f"{suite}__{method}.csv"
            if not path.is_file():
                continue
            runs = {}
            run_ids = {}
            with path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                missing = COLUMNS.difference(reader.fieldnames or ())
                if missing:
                    raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
                for row in reader:
                    where = f"{path}:{reader.line_num}"
                    if row.get("method", method) != method or row.get("suite", suite) != suite:
                        raise ValueError(f"{where}: suite or method disagrees with filename")
                    if "env_steps_per_decision" in row:
                        try:
                            scale = float(row["env_steps_per_decision"])
                        except (ValueError, TypeError):
                            scale = None
                        if scale != ENV_STEPS_PER_DECISION:
                            raise ValueError(f"{where}: LIBERO curves require {ENV_STEPS_PER_DECISION} environment steps per decision")
                    task, seed = row["task_id"], row["seed"]
                    if task not in tasks or seed not in SEEDS:
                        raise ValueError(f"{where}: unexpected task {task!r} or seed {seed!r} for {suite}")
                    key = (task, seed)
                    run_id = row["run"]
                    if not run_id:
                        raise ValueError(f"{where}: missing source run for task {task}, seed {seed}")
                    if run_ids.setdefault(key, run_id) != run_id:
                        raise ValueError(f"{where}: multiple runs for task {task}, seed {seed}")
                    constant = method == "pi05_zeroshot"
                    expected = "constant" if constant else "curve"
                    if row["kind"] != expected:
                        raise ValueError(f"{where}: {method} requires kind={expected}")
                    if constant and row["decision"]:
                        raise ValueError(f"{where}: a constant evaluation must have an empty decision")
                    try:
                        decision = None if constant else float(row["decision"])
                        rate = float(row["success_rate"])
                    except (ValueError, TypeError) as exc:
                        raise ValueError(f"{where}: invalid decision or success rate") from exc
                    if decision is not None and (not math.isfinite(decision) or decision < 0):
                        raise ValueError(f"{where}: decision must be finite and nonnegative")
                    if not 0 <= rate <= 1:
                        raise ValueError(f"{where}: success_rate must be a fraction in [0, 1]")
                    series = runs.setdefault(key, {})
                    if series.setdefault(decision, rate) != rate:
                        raise ValueError(f"{where}: conflicting evaluations for task {task}, seed {seed}, decision {decision}")
            if runs:
                curves[suite, method] = runs
    if not curves:
        raise ValueError(f"No LIBERO curves in {directory}. Export runs with scripts/export_local_curves.py or scripts/export_wandb_curves.py.")
    return curves


def rate_at(series, decision):
    if None in series:
        return series[None]
    if decision in series:
        return series[decision]
    steps = sorted(series)
    i = bisect.bisect_left(steps, decision)
    if i == 0 or i == len(steps):
        return None
    a, b = steps[i - 1], steps[i]
    return series[a] + (series[b] - series[a]) * ((decision - a) / (b - a))


def summarize(runs, tasks, budget):
    """Return (mean, SEM) as fractions, or None if any required run lacks coverage."""
    means = []
    for seed in SEEDS:
        rates = [rate_at(runs.get((task, seed), {}), budget / ENV_STEPS_PER_DECISION) for task in tasks]
        if None in rates:
            return None
        means.append(statistics.mean(rates))
    return statistics.mean(means), statistics.stdev(means) / math.sqrt(len(means))


def parse_budget(value):
    text = str(value).lower().replace("_", "")
    scale = {"k": 1000, "m": 1_000_000}.get(text[-1:])
    try:
        n = float(text[:-1] if scale else text) * (scale or 1)
        if n >= 0 and n.is_integer():
            return int(n)
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"invalid environment step budget {value!r}")


def pct(value):
    return str((Decimal(str(value)) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def write_table(curves, suites, methods, budgets, fmt):
    columns = [(suite, budget) for suite in suites for budget in budgets]
    if fmt == "csv":
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(("suite", "method", "env_steps", "mean_pct", "sem_pct"))
    else:
        header = ["Method", *(f"{SUITE_LABELS[s]} {n:,}" for s, n in columns)]
        if fmt == "latex":
            print(r"\begin{tabular}{l" + "c" * len(columns) + "}")
            print(" & ".join(header) + r" \\")
        else:
            print("| " + " | ".join(header) + " |")
            print("| " + " | ".join(["---"] * len(header)) + " |")
    for method in methods:
        row = [METHODS[method]]
        for suite, budget in columns:
            stats = summarize(curves.get((suite, method), {}), KNOWN_SUITES[suite], budget)
            if fmt == "csv":
                writer.writerow((suite, method, budget, *(map(pct, stats) if stats else ("", ""))))
            else:
                sep = r" $\pm$ " if fmt == "latex" else " ± "
                row.append(sep.join(map(pct, stats)) if stats else "—")
        if fmt == "markdown":
            print("| " + " | ".join(row) + " |")
        elif fmt == "latex":
            print(" & ".join(row) + r" \\")
    if fmt == "latex":
        print(r"\end{tabular}")


def plot_curves(curves, suites, methods, dest, fmt, maximum):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(suites), squeeze=False, figsize=(5 * len(suites), 3.5))
    for suite, ax in zip(suites, axes[0]):
        for method in methods:
            runs = curves.get((suite, method), {})
            # Include measured checkpoints and keep gaps wherever a seed lacks coverage.
            steps = {0, maximum}
            steps.update(x * ENV_STEPS_PER_DECISION for series in runs.values() for x in series
                         if x is not None and x * ENV_STEPS_PER_DECISION <= maximum)
            xs = sorted(steps)
            stats = [summarize(runs, KNOWN_SUITES[suite], x) for x in xs]
            if not any(stats):
                continue
            means = [100 * v[0] if v else math.nan for v in stats]
            errors = [100 * v[1] if v else math.nan for v in stats]
            line, = ax.plot(xs, means, label=METHODS[method])
            ax.fill_between(xs, [m - e for m, e in zip(means, errors)], [m + e for m, e in zip(means, errors)],
                            color=line.get_color(), alpha=0.15)
        ax.set(title=SUITE_LABELS[suite], xlabel="Environment steps", ylabel="Success rate (%)", ylim=(0, 100))
        if ax.lines:
            ax.legend()
    dest.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(dest / f"table1_curves.{fmt}")
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--suite", help="comma-separated LIBERO splits (default: splits with data)")
    parser.add_argument("--methods", help="comma-separated method keys (default: methods with data)")
    parser.add_argument("--budgets", default="250k,500k", help="comma-separated environment step budgets")
    parser.add_argument("--format", choices=("markdown", "csv", "latex"), default="markdown")
    parser.add_argument("--list", action="store_true", help="show how many task/seed runs were found")
    parser.add_argument("--plot", type=Path, metavar="DIR")
    parser.add_argument("--plot-format", choices=("png", "pdf", "svg"), default="png")
    parser.add_argument("--x-max", type=parse_budget, default=500000, help="maximum environment step for the plot")
    args = parser.parse_args(argv)
    if args.suite and set(args.suite.split(",")) - KNOWN_SUITES.keys():
        parser.error(f"available LIBERO suites are {', '.join(KNOWN_SUITES)}")
    if args.methods and args.methods != "all" and set(args.methods.split(",")) - METHODS.keys():
        parser.error(f"available methods are {', '.join(METHODS)}")
    try:
        budgets = [parse_budget(b) for b in args.budgets.split(",")]
        curves = load_curves(args.curves_dir)
    except (ValueError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))
    suites = args.suite.split(",") if args.suite else [s for s in KNOWN_SUITES if any(k[0] == s for k in curves)]
    methods = args.methods.split(",") if args.methods and args.methods != "all" else [
        m for m in METHODS if any((s, m) in curves for s in suites)
    ]
    if args.list:
        for (suite, method), runs in sorted(curves.items()):
            print(f"{suite} {method}: {len(runs)} task/seed runs")
        return 0
    write_table(curves, suites, methods, budgets, args.format)
    if args.plot:
        plot_curves(curves, suites, methods, args.plot, args.plot_format, args.x_max)
    return 0


if __name__ == "__main__":
    sys.exit(main())
