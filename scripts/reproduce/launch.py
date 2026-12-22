#!/usr/bin/env python3
"""Launch the LIBERO training runs (AnchorQ and DSRL) on local GPUs.

A run is one (method, task, seed). The launcher queues the runs and starts
each one as soon as a GPU is free (one run per GPU at a time by default, see
--jobs-per-gpu) until all of them have finished. It needs only the Python
standard library; the runs need the repository's environment.

Methods (--method, repeatable):

  anchorq  AnchorQ (adaptive beta, adaptive sigma)
  dsrl     DSRL (KL-regularized)

The runs of a method use the Hydra preset
anchorq/configs/experiment/<method>_<suite>.yaml, e.g. anchorq_libero15. The
hard10 presets warm-start every run from one recorded demo of its task.
AnchorQ reads task<T>_ep<K>_raw.npz and DSRL task<T>_ep<K>_noise.npz;
scripts/frs_libero_mwe.py --record-demo writes both for every episode. Per
task, --demo-dir DIR picks the lowest-numbered episode K that has both files,
so AnchorQ and DSRL warm-start from the same demo, launched together or not.
Only for a task without such an episode does a method fall back to its own
file (with a warning). --demo TASK=STEM sets the demo of one task.

Each run is started from the repository root as

  <python> scripts/train.py +experiment=<preset> env.task_id=<T>
      training.seed=<S> logging.wandb_group=<group prefix><preset>
      logging.wandb_name=<preset>_t<T>_s<S>
      hydra.run.dir=<output root>/<preset>/t<T>_s<S>
      [training.warmstart_demo_path=<demo stem>] [training.num_rollouts=<N>]
      [logging.wandb_offline=true] [<--override KEY=VALUE> ...]

(scripts/train_dsrl.py for DSRL), with CUDA_VISIBLE_DEVICES set to its GPU
and XLA_PYTHON_CLIENT_PREALLOCATE=false. Its output is appended to
<output root>/logs/<preset>_t<T>_s<S>.log. When a run exits with status 0 the
launcher writes <run dir>/DONE, and later invocations skip the run unless
--force is given: run the same command again to complete an interrupted or
partly failed sweep (unfinished runs start over). While a run is running, its
process ID is in <run dir>/run.pid; a later invocation does not start a run
whose process is still alive (e.g. after the launcher itself was killed). The
queue goes seed by seed, so one seed of every method and task is done first.

Before the first run starts, the launcher composes the config of every preset
with Hydra's --cfg job on the CPU (a few seconds; --skip-check skips this).
Ctrl-C (or SIGTERM) stops the sweep: the runs receive SIGINT, save an
"interrupted" checkpoint and exit with status 130. Press Ctrl-C again to send
SIGTERM, and a third time to send SIGKILL. Stopped runs are not marked DONE.

Examples:
  # libero15: AnchorQ on 15 tasks x 4 seeds, on every visible GPU
  python scripts/reproduce/launch.py --suite libero15 --method anchorq

  # hard10: AnchorQ and DSRL warm-started from your demos, GPUs 0-3.
  # First record one successful episode per task, e.g. for task 3:
  #   python scripts/frs_libero_mwe.py --task-id 3 --record-demo \\
  #       --demo-dir outputs/frs_mwe/demos
  python scripts/reproduce/launch.py --suite hard10 --method anchorq \\
      --method dsrl --demo-dir outputs/frs_mwe/demos --gpus 0 1 2 3

  # libero15: AnchorQ and DSRL, two runs per GPU
  python scripts/reproduce/launch.py --suite libero15 --method anchorq dsrl \\
      --jobs-per-gpu 2

  # Smoke test: one short run that trains and evaluates once, W&B offline
  python scripts/reproduce/launch.py --suite libero15 --method anchorq \\
      --tasks 79 --seeds 0 --max-decisions 300 \\
      --override online_algorithm.learning_starts=100 \\
      --override eval.eval_freq=200 --override eval.eval_num_episodes=2 \\
      --offline --output-root outputs/smoke

  # Print the commands of the hard10 DSRL runs without starting anything
  python scripts/reproduce/launch.py --suite hard10 --method dsrl \\
      --demo-dir outputs/frs_mwe/demos --dry-run

Afterwards, export the curves of each preset with
scripts/export_wandb_curves.py (--group <group prefix><preset>), or without
W&B with scripts/export_local_curves.py <output root> (same --group), and
tabulate them with scripts/paper_tables.py --curves-dir.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = REPO_ROOT / "anchorq" / "configs" / "experiment"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "reproduce"
ENTRY_SCRIPTS = {
    "anchorq": REPO_ROOT / "scripts" / "train.py",
    "dsrl": REPO_ROOT / "scripts" / "train_dsrl.py",
}
# What the training scripts load from training.warmstart_demo_path=<stem>.
# scripts/frs_libero_mwe.py --record-demo writes both files for every episode.
DEMO_SUFFIXES = {"anchorq": "_raw.npz", "dsrl": "_noise.npz"}
RECORD_COMMAND = "python scripts/frs_libero_mwe.py --task-id <T> --record-demo --demo-dir <DIR>"
DONE_MARKER = "DONE"
PID_FILE = "run.pid"  # process ID of a started run, removed when the launcher reaps it

SUITES = {
    "libero15": (13, 31, 35, 41, 43, 44, 49, 52, 69, 73, 74, 75, 78, 79, 81),
    "hard10": (1, 3, 18, 25, 36, 37, 49, 63, 69, 78),
}
NUM_TASKS = 90  # LIBERO-90 task ids are 0..89
DEFAULT_SEEDS = (0, 1, 2, 3)
METHODS = ("anchorq", "dsrl")

POLL_SECONDS = 1.0  # how often the scheduler checks on its runs
KILL_WAIT_SECONDS = 10.0  # wait after SIGTERM / SIGKILL while stopping
QUICK_FAILURE_SECONDS = 600.0  # a failure this soon after the start counts against the GPU
CHECK_TIMEOUT_SECONDS = 900.0  # Hydra composition check
GB_PER_RUN = (10, 15)  # pi0.5 + critics + DINOv2 per run, for the free-memory warning

# Overrides the launcher sets itself, and the option that controls each.
RESERVED_KEYS = {
    "experiment": "use --method and --suite",
    "env.task_id": "use --tasks",
    "training.seed": "use --seeds",
    "logging.wandb_group": "use --group-prefix",
    "logging.wandb_name": "it is derived from the preset, task and seed",
    "hydra.run.dir": "use --output-root",
    "training.num_rollouts": "use --max-decisions",
    "logging.wandb_offline": "use --offline",
    "training.warmstart_demo_path": "use --demo-dir or --demo",
}
_HYDRA_PLAIN = re.compile(r"[A-Za-z0-9_./+@%:-]+")
_GROUP_PREFIX = re.compile(r"[A-Za-z0-9_.-]*")


class LaunchError(Exception):
    """A problem with the arguments or the setup, reported without a traceback."""


@dataclasses.dataclass(frozen=True)
class Preset:
    """One Hydra preset in anchorq/configs/experiment/."""

    name: str
    method: str  # also its method key in scripts/paper_tables.py
    suite: str
    demo: bool  # needs training.warmstart_demo_path

    @property
    def entry(self) -> Path:
        return ENTRY_SCRIPTS[self.method]

    @property
    def demo_suffix(self) -> str:
        return DEMO_SUFFIXES[self.method]

    @property
    def config_file(self) -> Path:
        return EXPERIMENT_DIR / f"{self.name}.yaml"


PRESETS = {
    preset.name: preset
    for preset in (
        Preset("anchorq_libero15", "anchorq", "libero15", demo=False),
        Preset("anchorq_hard10", "anchorq", "hard10", demo=True),
        Preset("dsrl_libero15", "dsrl", "libero15", demo=False),
        Preset("dsrl_hard10", "dsrl", "hard10", demo=True),
    )
}


@dataclasses.dataclass(frozen=True)
class Run:
    """One training run: a preset on one task with one seed."""

    preset: Preset
    task: int
    seed: int
    command: tuple[str, ...]
    run_dir: Path
    log_path: Path

    @property
    def name(self) -> str:
        return run_name(self.preset.name, self.task, self.seed)

    @property
    def done_marker(self) -> Path:
        return self.run_dir / DONE_MARKER

    @property
    def pid_file(self) -> Path:
        return self.run_dir / PID_FILE


@dataclasses.dataclass
class Plan:
    runs: list[Run]
    presets: list[Preset]
    tasks: list[int]
    seeds: list[int]
    output_root: Path
    python: list[str]
    overrides: list[str]
    group_prefix: str = ""
    offline: bool = False
    warnings: list[str] = dataclasses.field(default_factory=list)


# --------------------------------------------------------------------------- helpers


def run_name(preset_name: str, task: int, seed: int) -> str:
    return f"{preset_name}_t{task}_s{seed}"


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _say(message: str = "", stream=None) -> None:
    """Print and flush; a closed terminal must not crash the launcher."""
    try:
        print(message, file=stream or sys.stdout, flush=True)
    except (OSError, ValueError):
        pass


def _warn(message: str) -> None:
    _say(f"warning: {message}", sys.stderr)


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    days, rest = divmod(seconds, 86400)
    text = f"{rest // 3600:02d}:{rest % 3600 // 60:02d}:{rest % 60:02d}"
    return f"{days}d {text}" if days else text


def describe_exit(returncode: int) -> str:
    if returncode < 0:
        try:
            return f"killed by {signal.Signals(-returncode).name}"
        except ValueError:
            return f"killed by signal {-returncode}"
    return f"exit status {returncode}"


def _dedupe(items):
    return list(dict.fromkeys(items))


def _split_values(values) -> list[str]:
    """Flatten repeated options; each value may also be comma-separated."""
    out = []
    for value in values or ():
        out.extend(part for part in value.replace(",", " ").split() if part)
    return out


def _int_list(values, option: str, maximum: int | None = None) -> list[int]:
    result = []
    for text in _split_values(values):
        if not re.fullmatch(r"[0-9]+", text):
            raise LaunchError(f"{option}: {text!r} is not a non-negative integer")
        number = int(text)
        if maximum is not None and number > maximum:
            raise LaunchError(f"{option}: {number} is out of range (0-{maximum})")
        result.append(number)
    return _dedupe(result)


def _abspath(text: str) -> Path:
    return Path(os.path.abspath(os.path.expanduser(text)))


def hydra_value(text: str) -> str:
    """Write a string (a path) as a Hydra override value.

    Plain paths pass unchanged; anything with spaces, commas, '=', brackets,
    quotes or non-ASCII characters is single-quoted for Hydra's override parser.
    """
    if "\\" in text or "${" in text:
        raise LaunchError(f"{text!r}: paths with a backslash or '${{' cannot be passed as Hydra overrides")
    if _HYDRA_PLAIN.fullmatch(text):
        return text
    return "'" + text.replace("'", "\\'") + "'"


def override_key(override: str) -> str:
    """The config key of a Hydra override (``++a.b=1`` -> ``a.b``)."""
    key = override.split("=", 1)[0].strip().lstrip("+~")
    return key.split("@", 1)[0]


def validate_overrides(values) -> list[str]:
    overrides = []
    for text in values or ():
        if "=" not in text and not text.startswith("~"):
            raise LaunchError(f"--override {text!r}: expected KEY=VALUE")
        key = override_key(text)
        if not key:
            raise LaunchError(f"--override {text!r}: empty key")
        if key in RESERVED_KEYS:
            raise LaunchError(f"--override {text!r}: {key} is set by the launcher; {RESERVED_KEYS[key]}")
        overrides.append(text)
    return overrides


def override_value(overrides, key: str) -> str | None:
    value = None
    for text in overrides:
        if "=" in text and override_key(text) == key:
            value = text.split("=", 1)[1].strip().strip("'\"")
    return value


def parse_python(text: str | None) -> list[str]:
    if text is None:
        if not sys.executable:
            raise LaunchError("cannot tell which Python runs this script; pass --python")
        return [sys.executable]
    parts = shlex.split(text)
    if not parts:
        raise LaunchError("--python is empty")
    if os.sep in parts[0]:
        parts[0] = os.path.abspath(os.path.expanduser(parts[0]))
    return parts


# --------------------------------------------------------------------------- presets and demos


def select_presets(suite: str, methods) -> list[Preset]:
    """The preset of every method on the suite."""
    if suite not in SUITES:
        raise LaunchError(f"unknown suite {suite!r}; choose from {', '.join(SUITES)}")
    unknown = [method for method in methods if method not in METHODS]
    if unknown:
        raise LaunchError(f"unknown method(s) {', '.join(unknown)}; choose from {', '.join(METHODS)}")
    if not methods:
        raise LaunchError("no --method given")
    return [PRESETS[f"{method}_{suite}"] for method in _dedupe(methods)]


def find_demo_stem(demo_dir: Path, task: int, suffixes) -> Path | None:
    """Stem of the lowest-numbered episode task<task>_ep<K> in demo_dir that has a
    file <stem><suffix> for every suffix in ``suffixes`` (one suffix or several).

    Episodes are compared by number (ep2 before ep10). The training scripts
    append the suffix again: pass the stem as training.warmstart_demo_path.
    """
    if isinstance(suffixes, str):
        suffixes = (suffixes,)
    patterns = [re.compile(rf"(task{task}_ep([0-9]+)){re.escape(suffix)}") for suffix in suffixes]
    try:
        entries = list(demo_dir.iterdir())
    except OSError:
        return None
    found = collections.defaultdict(set)  # (episode number, stem) -> indices of the suffixes present
    for entry in entries:
        for index, pattern in enumerate(patterns):
            match = pattern.fullmatch(entry.name)
            if match and entry.is_file():
                found[(int(match.group(2)), match.group(1))].add(index)
    complete = [key for key, present in found.items() if len(present) == len(patterns)]
    if not complete:
        return None
    _, stem = min(complete)
    return demo_dir / stem


def parse_demo_flags(values) -> dict[int, Path]:
    """--demo TASK=STEM flags; STEM may also be a full _raw.npz / _noise.npz file name."""
    demos = {}
    for text in values or ():
        task_text, sep, stem = text.partition("=")
        task_text, stem = task_text.strip(), stem.strip()
        if not sep or not stem or not re.fullmatch(r"[0-9]+", task_text):
            raise LaunchError(f"--demo {text!r}: expected TASK=STEM, e.g. --demo 3=outputs/frs_mwe/demos/task3_ep0")
        task = int(task_text)
        if task in demos:
            raise LaunchError(f"--demo: task {task} is given twice")
        for suffix in DEMO_SUFFIXES.values():
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        demos[task] = _abspath(stem)
    return demos


def resolve_demos(
    presets, tasks, demo_dir: Path | None, explicit: dict[int, Path], warnings: list | None = None
) -> dict[tuple[str, int], Path]:
    """The demo stem of every (preset, task) whose preset warm-starts from a demo.

    All presets of a task get the same stem. From a demo directory, that is the
    lowest-numbered episode with both files (AnchorQ's _raw.npz and DSRL's
    _noise.npz), so AnchorQ and DSRL use the same demo whether they are launched
    together or separately. For a task without such an episode, the presets fall
    back to the lowest-numbered episode with the files they need, and a warning
    is appended to ``warnings``.
    """
    needy = [preset for preset in presets if preset.demo]
    if not needy:
        return {}
    if demo_dir is None and not explicit:
        raise LaunchError(
            f"{', '.join(p.name for p in needy)}: every run warm-starts from a recorded demo of its task. "
            "Pass --demo-dir DIR (per task a file task<T>_ep<K>_raw.npz for AnchorQ, task<T>_ep<K>_noise.npz "
            "for DSRL) or --demo TASK=STEM. Record demos with\n  "
            + RECORD_COMMAND
        )
    suffixes = tuple(_dedupe(preset.demo_suffix for preset in needy))
    names = ", ".join(preset.name for preset in needy)
    stems, problems = {}, []
    for task in tasks:
        if task in explicit:
            stem = explicit[task]
            missing = [preset for preset in needy if not Path(f"{stem}{preset.demo_suffix}").is_file()]
            problems.extend(
                f"task {task} ({preset.name}): --demo {task}={stem}, but {stem}{preset.demo_suffix} does not exist"
                for preset in missing
            )
            if missing:
                continue
        elif demo_dir is not None:
            stem = find_demo_stem(demo_dir, task, tuple(DEMO_SUFFIXES.values()))
            if stem is None:
                stem = find_demo_stem(demo_dir, task, suffixes)
                if stem is None:
                    files = " and ".join(f"{demo_dir}/task{task}_ep<K>{suffix}" for suffix in suffixes)
                    what = "no file" if len(suffixes) == 1 else "no episode has both files"
                    problems.append(f"task {task} ({names}): {what} {files}")
                    continue
                if warnings is not None:
                    warnings.append(
                        f"task {task}: no episode in {demo_dir} has both task{task}_ep<K>_raw.npz and "
                        f"task{task}_ep<K>_noise.npz (an interrupted recording?); using {stem.name} for "
                        f"{names}, so AnchorQ and DSRL may warm-start from different demos of this task"
                    )
        else:
            problems.extend(
                f"task {task} ({preset.name}): no --demo {task}=STEM and no --demo-dir" for preset in needy
            )
            continue
        for preset in needy:
            stems[(preset.name, task)] = stem
    if problems:
        raise LaunchError(
            "missing warm-start demos:\n  "
            + "\n  ".join(problems)
            + "\nRecord a successful episode of each such task with\n  "
            + RECORD_COMMAND
        )
    return stems


# --------------------------------------------------------------------------- planning


def build_command(
    python: list[str],
    preset: Preset,
    task: int,
    seed: int,
    run_dir: Path,
    *,
    group_prefix: str = "",
    demo_stem: Path | None = None,
    max_decisions: int | None = None,
    offline: bool = False,
    overrides=(),
) -> list[str]:
    command = [
        *python,
        str(preset.entry),
        f"+experiment={preset.name}",
        f"env.task_id={task}",
        f"training.seed={seed}",
        f"logging.wandb_group={group_prefix}{preset.name}",
        f"logging.wandb_name={run_name(preset.name, task, seed)}",
        f"hydra.run.dir={hydra_value(str(run_dir))}",
    ]
    if demo_stem is not None:
        command.append(f"training.warmstart_demo_path={hydra_value(str(demo_stem))}")
    if max_decisions is not None:
        command.append(f"training.num_rollouts={max_decisions}")
    if offline:
        command.append("logging.wandb_offline=true")
    command.extend(overrides)
    return command


def make_plan(args: argparse.Namespace) -> Plan:
    """Validate the arguments and expand them into runs (reads only the demo directory)."""
    presets = select_presets(args.suite, args.method or [])
    suite_tasks = SUITES[args.suite]
    tasks = _int_list(args.tasks, "--tasks", NUM_TASKS - 1) or list(suite_tasks)
    seeds = _int_list(args.seeds, "--seeds") or list(DEFAULT_SEEDS)
    warnings = []
    outside = [task for task in tasks if task not in suite_tasks]
    if outside:
        warnings.append(f"task(s) {', '.join(map(str, outside))} are not part of the {args.suite} split")

    explicit = parse_demo_flags(args.demo)
    demo_dir = _abspath(args.demo_dir) if args.demo_dir else None
    if (demo_dir is not None or explicit) and args.suite != "hard10":
        raise LaunchError("--demo-dir/--demo: the libero15 presets do not use warm-start demos")
    if demo_dir is not None and not demo_dir.is_dir():
        raise LaunchError(f"--demo-dir {demo_dir} is not a directory")
    unused = sorted(set(explicit) - set(tasks))
    if unused:
        raise LaunchError(
            f"--demo is given for task(s) {', '.join(map(str, unused))}, which are not launched (see --tasks)"
        )
    demos = resolve_demos(presets, tasks, demo_dir, explicit, warnings)

    if args.max_decisions is not None and args.max_decisions < 1:
        raise LaunchError("--max-decisions must be at least 1")
    group_prefix = args.group_prefix or ""
    if not _GROUP_PREFIX.fullmatch(group_prefix):
        raise LaunchError("--group-prefix may contain only letters, digits, '_', '.' and '-'")
    overrides = validate_overrides(args.override)
    python = parse_python(args.python)
    output_root = _abspath(args.output_root) if args.output_root else DEFAULT_OUTPUT_ROOT
    hydra_value(str(output_root))  # reject paths Hydra cannot take, before anything starts

    runs = []
    # Seed by seed, so that one seed of every method and task finishes first.
    for seed in seeds:
        for preset in presets:
            for task in tasks:
                run_dir = output_root / preset.name / f"t{task}_s{seed}"
                command = build_command(
                    python,
                    preset,
                    task,
                    seed,
                    run_dir,
                    group_prefix=group_prefix,
                    demo_stem=demos.get((preset.name, task)),
                    max_decisions=args.max_decisions,
                    offline=bool(args.offline),
                    overrides=overrides,
                )
                log_path = output_root / "logs" / f"{run_name(preset.name, task, seed)}.log"
                runs.append(Run(preset, task, seed, tuple(command), run_dir, log_path))
    return Plan(
        runs=runs,
        presets=presets,
        tasks=tasks,
        seeds=seeds,
        output_root=output_root,
        python=python,
        overrides=overrides,
        group_prefix=group_prefix,
        offline=bool(args.offline),
        warnings=warnings,
    )


def _run_arguments(command) -> list[str]:
    """The arguments that define a run: everything from +experiment= on."""
    command = list(command)
    for index, token in enumerate(command):
        if token.startswith("+experiment="):
            return command[index:]
    return command


def recorded_arguments(marker: Path) -> list[str] | None:
    try:
        for line in marker.read_text(encoding="utf-8").splitlines():
            if line.startswith("command: "):
                return _run_arguments(shlex.split(line[len("command: ") :]))
    except (OSError, ValueError):
        pass
    return None


def live_pid(run: Run) -> int | None:
    """The process ID in the run's run.pid if that process is still alive, else None.

    A run started by an earlier invocation keeps running when that launcher is
    killed. Where /proc exists (Linux), the process must also carry the run's
    logging.wandb_name argument, so that a reused process ID does not count.
    """
    try:
        pid = int(run.pid_file.read_text(encoding="utf-8").split()[0])
    except (OSError, ValueError, IndexError):
        return None
    if pid <= 0:
        return None
    try:
        os.kill(pid, 0)
    except OSError:  # no such process, or one of another user
        return None
    if not Path("/proc/self/cmdline").exists():
        return pid
    try:
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return None
    return pid if f"logging.wandb_name={run.name}".encode() in argv else None


def _shown(names) -> str:
    return ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")


def split_done(runs, force: bool = False):
    """(runs to start, runs skipped because of their DONE marker, notes).

    A run whose run.pid names a live process (see live_pid) is still running
    from an earlier invocation: it is not started again, also not with --force,
    and a note names it.
    """
    to_start, skipped, changed, running = [], [], [], []
    for run in runs:
        if not force and run.done_marker.is_file():
            skipped.append(run)
            recorded = recorded_arguments(run.done_marker)
            if recorded is not None and recorded != _run_arguments(run.command):
                changed.append(run.name)
            continue
        pid = live_pid(run)
        if pid is not None:
            running.append(f"{run.name} (pid {pid})")
        else:
            to_start.append(run)
    notes = []
    if changed:
        notes.append(
            f"{_shown(changed)} finished earlier with different arguments (see their DONE files) and are skipped; "
            "use --force to run them again, or another --output-root"
        )
    if running:
        notes.append(
            f"{_shown(running)} are still running, started by an earlier invocation, and are not started "
            "again. No launcher marks them DONE when they finish: wait for them (or stop one with kill -INT "
            "<pid>), then run the same command again, which starts the unfinished ones over."
        )
    return to_start, skipped, notes


def write_done_marker(run: Run, elapsed: float) -> None:
    run.run_dir.mkdir(parents=True, exist_ok=True)
    tmp = run.done_marker.with_name(DONE_MARKER + ".tmp")
    tmp.write_text(
        f"exit status 0 at {_now()} after {format_duration(elapsed)}\ncommand: {shlex.join(run.command)}\n",
        encoding="utf-8",
    )
    os.replace(tmp, run.done_marker)


# --------------------------------------------------------------------------- GPUs


def nvidia_smi_query(fields) -> list[list[str]] | None:
    """Rows of ``nvidia-smi --query-gpu=<fields>``, or None if nvidia-smi is unavailable."""
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=60,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return [[cell.strip() for cell in line.split(",")] for line in result.stdout.splitlines() if line.strip()]


def resolve_gpus(requested, environ, query=None) -> list[str]:
    """--gpus, else CUDA_VISIBLE_DEVICES, else every GPU that nvidia-smi lists."""
    if requested:
        source, gpus = "--gpus", _split_values(requested)
    elif environ.get("CUDA_VISIBLE_DEVICES") is not None:
        source, gpus = "CUDA_VISIBLE_DEVICES", _split_values([environ["CUDA_VISIBLE_DEVICES"]])
        if not gpus:
            raise LaunchError("CUDA_VISIBLE_DEVICES is set but empty, so no GPU is visible; pass --gpus")
    else:
        rows = (query or nvidia_smi_query)(["index"])
        if rows is None:
            raise LaunchError(
                "no GPUs found: CUDA_VISIBLE_DEVICES is not set and nvidia-smi is not available; pass --gpus"
            )
        source, gpus = "nvidia-smi", [row[0] for row in rows if row and row[0]]
        if not gpus:
            raise LaunchError("nvidia-smi lists no GPUs; pass --gpus")
    for gpu in gpus:
        if not re.fullmatch(r"[0-9]+", gpu):
            raise LaunchError(
                f"{source}: {gpu!r} is not a GPU index. Use the integer indices that nvidia-smi shows "
                "(robosuite also uses the index as the EGL rendering device)."
            )
    gpus = [str(int(gpu)) for gpu in gpus]
    repeated = sorted({gpu for gpu in gpus if gpus.count(gpu) > 1}, key=int)
    if repeated:
        raise LaunchError(f"{source} lists GPU {', '.join(repeated)} more than once; use --jobs-per-gpu instead")
    return gpus


def check_egl_device(gpus, environ) -> None:
    """robosuite requires MUJOCO_EGL_DEVICE_ID to be listed in CUDA_VISIBLE_DEVICES."""
    egl = environ.get("MUJOCO_EGL_DEVICE_ID")
    if egl is None:
        return
    others = [gpu for gpu in gpus if gpu != egl.strip()]
    if others:
        raise LaunchError(
            f"MUJOCO_EGL_DEVICE_ID={egl} is set, but every run gets CUDA_VISIBLE_DEVICES=<its GPU> "
            f"(here also {', '.join(others)}), and robosuite requires MUJOCO_EGL_DEVICE_ID to be one of "
            "them. Unset MUJOCO_EGL_DEVICE_ID; each run then renders on its own GPU."
        )


def free_memory_warnings(gpus, jobs_per_gpu: int, query=None) -> list[str]:
    rows = (query or nvidia_smi_query)(["index", "memory.free"])
    if not rows:
        return []
    free = {}
    for row in rows:
        try:
            free[str(int(row[0]))] = float(row[1]) / 1024  # MiB -> GB (roughly)
        except (IndexError, ValueError):
            continue
    low, high = (jobs_per_gpu * gb for gb in GB_PER_RUN)
    warnings = []
    for gpu in gpus:
        if gpu not in free:
            warnings.append(f"GPU {gpu} is not listed by nvidia-smi")
        elif free[gpu] < high:
            runs = "1 run needs" if jobs_per_gpu == 1 else f"{jobs_per_gpu} runs need"
            warnings.append(f"GPU {gpu} has {free[gpu]:.1f} GB free; {runs} about {low}-{high} GB")
    return warnings


def child_env(environ, gpu: str) -> dict[str, str]:
    env = dict(environ)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["PYTHONUNBUFFERED"] = "1"  # keep the per-run logs current
    return env


# --------------------------------------------------------------------------- config check


def _tail(text: str, lines: int = 15) -> str:
    return "\n".join("    " + line for line in text.strip().splitlines()[-lines:])


def check_composition(runs, timeout: float | None = None) -> None:
    """Compose the config of the first run of each preset with ``--cfg job`` (CPU only).

    Catches a missing preset, an unknown --override key or a broken environment
    before hours of GPU time are queued. Two silent failures show up as a
    top-level ``experiment`` key in the printed config: Hydra treats
    ``+experiment=X`` as a plain value when it finds no ``experiment`` config
    group, and nests a preset without ``# @package _global_`` under it.
    """
    timeout = CHECK_TIMEOUT_SECONDS if timeout is None else timeout
    firsts = {}
    for run in runs:
        firsts.setdefault(run.preset.name, run)
    if not firsts:
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", WANDB_MODE="disabled")
    _say(f"Checking the Hydra config of {len(firsts)} preset(s) on the CPU (--skip-check skips this) ...")
    started, problems = [], []
    try:
        for run in firsts.values():
            command = [*run.command, "--cfg", "job"]
            out, err = tempfile.TemporaryFile(), tempfile.TemporaryFile()
            try:
                process = subprocess.Popen(
                    command, cwd=REPO_ROOT, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err
                )
            except OSError as exc:
                out.close()
                err.close()
                problems.append(f"{run.preset.name}: could not start {shlex.join(command)}: {exc}")
                continue
            started.append((run, command, process, out, err))
        deadline = time.monotonic() + timeout
        for run, command, process, out, err in started:
            try:
                process.wait(timeout=max(1.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                problems.append(f"{run.preset.name}: no result after {timeout:.0f} s: {shlex.join(command)}")
                continue
            out.seek(0)
            err.seek(0)
            stdout = out.read().decode("utf-8", "replace")
            stderr = err.read().decode("utf-8", "replace")
            if process.returncode != 0:
                problems.append(
                    f"{run.preset.name}: {shlex.join(command)}\n  failed with "
                    f"{describe_exit(process.returncode)}:\n{_tail(stderr or stdout)}"
                )
            elif re.search(r"(?m)^experiment:[ \t]*$", stdout):
                problems.append(
                    f"{run.preset.name}: Hydra nested the preset under 'experiment'; "
                    f"{run.preset.config_file} must start with '# @package _global_'"
                )
            elif re.search(r"(?m)^experiment:", stdout):
                problems.append(
                    f"{run.preset.name}: Hydra did not load the preset (no 'experiment' config group "
                    f"in its search path; expected {run.preset.config_file})"
                )
    finally:
        for _run, _command, process, out, err in started:
            if process.poll() is None:
                process.kill()
                process.wait()
            out.close()
            err.close()
    if problems:
        raise LaunchError("the config check failed:\n" + "\n".join(problems))


# --------------------------------------------------------------------------- running


def _take_sigint() -> None:
    """Runs in each run's process before it starts: restore the default SIGINT.

    A launcher started in the background by a non-interactive shell (``... &`` in a
    script) inherits SIGINT as ignored, and so would its runs: they would ignore the
    stop request, and be killed by SIGTERM after --stop-timeout without saving their
    "interrupted" checkpoint. The runs are in their own session, out of reach of the
    terminal's Ctrl-C, so they can take SIGINT again. (The launcher has no threads,
    which ``preexec_fn`` requires.)
    """
    signal.signal(signal.SIGINT, signal.SIG_DFL)


class RunProcess:
    """A started run: its process (leader of a new process group) and its log file."""

    def __init__(self, run: Run, gpu: str, environ=None):
        self.run = run
        run.run_dir.mkdir(parents=True, exist_ok=True)
        run.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(run.log_path, "ab") as log:
            header = f"\n===== {_now()} starting on GPU {gpu}\n$ {shlex.join(run.command)}\n"
            log.write(header.encode("utf-8", "surrogateescape"))
            log.flush()
            # A new session keeps the terminal's Ctrl-C away from the runs; the
            # scheduler forwards it to each process group instead.
            self.popen = subprocess.Popen(
                run.command,
                cwd=REPO_ROOT,
                env=child_env(os.environ if environ is None else environ, gpu),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=_take_sigint,
            )
        # The run outlives a killed launcher; run.pid keeps a later invocation
        # from starting it a second time (see live_pid).
        try:
            run.pid_file.write_text(f"{self.popen.pid}\n", encoding="utf-8")
        except OSError:
            pass

    @property
    def pid(self) -> int:
        return self.popen.pid

    def poll(self) -> int | None:
        return self.popen.poll()

    def signal(self, sig: int) -> None:
        try:
            os.killpg(self.popen.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def close(self, returncode: int, elapsed: float) -> None:
        try:
            self.run.pid_file.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            with open(self.run.log_path, "ab") as log:
                log.write(f"===== {_now()} {describe_exit(returncode)} after {format_duration(elapsed)}\n".encode())
        except OSError:
            pass


@dataclasses.dataclass
class _Active:
    run: Run
    gpu: str
    process: object
    started: float


class Scheduler:
    """Run every run, at most ``jobs_per_gpu`` at a time on each GPU.

    ``spawn(run, gpu)`` starts a run and returns an object with ``poll()``,
    ``signal(sig)`` and ``close(returncode, elapsed)`` (``RunProcess`` by
    default). ``request_stop`` is the signal handler: the first call stops the
    sweep (SIGINT to every run), later calls escalate to SIGTERM and SIGKILL.
    """

    def __init__(
        self,
        runs,
        gpus,
        jobs_per_gpu: int = 1,
        *,
        spawn=RunProcess,
        clock=time.monotonic,
        sleep=time.sleep,
        poll_seconds: float | None = None,
        stop_timeout: float = 300.0,
        kill_wait: float | None = None,
        gpu_failure_limit: int = 2,
        quick_failure_seconds: float | None = None,
        say=None,
    ):
        if jobs_per_gpu < 1:
            raise LaunchError("--jobs-per-gpu must be at least 1")
        if not gpus:
            raise LaunchError("no GPUs to run on")
        self.pending = collections.deque(runs)
        self.gpus = list(gpus)
        self.capacity = {gpu: jobs_per_gpu for gpu in self.gpus}
        self.spawn = spawn
        self.clock = clock
        self.sleep = sleep
        self.poll_seconds = POLL_SECONDS if poll_seconds is None else poll_seconds
        self.stop_timeout = stop_timeout
        self.kill_wait = KILL_WAIT_SECONDS if kill_wait is None else kill_wait
        self.gpu_failure_limit = gpu_failure_limit
        self.quick_failure_seconds = QUICK_FAILURE_SECONDS if quick_failure_seconds is None else quick_failure_seconds
        self._say = say or (lambda message: _say(f"[{_now()}] {message}"))
        self.active: list[_Active] = []
        self.finished: list[Run] = []
        self.failed: list[tuple[Run, str]] = []
        self.interrupted: list[Run] = []
        self.quick_failures = collections.Counter()
        self.stop_requests = 0
        self.stopping = False

    def request_stop(self, signum=None, frame=None) -> None:
        # Runs inside a signal handler: only count, never print here.
        self.stop_requests += 1

    def free_gpu(self) -> str | None:
        """The least loaded GPU with a free slot (ties: the first listed)."""
        load = collections.Counter(entry.gpu for entry in self.active)
        best = None
        for gpu in self.gpus:
            if load[gpu] < self.capacity[gpu] and (best is None or load[gpu] < load[best]):
                best = gpu
        return best

    def run(self) -> int:
        while True:
            if self.stop_requests:
                self._stop()
                break
            self._reap()
            self._fill()
            if not self.active:
                break
            self.sleep(self.poll_seconds)
        return self.exit_code()

    def exit_code(self) -> int:
        if self.stop_requests:
            return 130
        return 1 if self.failed or self.pending else 0

    def _fill(self) -> None:
        while self.pending and not self.stop_requests:
            gpu = self.free_gpu()
            if gpu is None:
                return
            self._start(self.pending.popleft(), gpu)

    def _start(self, run: Run, gpu: str) -> None:
        try:
            # With --force, a finished run's old marker must not outlive a failed rerun.
            run.done_marker.unlink(missing_ok=True)
            process = self.spawn(run, gpu)
        except OSError as exc:
            self.failed.append((run, f"could not start: {exc}"))
            self._say(f"FAILED to start {run.name}: {exc}")
            return
        self.active.append(_Active(run, gpu, process, self.clock()))
        self._say(f"started  {run.name} on GPU {gpu}; log: {run.log_path}")

    def _reap(self) -> None:
        for entry in list(self.active):
            returncode = entry.process.poll()
            if returncode is None:
                continue
            self.active.remove(entry)
            elapsed = self.clock() - entry.started
            entry.process.close(returncode, elapsed)
            run = entry.run
            if self.stopping:
                self.interrupted.append(run)
                self._say(f"stopped  {run.name} ({describe_exit(returncode)})")
            elif returncode == 0:
                try:
                    write_done_marker(run, elapsed)
                except OSError as exc:
                    self._say(f"warning: could not write {run.done_marker}: {exc}")
                self.finished.append(run)
                self.quick_failures[entry.gpu] = 0
                self._say(f"finished {run.name} after {format_duration(elapsed)}")
            else:
                self.failed.append((run, describe_exit(returncode)))
                self._say(
                    f"FAILED   {run.name}: {describe_exit(returncode)} after {format_duration(elapsed)}; "
                    f"see {run.log_path}"
                )
                self._count_failure(entry.gpu, elapsed)

    def _count_failure(self, gpu: str, elapsed: float) -> None:
        """After ``gpu_failure_limit`` quick failures in a row, run one job fewer on the GPU."""
        if self.gpu_failure_limit <= 0:
            return
        if elapsed >= self.quick_failure_seconds:
            self.quick_failures[gpu] = 0
            return
        self.quick_failures[gpu] += 1
        if self.quick_failures[gpu] < self.gpu_failure_limit or self.capacity[gpu] == 0:
            return
        self.quick_failures[gpu] = 0
        self.capacity[gpu] -= 1
        minutes = self.quick_failure_seconds / 60
        reason = f"{self.gpu_failure_limit} runs in a row failed within {minutes:g} min of starting"
        if self.capacity[gpu]:
            self._say(f"GPU {gpu}: {reason}; it now runs at most {self.capacity[gpu]} at a time")
        else:
            self._say(f"GPU {gpu}: {reason}; no more runs start on it (GPU busy, or a setup problem? see the logs)")

    def _signal_active(self, sig: int) -> None:
        for entry in self.active:
            entry.process.signal(sig)

    def _stop(self) -> None:
        self._reap()  # runs that ended before the stop request keep their status
        self.stopping = True
        if not self.active:
            return
        # The first request asks the runs to stop; every further one (even if
        # it came in before this point) escalates by one step.
        handled = 1
        self._signal_active(signal.SIGINT)
        self._say(
            f"stopping: sent SIGINT to {len(self.active)} run(s), which save an 'interrupted' checkpoint "
            f"and exit; waiting up to {self.stop_timeout:g} s. Press Ctrl-C again to terminate them."
        )
        deadline = self.clock() + self.stop_timeout
        stage = 0  # 1: SIGTERM sent, 2: SIGKILL sent
        while self.active:
            self.sleep(min(self.poll_seconds, 0.5))
            self._reap()
            if not self.active:
                break
            now = self.clock()
            pressed = self.stop_requests > handled
            if not pressed and now < deadline:
                continue
            handled += pressed
            if stage == 0:
                stage, deadline = 1, now + self.kill_wait
                self._signal_active(signal.SIGTERM)
                self._say(f"sent SIGTERM to {len(self.active)} run(s); press Ctrl-C again to kill them")
            elif stage == 1:
                stage, deadline = 2, now + self.kill_wait
                self._signal_active(signal.SIGKILL)
                self._say(f"sent SIGKILL to {len(self.active)} run(s)")
            else:
                pids = ", ".join(str(getattr(entry.process, "pid", "?")) for entry in self.active)
                self._say(f"giving up on {len(self.active)} run(s) that did not exit (pids {pids})")
                self.interrupted.extend(entry.run for entry in self.active)
                self.active.clear()

    def summary(self, skipped: int = 0) -> list[str]:
        parts = [
            f"{len(self.finished)} finished",
            f"{len(self.failed)} failed",
            f"{len(self.interrupted)} stopped",
            f"{len(self.pending)} not started",
        ]
        if skipped:
            parts.append(f"{skipped} skipped (finished earlier)")
        lines = ["Summary: " + ", ".join(parts)]
        lines.extend(f"  failed: {run.name} ({why}); log: {run.log_path}" for run, why in self.failed)
        lines.extend(f"  stopped: {run.name}; log: {run.log_path}" for run in self.interrupted)
        if self.pending:
            names = [run.name for run in self.pending]
            more = f" and {len(names) - 10} more" if len(names) > 10 else ""
            lines.append(f"  not started: {', '.join(names[:10])}{more}")
        if self.failed or self.interrupted or self.pending:
            lines.append("Run the same command again to start the unfinished runs; finished runs are skipped.")
        return lines


def _install_stop_handlers(handler) -> dict:
    """Route SIGINT, SIGTERM and SIGHUP to ``handler``; ignored signals (nohup) stay ignored."""
    previous = {}
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is None or signal.getsignal(sig) == signal.SIG_IGN:
            continue
        previous[sig] = signal.signal(sig, handler)
    return previous


def _restore_handlers(previous: dict) -> None:
    for sig, handler in previous.items():
        signal.signal(sig, handler if handler is not None else signal.SIG_DFL)


# The default tables of scripts/paper_tables.py show every preset's (suite,
# method); the launcher tests check this.
TABLES_COMMAND = "  python scripts/paper_tables.py --curves-dir results/my_curves"


def export_hints(plan: Plan) -> list[str]:
    """The commands that turn the finished runs into tables: from W&B, or from the
    run directories (first, for an --offline plan, whose runs are not in W&B yet).
    Like the runs, they work from the repository root."""
    project = override_value(plan.overrides, "logging.wandb_project") or "anchorq"
    entity = override_value(plan.overrides, "logging.wandb_entity") or os.environ.get("WANDB_ENTITY") or "ENTITY"
    root = shlex.quote(str(plan.output_root))
    wandb_lines, local_lines = [], []
    for preset in plan.presets:
        selection = f"--group {plan.group_prefix}{preset.name} --suite {preset.suite} --method {preset.method}"
        wandb_lines.append(f"  python scripts/export_wandb_curves.py {entity}/{project} {selection}")
        local_lines.append(f"  python scripts/export_local_curves.py {root} {selection}")
    header = "To tabulate the finished runs, run from the repository root:"
    if plan.offline:
        wandb_dirs = shlex.quote(override_value(plan.overrides, "logging.wandb_log_dir_base") or "logs/wandb")
        return [
            header,
            *local_lines,
            TABLES_COMMAND,
            f"After `wandb sync {wandb_dirs}/*/wandb/offline-run-*` the runs are in W&B, and "
            "scripts/export_wandb_curves.py can export them too.",
        ]
    return [
        header,
        *wandb_lines,
        TABLES_COMMAND,
        "Without W&B, export the curves from the run directories instead of with export_wandb_curves.py:",
        *local_lines,
    ]


# --------------------------------------------------------------------------- command line


def build_parser() -> argparse.ArgumentParser:
    description, _, examples = (__doc__ or "").partition("\nExamples:\n")
    parser = argparse.ArgumentParser(
        prog="python scripts/reproduce/launch.py",
        usage="%(prog)s --suite {libero15,hard10}\n         --method METHOD [METHOD ...] [options]",
        description=description,
        epilog="examples:\n" + examples if examples else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    what = parser.add_argument_group("what to run")
    what.add_argument(
        "--suite",
        required=True,
        choices=tuple(SUITES),
        help="task split: libero15 (LIBERO-90 tasks 13 31 35 41 43 44 49 52 69 73 74 75 78 79 81) "
        "or hard10 (tasks 1 3 18 25 36 37 49 63 69 78)",
    )
    what.add_argument(
        "--method",
        required=True,
        action="extend",
        nargs="+",
        choices=METHODS,
        metavar="METHOD",
        help=f"method(s) to run, see above (repeatable): {', '.join(METHODS)}",
    )
    what.add_argument(
        "--tasks", action="extend", nargs="+", metavar="T", help="LIBERO-90 task ids (default: the suite's tasks)"
    )
    what.add_argument("--seeds", action="extend", nargs="+", metavar="S", help="training seeds (default: 0 1 2 3)")
    what.add_argument(
        "--demo-dir",
        metavar="DIR",
        help="hard10: directory of recorded demos; per task the lowest-numbered episode with both "
        "task<T>_ep<K>_raw.npz (read by AnchorQ) and task<T>_ep<K>_noise.npz (read by DSRL) is used "
        "(see above for the fallback)",
    )
    what.add_argument(
        "--demo",
        action="append",
        metavar="TASK=STEM",
        help="hard10: warm-start TASK from <STEM>_raw.npz / <STEM>_noise.npz instead (repeatable)",
    )
    what.add_argument(
        "--max-decisions",
        type=int,
        metavar="N",
        help="end each run after N decisions (training.num_rollouts=N; one decision is one "
        "10-step pi0.5 chunk). Default: the preset's value (105000); 50000 is 500k env steps.",
    )
    what.add_argument("--offline", action="store_true", help="log to W&B offline (logging.wandb_offline=true)")
    what.add_argument(
        "--override",
        action="append",
        metavar="KEY=VALUE",
        help="extra Hydra override for every run (repeatable)",
    )
    what.add_argument(
        "--group-prefix",
        default="",
        metavar="PREFIX",
        help="prefix of the W&B group names (default: none, the group is the preset name)",
    )
    what.add_argument(
        "--output-root",
        metavar="DIR",
        help="where the run directories and logs go (default: outputs/reproduce in the repository)",
    )

    how = parser.add_argument_group("how to run")
    how.add_argument(
        "--gpus",
        action="extend",
        nargs="+",
        metavar="GPU",
        help="GPU indices to use (default: CUDA_VISIBLE_DEVICES if set, else every GPU that nvidia-smi lists)",
    )
    how.add_argument(
        "--jobs-per-gpu",
        type=int,
        default=1,
        metavar="N",
        help="runs per GPU at a time (default: 1; pi0.5 needs about 10-15 GB of GPU memory per run)",
    )
    how.add_argument("--force", action="store_true", help="also rerun runs that have a DONE marker")
    how.add_argument(
        "--dry-run",
        action="store_true",
        help="print the commands of the runs that would start, one per line, and exit",
    )
    how.add_argument(
        "--python",
        metavar="CMD",
        help="Python command for the runs, e.g. 'uv run --no-sync python' (default: the "
        "interpreter running this script)",
    )
    how.add_argument(
        "--stop-timeout",
        type=float,
        default=300.0,
        metavar="SECONDS",
        help="after Ctrl-C, how long the runs may take to save and exit before they get SIGTERM (default: 300)",
    )
    how.add_argument(
        "--gpu-failure-limit",
        type=int,
        default=2,
        metavar="N",
        help="when N runs in a row fail within 10 minutes of starting on one GPU, run one job "
        "fewer on it from then on, and none once it is down to zero (default: 2; 0 turns this off)",
    )
    how.add_argument(
        "--skip-check",
        action="store_true",
        help="do not compose the presets' configs with Hydra before starting",
    )
    return parser


def dry_run(plan: Plan, force: bool = False, out=None, err=None) -> int:
    out, err = out or sys.stdout, err or sys.stderr
    to_start, skipped, notes = split_done(plan.runs, force)
    for warning in plan.warnings + notes:
        print(f"warning: {warning}", file=err)
    for preset in plan.presets:
        if not preset.config_file.is_file():
            print(f"warning: {preset.config_file} does not exist", file=err)
    for run in to_start:
        print(shlex.join(run.command), file=out)
    print(
        f"dry run: {len(to_start)} run(s) to start, {len(skipped)} skipped (DONE). Each run starts in "
        f"{REPO_ROOT} with CUDA_VISIBLE_DEVICES=<its GPU> XLA_PYTHON_CLIENT_PREALLOCATE=false.",
        file=err,
    )
    return 0


def check_run_options(args: argparse.Namespace) -> None:
    if args.jobs_per_gpu < 1:
        raise LaunchError("--jobs-per-gpu must be at least 1")
    if not args.stop_timeout >= 0:  # also rejects nan
        raise LaunchError("--stop-timeout must be at least 0")
    if args.gpu_failure_limit < 0:
        raise LaunchError("--gpu-failure-limit must be at least 0 (0 turns it off)")


def launch(plan: Plan, args: argparse.Namespace) -> int:
    check_run_options(args)
    missing = [preset.config_file for preset in plan.presets if not preset.config_file.is_file()]
    if missing:
        raise LaunchError("preset config(s) not found: " + ", ".join(map(str, missing)))
    if shutil.which(plan.python[0]) is None:
        raise LaunchError(f"Python command not found: {plan.python[0]} (see --python)")
    gpus = resolve_gpus(args.gpus, os.environ)
    check_egl_device(gpus, os.environ)
    for warning in plan.warnings:
        _warn(warning)

    to_start, skipped, notes = split_done(plan.runs, args.force)
    for note in notes:
        _warn(note)
    for preset in plan.presets:
        count = sum(run.preset is preset for run in plan.runs)
        _say(f"{preset.name}: {count} run(s) ({len(plan.tasks)} task(s) x {len(plan.seeds)} seed(s))")
    _say(f"{len(to_start)} run(s) to start, {len(skipped)} skipped (finished earlier); output in {plan.output_root}")
    if not to_start:
        _say("Nothing to do; --force runs the finished runs again.")
        return 0
    jobs = "1 run" if args.jobs_per_gpu == 1 else f"{args.jobs_per_gpu} runs"
    _say(f"GPUs {' '.join(gpus)}, {jobs} per GPU at a time")
    for warning in free_memory_warnings(gpus, args.jobs_per_gpu):
        _warn(warning)
    if not args.skip_check:
        check_composition(to_start)

    scheduler = Scheduler(
        to_start,
        gpus,
        args.jobs_per_gpu,
        stop_timeout=args.stop_timeout,
        gpu_failure_limit=args.gpu_failure_limit,
    )
    previous = _install_stop_handlers(scheduler.request_stop)
    try:
        code = scheduler.run()
    finally:
        _restore_handlers(previous)
    for line in scheduler.summary(skipped=len(skipped)):
        _say(line)
    if scheduler.finished or skipped:
        for line in export_hints(plan):
            _say(line)
    return code


def main(argv=None) -> int:
    if sys.version_info < (3, 8):
        _say("scripts/reproduce/launch.py needs Python 3.8 or newer (the repository uses 3.11)", sys.stderr)
        return 2
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        plan = make_plan(args)
        check_run_options(args)
        if args.dry_run:
            return dry_run(plan, force=args.force)
        return launch(plan, args)
    except LaunchError as exc:
        _say(f"{parser.prog}: error: {exc}", sys.stderr)
        return 2
    except KeyboardInterrupt:
        _say("interrupted", sys.stderr)
        return 130
    except BrokenPipeError:
        # e.g. --dry-run | head: stop quietly, also at interpreter shutdown.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return 1


if __name__ == "__main__":
    sys.exit(main())
