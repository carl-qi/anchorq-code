#!/usr/bin/env python3
"""Launch the RoboTwin 2.0 runs (AnchorQ, DSRL, base pi0.5) on local GPUs.

A run is one (sweep, task, seed). The launcher queues the runs and starts
each one in the runtime image (robotwin/runtime/run.sh) as soon as a GPU is
free, one run per GPU at a time by default (see --jobs-per-gpu), until all of
them have finished. It needs only the Python standard library and Docker; build
the image first with robotwin/runtime/build.sh.

Methods (--method, repeatable), on the RoboTwin-6T suite (handover_block,
handover_mic, place_cans_plasticbox, lift_pot, place_can_basket, move_can_pot):

  anchorq        AnchorQ (adaptive beta, adaptive sigma)
  dsrl           DSRL
  pi05_zeroshot  base pi0.5, zero-shot evaluation

The sweeps of each method (--list shows them in full):

  anchorq_robotwin6         the 6 suite tasks; 17,000 decisions of 30 env
                            steps (510k env steps), 4 lanes
  dsrl_bimanual10, dsrl_selected10
                            10 tasks each; 50,000 decisions of 50 env steps
                            (2.5M), 8 lanes
  pi05_zeroshot_bimanual10, pi05_zeroshot_easy31
                            10 and 31 tasks; 25 evaluation episodes, 8 lanes

A task that is in both sweeps of a method runs in each (8 runs with 4 seeds):
handover_block, handover_mic and place_can_basket for DSRL, handover_mic and
lift_pot for the base evaluation.

A sweep seeds the simulator scenes of a run by the task's position (index)
in the sweep's task list: --environment-seed-start 930000 + index * 100000 +
seed * 10000 for training, --runtime-seed 1930000 (bimanual10) or 5930000
(easy31) + index * 100000 + seed * 10000 for base evaluations. So the same
task trains on different scenes in different sweeps. Evaluation scenes are the
same for every run: 25 episodes from scene seed 9000000. By default only the
suite tasks of each sweep run, at their original positions; --all-tasks runs
every task of the sweeps. Seeds 0-3.

Each run is started as

  ROBOTWIN_ARTIFACTS=<run dir> ROBOTWIN_CONTAINER_NAME=<name> [W&B variables]
  robotwin/runtime/run.sh <GPU> <subcommand> <the sweep's arguments>
      [--eval-frequency N] [--eval-episodes N] --output-dir /artifacts

with <run dir> = <output root>/<sweep>/<task>_s<seed>, and its output is
appended to <output root>/logs/<sweep>_<task>_s<seed>.log. The run's results
are in <run dir>. When a run exits with status 0 the launcher writes
<run dir>/DONE, and later invocations skip the run unless --force is given:
run the same command again to complete an interrupted or partly failed
sweep. Training cannot resume, so an unfinished training run
starts over (in a new <run name>_<time> directory); a base evaluation keeps
its finished episodes. While a run is running, the process ID of its docker
client is in <run dir>/run.pid, and a later invocation does not start a run
whose process or container is still alive. The queue goes seed by seed, so
one seed of every sweep and task is done first.

W&B logging is on by default (--offline logs offline, --no-wandb turns it
off), and online logging needs WANDB_API_KEY in the environment. Runs go to
group <group prefix><sweep> with run name <sweep>_<task>_s<seed>. Their run
ID is derived from the group and run name, and for training runs also from
the attempt number (counted in <run dir>/attempts): a training run that is
started again gets a new W&B run, a base evaluation continues its own.
Ctrl-C (or SIGTERM) stops the sweep: the runs receive SIGINT and exit. Press
Ctrl-C again to send SIGTERM, and a third time to send SIGKILL (and docker
kill). Stopped runs are not marked DONE.

Examples:
  # AnchorQ, 6 tasks x 4 seeds, on every visible GPU
  python robotwin/scripts/launch.py --method anchorq

  # DSRL (36 runs) and base pi0.5 (32 runs) on GPUs 0-3, with a local copy
  # of the pi0.5 checkpoint
  python robotwin/scripts/launch.py --method dsrl pi05_zeroshot \\
      --gpus 0 1 2 3 --checkpoint ~/checkpoints/pi05_robotwin

  # Smoke test: one short AnchorQ run that learns and evaluates once
  python robotwin/scripts/launch.py --method anchorq --tasks lift_pot \\
      --seeds 0 --max-steps 1200 --eval-every 1200 --eval-episodes 4 \\
      --offline --output-root robotwin/artifacts/smoke

  # Print the commands of all runs without starting anything
  python robotwin/scripts/launch.py --method anchorq dsrl pi05_zeroshot \\
      --dry-run

Afterwards, export the curves of each method with scripts/export_wandb_curves.py
and tabulate them with scripts/paper_tables.py --curves-dir <dir> --table
robotwin --rule paper (the launcher prints the commands).
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_ROOT = REPO_ROOT / "robotwin"
CONFIG_DIR = BENCHMARK_ROOT / "configs"
RUN_SCRIPT = BENCHMARK_ROOT / "runtime" / "run.sh"
DEFAULT_OUTPUT_ROOT = BENCHMARK_ROOT / "artifacts" / "reproduce"
DEFAULT_IMAGE = "anchorq-robotwin:latest"
DEFAULT_WANDB_PROJECT = "anchorq-robotwin"  # robotwin_benchmark.wandb_logging's default
IMAGE_CONFIG_DIR = "/opt/frs-robotwin-benchmark/configs"  # the configs inside the image
CONTAINER_OUTPUT_DIR = "/artifacts"  # run.sh mounts the run directory here
CONTAINER_CHECKPOINT = "/checkpoint"  # run.sh mounts ROBOTWIN_CHECKPOINT here
DONE_MARKER = "DONE"
PID_FILE = "run.pid"  # process ID of the run's docker client, removed when the launcher reaps it
ATTEMPTS_FILE = "attempts"  # how often the run was started; part of its W&B run ID

TRAIN_ANCHORQ = "train-frs-candidate-q"
TRAIN_DSRL = "train-dsrl"
EVALUATE = "evaluate"

# RoboTwin-6T, the 6-task suite, in the order of the anchorq_robotwin6 sweep.
SUITE = (
    "handover_block",
    "handover_mic",
    "place_cans_plasticbox",
    "lift_pot",
    "place_can_basket",
    "move_can_pot",
)
# The task lists of the sweeps, in their original order: a task's position
# sets the simulator seeds of its runs. place_bread_skillet is part of two
# lists but not of the suite.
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
# The 31 tasks of configs/task_registry.yaml that have an easy-mode success rate
# in the pi0.5 checkpoint's model card (published_easy_success) and are supported
# (place_object_scale, the 32nd, crashes upstream and is excluded), alphabetical.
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

ENVIRONMENT_SEED_START = 930_000  # training scenes: + task index * 100000 + seed * 10000
TASK_SEED_STRIDE = 100_000
SEED_STRIDE = 10_000
EVALUATION_SEED_START = 9_000_000  # held-out evaluation scenes, shared by every run
DEFAULT_SEEDS = (0, 1, 2, 3)
METHODS = (
    "anchorq",
    "dsrl",
    "pi05_zeroshot",
)

POLL_SECONDS = 1.0  # how often the scheduler checks on its runs
KILL_WAIT_SECONDS = 10.0  # wait after SIGTERM / SIGKILL while stopping
QUICK_FAILURE_SECONDS = 600.0  # a failure this soon after the start counts against the GPU
DOCKER_TIMEOUT_SECONDS = 60.0
GB_PER_RUN = 40  # GPU memory to plan per run
_GROUP_PREFIX = re.compile(r"[A-Za-z0-9_.-]*")
_TASK_NAME = re.compile(r"[a-z0-9_]+")


class LaunchError(Exception):
    """A problem with the arguments or the setup, reported without a traceback."""


@dataclasses.dataclass(frozen=True)
class Sweep:
    """One sweep: a method on a task list, with its arguments."""

    name: str
    method: str
    subcommand: str
    config: str  # file in robotwin/configs/: the training config, or the protocol of an evaluation
    tasks: tuple  # in the original order; a task's position seeds its runs
    seed_start: int  # environment seed start (training) or runtime seed start (evaluation)
    num_envs: int  # RoboTwin lanes
    steps: int = 0  # training budget in decisions (transitions summed over the lanes)
    checkpoint_every: int = 0  # decisions between checkpoints
    episodes: int = 0  # evaluation episodes
    env_steps_per_decision: int = 0  # env steps one decision executes, for the tables

    @property
    def trains(self) -> bool:
        return self.subcommand != EVALUATE

    @property
    def config_file(self) -> Path:
        return CONFIG_DIR / self.config

    @property
    def image_config(self) -> str:
        return f"{IMAGE_CONFIG_DIR}/{self.config}"

    @property
    def suite_tasks(self) -> tuple:
        return tuple(task for task in self.tasks if task in SUITE)

    def seed_for(self, task: str, seed: int) -> int:
        """The environment seed start (training) or runtime seed (evaluation) of a run."""
        return self.seed_start + self.tasks.index(task) * TASK_SEED_STRIDE + seed * SEED_STRIDE


def _anchorq_sweep(name, tasks):
    return Sweep(
        name,
        "anchorq",
        TRAIN_ANCHORQ,
        "rl_frs_candidate_q_product37_adabeta_adasigma_p10_500k_envsteps.yaml",
        tasks,
        ENVIRONMENT_SEED_START,
        num_envs=4,
        steps=17_000,
        checkpoint_every=2_000,
        env_steps_per_decision=30,
    )


def _dsrl_sweep(name, tasks):
    return Sweep(
        name,
        "dsrl",
        TRAIN_DSRL,
        "rl_dsrl_kl_e32_500k_envsteps.yaml",
        tasks,
        ENVIRONMENT_SEED_START,
        num_envs=8,
        steps=50_000,  # 2.5M env steps; the 500k readout is the evaluation at 10,000
        checkpoint_every=2_000,
        env_steps_per_decision=50,
    )


def _base_sweep(name, tasks, runtime_seed_start):
    return Sweep(
        name,
        "pi05_zeroshot",
        EVALUATE,
        "protocol_model_card.yaml",
        tasks,
        runtime_seed_start,
        num_envs=8,
        episodes=25,
    )


SWEEPS = {
    sweep.name: sweep
    for sweep in (
        _anchorq_sweep("anchorq_robotwin6", SUITE),
        _dsrl_sweep("dsrl_bimanual10", BIMANUAL10),
        _dsrl_sweep("dsrl_selected10", SELECTED10),
        _base_sweep("pi05_zeroshot_bimanual10", BIMANUAL10, 1_930_000),
        _base_sweep("pi05_zeroshot_easy31", EASY31, 5_930_000),
    )
}


@dataclasses.dataclass(frozen=True)
class Run:
    """One run: a sweep's task with one seed."""

    sweep: Sweep
    task: str
    seed: int
    command: tuple  # robotwin-benchmark arguments, passed to run.sh after the GPU index
    run_dir: Path
    log_path: Path
    group: str  # W&B group
    container: str  # docker container name

    @property
    def name(self) -> str:
        return run_name(self.sweep.name, self.task, self.seed)

    @property
    def done_marker(self) -> Path:
        return self.run_dir / DONE_MARKER

    @property
    def pid_file(self) -> Path:
        return self.run_dir / PID_FILE

    @property
    def attempts_file(self) -> Path:
        return self.run_dir / ATTEMPTS_FILE


@dataclasses.dataclass
class Plan:
    runs: list
    sweeps: list
    methods: list
    seeds: list
    output_root: Path
    run_script: Path
    image: str
    checkpoint: Path | None = None
    mount_source: bool = False
    wandb: bool = True
    offline: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None
    group_prefix: str = ""
    warnings: list = dataclasses.field(default_factory=list)


# --------------------------------------------------------------------------- helpers


def run_name(sweep_name: str, task: str, seed: int) -> str:
    return f"{sweep_name}_{task}_s{seed}"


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


def _split_values(values) -> list:
    """Flatten repeated options; each value may also be comma-separated."""
    out = []
    for value in values or ():
        out.extend(part for part in value.replace(",", " ").split() if part)
    return out


def _int_list(values, option: str) -> list:
    result = []
    for text in _split_values(values):
        if not re.fullmatch(r"[0-9]+", text):
            raise LaunchError(f"{option}: {text!r} is not a non-negative integer")
        result.append(int(text))
    return _dedupe(result)


def _abspath(text) -> Path:
    return Path(os.path.abspath(os.path.expanduser(str(text))))


def _short_hash(text: str, length: int) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:length]


def _shown(names) -> str:
    return ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")


# --------------------------------------------------------------------------- planning


def select_sweeps(methods) -> list:
    if not methods:
        raise LaunchError("no --method given")
    unknown = [method for method in methods if method not in METHODS]
    if unknown:
        raise LaunchError(f"unknown method(s) {', '.join(unknown)}; choose from {', '.join(METHODS)}")
    wanted = set(methods)
    return [sweep for sweep in SWEEPS.values() if sweep.method in wanted]


def build_command(
    sweep: Sweep,
    task: str,
    seed: int,
    *,
    max_steps: int | None = None,
    eval_every: int | None = None,
    eval_episodes: int | None = None,
    checkpoint: bool = False,
) -> list:
    """The robotwin-benchmark arguments of a run, in the order of the original commands.

    Those end with --checkpoint (when given); the launcher's own options
    follow, then --output-dir.
    """
    name = run_name(sweep.name, task, seed)
    if sweep.trains:
        command = [
            sweep.subcommand,
            "--training-config",
            sweep.image_config,
            "--task",
            task,
            "--seed",
            str(seed),
            "--run-name",
            name,
            "--environment-seed-start",
            str(sweep.seed_for(task, seed)),
            "--steps",
            str(max_steps if max_steps is not None else sweep.steps),
            "--checkpoint-every",
            str(sweep.checkpoint_every),
            "--rollout-backend",
            "robotwin_native",
            "--num-envs",
            str(sweep.num_envs),
        ]
        if checkpoint:
            command += ["--checkpoint", CONTAINER_CHECKPOINT]
        if eval_every is not None:
            command += ["--eval-frequency", str(eval_every)]
        if eval_episodes is not None:
            command += ["--eval-episodes", str(eval_episodes)]
    else:
        command = [
            EVALUATE,
            "--protocol",
            sweep.image_config,
            "--tasks",
            task,
            "--seed",
            str(seed),
            "--run-name",
            name,
            "--seed-start",
            str(EVALUATION_SEED_START),
            "--runtime-seed",
            str(sweep.seed_for(task, seed)),
            "--split",
            "reproduction",
            "--episodes",
            str(eval_episodes if eval_episodes is not None else sweep.episodes),
        ]
        if checkpoint:
            command += ["--checkpoint", CONTAINER_CHECKPOINT]
        command += ["--num-envs", str(sweep.num_envs)]
    return command + ["--output-dir", CONTAINER_OUTPUT_DIR]


def container_name(output_root: Path, name: str) -> str:
    """Docker container name of a run; unique per output root."""
    return f"robotwin-{name}-{_short_hash(str(output_root), 6)}"


def wandb_run_id(group: str, name: str, attempt: int | None = None) -> str:
    """W&B run ID of a run: the same for the same group, name and attempt.

    A training run that is started again starts over, so each attempt gets its
    own W&B run (``attempt`` 1, 2, ...). A base evaluation keeps its finished
    episodes, so all its attempts log to one W&B run (``attempt`` None).
    """
    key = f"{group}:{name}" if attempt is None else f"{group}:{name}:{attempt}"
    return "robotwin-" + _short_hash(key, 20)


def _select_tasks(sweeps, args) -> dict:
    """{sweep name: tasks to run}, each list in the sweep's own order."""
    requested = _dedupe(_split_values(args.tasks))
    if requested and args.all_tasks:
        raise LaunchError("--tasks and --all-tasks cannot be combined")
    for task in requested:
        if not _TASK_NAME.fullmatch(task):
            raise LaunchError(f"--tasks: {task!r} is not a RoboTwin task name")
    if requested:
        known = {task for sweep in sweeps for task in sweep.tasks}
        unknown = [task for task in requested if task not in known]
        if unknown:
            raise LaunchError(
                f"--tasks: {', '.join(unknown)} is not in any sweep of the selected method(s); "
                "see --list for the tasks of each sweep"
            )
    selected = {}
    for sweep in sweeps:
        if requested:
            tasks = [task for task in sweep.tasks if task in requested]
        elif args.all_tasks:
            tasks = list(sweep.tasks)
        else:
            tasks = list(sweep.suite_tasks)
        if tasks:
            selected[sweep.name] = tasks
    return selected


def _check_decisions(value, option: str, training) -> None:
    """A decision count of the training runs: positive and divisible by every lane count."""
    if value is None:
        return
    if not training:
        raise LaunchError(f"{option} only applies to training methods (not pi05_zeroshot)")
    if value < 1:
        raise LaunchError(f"{option} must be at least 1")
    lanes = sorted({sweep.num_envs for sweep in training})
    if any(value % n for n in lanes):
        raise LaunchError(
            f"{option} {value}: the training runs count decisions summed over their RoboTwin lanes, "
            f"so it must be divisible by {' and '.join(map(str, lanes))} here"
        )


def make_plan(args: argparse.Namespace, environ=None) -> Plan:
    """Validate the arguments and expand them into runs (reads no run state).

    ``environ`` (default: os.environ) supplies ROBOTWIN_BENCHMARK_IMAGE and
    ROBOTWIN_CHECKPOINT, the defaults of --image and --checkpoint.
    """
    environ = os.environ if environ is None else environ
    methods = _dedupe(args.method or [])
    sweeps = select_sweeps(methods)
    seeds = _int_list(args.seeds, "--seeds") or list(DEFAULT_SEEDS)
    selected = _select_tasks(sweeps, args)
    sweeps = [sweep for sweep in sweeps if sweep.name in selected]
    warnings = []
    if args.all_tasks or args.tasks:
        outside = sorted({task for tasks in selected.values() for task in tasks if task not in SUITE})
        if outside:
            warnings.append(
                f"task(s) {', '.join(outside)} are not part of the RoboTwin-6T suite; the RoboTwin table does not use them"
            )

    training = [sweep for sweep in sweeps if sweep.trains]
    _check_decisions(args.max_steps, "--max-steps", training)
    _check_decisions(args.eval_every, "--eval-every", training)
    if args.eval_episodes is not None and args.eval_episodes < 1:
        raise LaunchError("--eval-episodes must be at least 1")
    group_prefix = args.group_prefix or ""
    if not _GROUP_PREFIX.fullmatch(group_prefix):
        raise LaunchError("--group-prefix may contain only letters, digits, '_', '.' and '-'")
    wandb = not args.no_wandb
    if args.no_wandb and (args.offline or args.wandb_project or args.wandb_entity):
        raise LaunchError("--no-wandb cannot be combined with --offline, --wandb-project or --wandb-entity")

    output_root = _abspath(args.output_root) if args.output_root else DEFAULT_OUTPUT_ROOT
    if ":" in str(output_root):
        raise LaunchError(f"--output-root {output_root}: docker cannot mount a path that contains ':'")
    checkpoint = None
    checkpoint_text = args.checkpoint or environ.get("ROBOTWIN_CHECKPOINT")
    if checkpoint_text:
        option = "--checkpoint" if args.checkpoint else "ROBOTWIN_CHECKPOINT"
        checkpoint = _abspath(checkpoint_text)
        if not checkpoint.is_dir():
            raise LaunchError(f"{option} {checkpoint} is not a directory")
        if ":" in str(checkpoint):
            raise LaunchError(f"{option} {checkpoint}: docker cannot mount a path that contains ':'")
    run_script = _abspath(args.run_script) if args.run_script else RUN_SCRIPT
    image = args.image or environ.get("ROBOTWIN_BENCHMARK_IMAGE") or DEFAULT_IMAGE

    runs = []
    # Seed by seed, so that one seed of every sweep and task finishes first.
    for seed in seeds:
        for sweep in sweeps:
            for task in selected[sweep.name]:
                name = run_name(sweep.name, task, seed)
                command = build_command(
                    sweep,
                    task,
                    seed,
                    max_steps=args.max_steps if sweep.trains else None,
                    eval_every=args.eval_every if sweep.trains else None,
                    eval_episodes=args.eval_episodes,
                    checkpoint=checkpoint is not None,
                )
                runs.append(
                    Run(
                        sweep=sweep,
                        task=task,
                        seed=seed,
                        command=tuple(command),
                        run_dir=output_root / sweep.name / f"{task}_s{seed}",
                        log_path=output_root / "logs" / f"{name}.log",
                        group=f"{group_prefix}{sweep.name}",
                        container=container_name(output_root, name),
                    )
                )
    return Plan(
        runs=runs,
        sweeps=sweeps,
        methods=[method for method in METHODS if method in methods],
        seeds=seeds,
        output_root=output_root,
        run_script=run_script,
        image=image,
        checkpoint=checkpoint,
        mount_source=bool(args.mount_source),
        wandb=wandb,
        offline=bool(args.offline),
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        group_prefix=group_prefix,
        warnings=warnings,
    )


# --------------------------------------------------------------------------- run state


def read_attempts(run: Run) -> int:
    try:
        return max(0, int(run.attempts_file.read_text(encoding="utf-8").split()[0]))
    except (OSError, ValueError, IndexError):
        return 0


def write_attempts(run: Run, attempt: int) -> None:
    run.run_dir.mkdir(parents=True, exist_ok=True)
    tmp = run.attempts_file.with_name(ATTEMPTS_FILE + ".tmp")
    tmp.write_text(f"{attempt}\n", encoding="utf-8")
    os.replace(tmp, run.attempts_file)


def run_environment(plan: Plan, run: Run, attempt: int) -> dict:
    """The variables the launcher sets for run.sh (on top of its own environment)."""
    env = {
        "ROBOTWIN_ARTIFACTS": str(run.run_dir),
        "ROBOTWIN_CONTAINER_NAME": run.container,
        "ROBOTWIN_BENCHMARK_IMAGE": plan.image,
    }
    if plan.checkpoint is not None:
        env["ROBOTWIN_CHECKPOINT"] = str(plan.checkpoint)
    if plan.mount_source:
        env["ROBOTWIN_MOUNT_SOURCE"] = "1"
    if not plan.wandb:
        env["ROBOTWIN_WANDB_ENABLED"] = "0"
        return env
    env.update(
        {
            "ROBOTWIN_WANDB_ENABLED": "1",
            "ROBOTWIN_WANDB_GROUP": run.group,
            "ROBOTWIN_WANDB_RUN_NAME": run.name,
            "ROBOTWIN_WANDB_RUN_ID": wandb_run_id(run.group, run.name, attempt if run.sweep.trains else None),
        }
    )
    if plan.wandb_project:
        env["ROBOTWIN_WANDB_PROJECT"] = plan.wandb_project
    if plan.wandb_entity:
        env["ROBOTWIN_WANDB_ENTITY"] = plan.wandb_entity
    if plan.offline:
        env["WANDB_MODE"] = "offline"
    return env


def shown_command(plan: Plan, run: Run, gpu: str, attempt: int) -> str:
    env = run_environment(plan, run, attempt)
    assignments = " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())
    return f"{assignments} {shlex.join([str(plan.run_script), gpu, *run.command])}"


def recorded_arguments(marker: Path) -> list | None:
    try:
        for line in marker.read_text(encoding="utf-8").splitlines():
            if line.startswith("arguments: "):
                return shlex.split(line[len("arguments: ") :])
    except (OSError, ValueError):
        pass
    return None


def write_done_marker(run: Run, elapsed: float) -> None:
    run.run_dir.mkdir(parents=True, exist_ok=True)
    tmp = run.done_marker.with_name(DONE_MARKER + ".tmp")
    tmp.write_text(
        f"exit status 0 at {_now()} after {format_duration(elapsed)} (attempt {read_attempts(run)})\n"
        f"arguments: {shlex.join(run.command)}\n",
        encoding="utf-8",
    )
    os.replace(tmp, run.done_marker)


def live_pid(run: Run) -> int | None:
    """The process ID in the run's run.pid if that process is still alive, else None.

    A run started by an earlier invocation keeps running when that launcher is
    killed. Where /proc exists (Linux), the process must also carry the run's
    name in its arguments (run.sh and the docker client it becomes both do), so
    that a reused process ID does not count.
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
    return pid if run.name.encode() in argv else None


def running_containers() -> set | None:
    """Names of the running docker containers, or None if docker cannot tell."""
    try:
        result = subprocess.run(
            ["docker", "ps", "--format", "{{.Names}}"],
            capture_output=True,
            text=True,
            timeout=DOCKER_TIMEOUT_SECONDS,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


def split_done(runs, force: bool = False, containers=None):
    """(runs to start, runs skipped because of their DONE marker, notes).

    A run whose run.pid names a live process (see live_pid), or whose container
    is in ``containers`` (the running ones), is still running from an earlier
    invocation: it is not started again, also not with --force, and a note
    names it.
    """
    to_start, skipped, changed, running = [], [], [], []
    for run in runs:
        if not force and run.done_marker.is_file():
            skipped.append(run)
            recorded = recorded_arguments(run.done_marker)
            if recorded is not None and recorded != list(run.command):
                changed.append(run.name)
            continue
        pid = live_pid(run)
        if pid is not None:
            running.append(f"{run.name} (pid {pid})")
        elif containers and run.container in containers:
            running.append(f"{run.name} (container {run.container})")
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
            "again. No launcher marks them DONE when they finish: wait for them (or stop one with "
            "docker stop <container>), then run the same command again, which starts the unfinished ones over."
        )
    return to_start, skipped, notes


# --------------------------------------------------------------------------- GPUs


def nvidia_smi_query(fields) -> list | None:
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


def resolve_gpus(requested, environ, query=None) -> list:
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
                "(each run gets docker run --gpus device=<index>)."
            )
    gpus = [str(int(gpu)) for gpu in gpus]
    repeated = sorted({gpu for gpu in gpus if gpus.count(gpu) > 1}, key=int)
    if repeated:
        raise LaunchError(f"{source} lists GPU {', '.join(repeated)} more than once; use --jobs-per-gpu instead")
    return gpus


def free_memory_warnings(gpus, jobs_per_gpu: int, query=None) -> list:
    rows = (query or nvidia_smi_query)(["index", "memory.free"])
    if not rows:
        return []
    free = {}
    for row in rows:
        try:
            free[str(int(row[0]))] = float(row[1]) / 1024  # MiB -> GB (roughly)
        except (IndexError, ValueError):
            continue
    need = jobs_per_gpu * GB_PER_RUN
    warnings = []
    for gpu in gpus:
        if gpu not in free:
            warnings.append(f"GPU {gpu} is not listed by nvidia-smi")
        elif free[gpu] < need:
            runs = "1 run" if jobs_per_gpu == 1 else f"{jobs_per_gpu} runs"
            warnings.append(
                f"GPU {gpu} has {free[gpu]:.1f} GB free; plan on about {need} GB for {runs} "
                "(pi0.5, critics, CuRobo and the simulators' renderers)"
            )
    return warnings


# --------------------------------------------------------------------------- running


def docker_kill(container: str) -> None:
    """Kill a run's container: SIGKILL on its docker client does not reach the container."""
    try:
        subprocess.run(
            ["docker", "kill", container],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=DOCKER_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError):
        pass


class RunProcess:
    """A started run: run.sh (which becomes the docker client), in a new process group."""

    def __init__(self, run: Run, gpu: str, plan: Plan, environ=None):
        self.run = run
        attempt = read_attempts(run) + 1
        write_attempts(run, attempt)
        run.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ if environ is None else environ)
        env.update(run_environment(plan, run, attempt))
        with open(run.log_path, "ab") as log:
            header = f"\n===== {_now()} attempt {attempt} on GPU {gpu}\n$ {shown_command(plan, run, gpu, attempt)}\n"
            log.write(header.encode("utf-8", "surrogateescape"))
            log.flush()
            # A new session keeps the terminal's Ctrl-C away from the runs; the
            # scheduler forwards it to each process group instead. The docker
            # client passes the signals on to the container.
            self.popen = subprocess.Popen(
                [str(plan.run_script), gpu, *run.command],
                cwd=REPO_ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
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
        if sig == signal.SIGKILL:
            docker_kill(self.run.container)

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
    ``signal(sig)`` and ``close(returncode, elapsed)`` (a ``RunProcess``).
    ``request_stop`` is the signal handler: the first call stops the sweep
    (SIGINT to every run), later calls escalate to SIGTERM and SIGKILL.
    """

    def __init__(
        self,
        runs,
        gpus,
        jobs_per_gpu: int = 1,
        *,
        spawn,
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
        self.active = []
        self.finished = []
        self.failed = []
        self.interrupted = []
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
            f"stopping: sent SIGINT to {len(self.active)} run(s); waiting up to {self.stop_timeout:g} s for "
            "them to exit. Press Ctrl-C again to terminate them."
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
                self._say(f"sent SIGKILL to {len(self.active)} run(s) and killed their containers")
            else:
                pids = ", ".join(str(getattr(entry.process, "pid", "?")) for entry in self.active)
                self._say(f"giving up on {len(self.active)} run(s) that did not exit (pids {pids})")
                self.interrupted.extend(entry.run for entry in self.active)
                self.active.clear()

    def summary(self, skipped: int = 0) -> list:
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


def export_hints(plan: Plan) -> list:
    project = plan.wandb_project or os.environ.get("ROBOTWIN_WANDB_PROJECT") or DEFAULT_WANDB_PROJECT
    entity = (
        plan.wandb_entity or os.environ.get("ROBOTWIN_WANDB_ENTITY") or os.environ.get("WANDB_ENTITY") or "ENTITY"
    )
    lines = []
    if plan.offline:
        lines.append("The runs logged to W&B offline; upload them first:")
        lines.append(f"  wandb sync {plan.output_root}/*/*/wandb/*/wandb/offline-run-*")
    lines.append("To tabulate the finished runs, export their curves and build the RoboTwin table:")
    for method in plan.methods:
        sweeps = [sweep for sweep in plan.sweeps if sweep.method == method]
        if not sweeps:
            continue
        parts = [f"python scripts/export_wandb_curves.py {entity}/{project}"]
        parts += [f"--group {plan.group_prefix}{sweep.name}" for sweep in sweeps]
        parts += ["--state finished", "--suite robotwin6", f"--method {method}"]
        if sweeps[0].trains:
            parts.append(f"--env-steps-per-x {sweeps[0].env_steps_per_decision}")
        else:
            parts.append("--kind constant")
        if len(sweeps) > 1:
            parts.append("--duplicates all")  # pooled (best of 8) or averaged sweeps keep every run
        parts.append("--out-dir results/my_curves")
        lines.append("  " + " ".join(parts))
    # --rule paper: the default rule (interp) leaves AnchorQ's 500k cell empty, because its
    # runs are last evaluated at 480k.
    lines.append("  python scripts/paper_tables.py --curves-dir results/my_curves --table robotwin --rule paper")
    return lines


# --------------------------------------------------------------------------- command line


def build_parser() -> argparse.ArgumentParser:
    description, _, examples = (__doc__ or "").partition("\nExamples:\n")
    parser = argparse.ArgumentParser(
        prog="python robotwin/scripts/launch.py",
        usage="%(prog)s --method METHOD [METHOD ...] [options]",
        description=description,
        epilog="examples:\n" + examples if examples else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    what = parser.add_argument_group("what to run")
    what.add_argument(
        "--method",
        action="extend",
        nargs="+",
        choices=METHODS,
        metavar="METHOD",
        help=f"method(s) to run, see above (repeatable): {', '.join(METHODS)}",
    )
    what.add_argument(
        "--tasks",
        action="extend",
        nargs="+",
        metavar="TASK",
        help="only these tasks, in every sweep that has them (default: the suite tasks of each sweep)",
    )
    what.add_argument(
        "--all-tasks",
        action="store_true",
        help="run every task of the sweeps (10 or 31), not only the suite tasks",
    )
    what.add_argument("--seeds", action="extend", nargs="+", metavar="S", help="seeds (default: 0 1 2 3)")
    what.add_argument(
        "--max-steps",
        type=int,
        metavar="N",
        help="end each training run after N decisions (--steps N; decisions are summed over the RoboTwin "
        "lanes, so N must be divisible by 4 for AnchorQ and by 8 for DSRL). Default: the sweep's budget "
        "(17000, or 50000 for the 2.5M-step DSRL sweeps)",
    )
    what.add_argument(
        "--eval-every",
        type=int,
        metavar="N",
        help="evaluate the training runs every N decisions (--eval-frequency N; divisible by 4 for AnchorQ "
        "and by 8 for DSRL). Default: 2000; set it with --max-steps for smoke tests",
    )
    what.add_argument(
        "--eval-episodes",
        type=int,
        metavar="N",
        help="evaluation episodes: of every periodic evaluation of a training run (--eval-episodes N), "
        "and of a base evaluation (--episodes N). Default: 25; fewer for smoke tests",
    )
    what.add_argument(
        "--checkpoint",
        metavar="DIR",
        help="a local copy of the pi0.5 checkpoint (the Hugging Face model at the revision in "
        "robotwin/runtime/runtime.lock.yaml), mounted read-only and passed as --checkpoint. Default: "
        "ROBOTWIN_CHECKPOINT if set, else the Hugging Face cache, which downloads it on first use",
    )
    what.add_argument(
        "--group-prefix",
        default="",
        metavar="PREFIX",
        help="prefix of the W&B group names (default: none, the group is the sweep name)",
    )
    what.add_argument("--wandb-project", metavar="NAME", help=f"W&B project (default: {DEFAULT_WANDB_PROJECT})")
    what.add_argument(
        "--wandb-entity",
        metavar="NAME",
        help="W&B entity (default: ROBOTWIN_WANDB_ENTITY or WANDB_ENTITY, else your W&B default)",
    )
    what.add_argument("--offline", action="store_true", help="log to W&B offline (WANDB_MODE=offline); sync later")
    what.add_argument("--no-wandb", action="store_true", help="do not log to W&B (results are still written locally)")
    what.add_argument(
        "--output-root",
        metavar="DIR",
        help="where the run directories and logs go (default: robotwin/artifacts/reproduce)",
    )
    what.add_argument("--list", action="store_true", help="list the sweeps of the selected methods (all by default) and exit")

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
        help=f"runs per GPU at a time (default: 1; plan on about {GB_PER_RUN} GB of GPU memory per run)",
    )
    how.add_argument(
        "--image",
        metavar="IMAGE",
        help=f"runtime image (default: ROBOTWIN_BENCHMARK_IMAGE if set, else {DEFAULT_IMAGE})",
    )
    how.add_argument(
        "--mount-source",
        action="store_true",
        help="run this checkout's robotwin_benchmark, configs, runtime and anchorq instead of the image's "
        "copies (ROBOTWIN_MOUNT_SOURCE=1), e.g. to try a change without rebuilding",
    )
    how.add_argument("--force", action="store_true", help="also rerun runs that have a DONE marker")
    how.add_argument(
        "--dry-run",
        action="store_true",
        help="print the commands of the runs that would start, one per line, and exit",
    )
    how.add_argument(
        "--stop-timeout",
        type=float,
        default=300.0,
        metavar="SECONDS",
        help="after Ctrl-C, how long the runs may take to exit before they get SIGTERM (default: 300)",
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
        help="do not check for docker, the image and WANDB_API_KEY before starting",
    )
    how.add_argument(
        "--run-script",
        metavar="PATH",
        help="script that starts one run as SCRIPT GPU ARGS... (default: robotwin/runtime/run.sh; for testing)",
    )
    return parser


def list_sweeps(methods, out=None) -> int:
    out = out or sys.stdout
    sweeps = select_sweeps(methods) if methods else list(SWEEPS.values())
    for sweep in sweeps:
        if sweep.trains:
            what = (
                f"{sweep.subcommand}, {sweep.steps} decisions x {sweep.env_steps_per_decision} env steps, "
                f"{sweep.num_envs} lanes, checkpoint every {sweep.checkpoint_every}, "
                f"--environment-seed-start {sweep.seed_start} + index * {TASK_SEED_STRIDE} + seed * {SEED_STRIDE}"
            )
        else:
            what = (
                f"{sweep.subcommand}, {sweep.episodes} episodes, {sweep.num_envs} lanes, "
                f"--runtime-seed {sweep.seed_start} + index * {TASK_SEED_STRIDE} + seed * {SEED_STRIDE}"
            )
        print(f"{sweep.name} ({sweep.method}): {what}", file=out)
        print(f"  config: robotwin/configs/{sweep.config}", file=out)
        tasks = ", ".join(f"{index} {task}{'*' if task in SUITE else ''}" for index, task in enumerate(sweep.tasks))
        print(f"  tasks: {tasks}", file=out)
    print("* RoboTwin-6T suite task (run by default)", file=out)
    return 0


def dry_run(plan: Plan, force: bool = False, out=None, err=None) -> int:
    out, err = out or sys.stdout, err or sys.stderr
    to_start, skipped, notes = split_done(plan.runs, force)
    for warning in plan.warnings + notes:
        print(f"warning: {warning}", file=err)
    for sweep in plan.sweeps:
        if not sweep.config_file.is_file():
            print(f"warning: {sweep.config_file} does not exist", file=err)
    for run in to_start:
        print(shown_command(plan, run, "<GPU>", read_attempts(run) + 1), file=out)
    out.flush()  # with 2>&1, the summary must not land inside a buffered command line
    print(
        f"dry run: {len(to_start)} run(s) to start, {len(skipped)} skipped (DONE). <GPU> is the index of the "
        f"GPU the run gets; output in {plan.output_root}.",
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


def preflight(plan: Plan) -> None:
    """Docker, the image and the W&B key, before hours of GPU time are queued."""
    if shutil.which("docker") is None:
        raise LaunchError("docker not found on PATH; the runs start in the runtime image (see robotwin/README.md)")
    try:
        result = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", plan.image],
            capture_output=True,
            text=True,
            timeout=DOCKER_TIMEOUT_SECONDS,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise LaunchError(f"could not ask docker for the image {plan.image}: {exc}") from exc
    if result.returncode != 0:
        raise LaunchError(
            f"docker image {plan.image} not found; build it with robotwin/runtime/build.sh or pass --image"
        )
    offline = plan.offline or os.environ.get("WANDB_MODE", "").strip().lower() in ("offline", "disabled", "dryrun")
    if plan.wandb and not offline and not os.environ.get("WANDB_API_KEY"):
        raise LaunchError(
            "W&B logging is on but WANDB_API_KEY is not set (the containers do not see `wandb login`). "
            "Export WANDB_API_KEY, or pass --offline (sync later) or --no-wandb."
        )


def launch(plan: Plan, args: argparse.Namespace) -> int:
    check_run_options(args)
    missing = [sweep.config_file for sweep in plan.sweeps if not sweep.config_file.is_file()]
    if missing:
        raise LaunchError("config(s) not found: " + ", ".join(map(str, missing)))
    if not os.access(plan.run_script, os.X_OK):
        raise LaunchError(f"{plan.run_script} is not an executable file")
    if not args.skip_check:
        preflight(plan)
    gpus = resolve_gpus(args.gpus, os.environ)
    for warning in plan.warnings:
        _warn(warning)
    if plan.checkpoint is not None and not (plan.checkpoint / "model.safetensors").is_file():
        _warn(f"{plan.checkpoint} has no model.safetensors; the runs check the checkpoint and fail without it")

    containers = None if args.skip_check else running_containers()
    to_start, skipped, notes = split_done(plan.runs, args.force, containers)
    for note in notes:
        _warn(note)
    for sweep in plan.sweeps:
        count = sum(run.sweep is sweep for run in plan.runs)
        _say(f"{sweep.name}: {count} run(s)")
    _say(f"{len(to_start)} run(s) to start, {len(skipped)} skipped (finished earlier); output in {plan.output_root}")
    if not to_start:
        _say("Nothing to do; --force runs the finished runs again.")
        return 0
    jobs = "1 run" if args.jobs_per_gpu == 1 else f"{args.jobs_per_gpu} runs"
    _say(f"GPUs {' '.join(gpus)}, {jobs} per GPU at a time, image {plan.image}")
    for warning in free_memory_warnings(gpus, args.jobs_per_gpu):
        _warn(warning)

    scheduler = Scheduler(
        to_start,
        gpus,
        args.jobs_per_gpu,
        spawn=lambda run, gpu: RunProcess(run, gpu, plan),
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
    if (scheduler.finished or skipped) and plan.wandb:
        for line in export_hints(plan):
            _say(line)
    return code


def main(argv=None) -> int:
    if sys.version_info < (3, 8):
        _say("robotwin/scripts/launch.py needs Python 3.8 or newer", sys.stderr)
        return 2
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.list:
            return list_sweeps(_dedupe(args.method or []))
        if not args.method:
            parser.error("the following arguments are required: --method")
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
