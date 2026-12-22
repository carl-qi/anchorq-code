"""Import smoke test.

Every ``anchorq`` module and every entry script under ``scripts/`` must import on
a CPU-only machine without any package listed in ``FORBIDDEN``. Each group is
imported in a fresh interpreter in which

* the ``FORBIDDEN`` packages are blocked (``sys.modules[name] = None`` makes any
  ``import name`` raise ``ImportError``),
* CUDA is hidden and JAX is pinned to its CPU backend, and
* LIBERO's first-import prompt is answered automatically, with its
  ``config.yaml`` written to a temporary directory.

A module fails if it imports a blocked package, imports an ``anchorq`` module or
name that does not exist, or raises anything else at import time. It is skipped
only when the simulator or pi0.5 stack is not installed in the test
environment (for example when ``./LIBERO`` is not on ``PYTHONPATH``).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"

# Packages the AnchorQ / DSRL code must not depend on.
FORBIDDEN = (
    "accelerate",
    "aiohttp",
    "anthropic",
    "decord",
    "grpc",
    "metaworld",
    "peft",
    "robometer",
    "robometer_policy_learning",
    "sentence_transformers",
    "tensorflow",
    "trl",
    "unsloth",
    "xformers",
)

# Runtime dependencies that need extra setup (the LIBERO submodule on PYTHONPATH,
# the vendored openpi packages, the JAX stack). If one of them is missing, the
# modules that need it are skipped instead of failed.
OPTIONAL_RUNTIME = ("bddl", "flax", "jax", "jaxlib", "libero", "mujoco", "openpi", "openpi_client", "robosuite")

ENTRY_SCRIPTS = ("eval_frs_candidate_q", "eval_pi0_libero", "frs_libero_mwe", "train", "train_dsrl")


def _package_modules():
    names = set()
    for path in (REPO_ROOT / "anchorq").rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        parts = path.relative_to(REPO_ROOT).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        names.add(".".join(parts))
    return sorted(names)


PACKAGE_MODULES = _package_modules()

_RESULT_MARKER = "@@IMPORT_RESULTS@@"

_CHILD_SOURCE = r"""
import builtins, importlib, json, sys, traceback

forbidden, names, extra_path, marker = json.loads(sys.argv[1])
for name in forbidden:
    sys.modules[name] = None
if extra_path:
    sys.path.insert(0, extra_path)
# The first ``import libero.libero`` asks whether to use a custom dataset folder
# before it writes config.yaml. Answer "n" so the import never waits on stdin.
builtins.input = lambda *args, **kwargs: "n"

results = {}
for name in names:
    try:
        importlib.import_module(name)
        results[name] = {"ok": True}
    except BaseException as exc:
        results[name] = {
            "ok": False,
            "type": type(exc).__name__,
            "missing": exc.name if isinstance(exc, ImportError) else None,
            "message": str(exc),
            "traceback": traceback.format_exc(limit=8),
        }
print(marker + json.dumps(results), flush=True)
"""


def _import_in_fresh_interpreter(names, extra_path, env):
    payload = json.dumps([list(FORBIDDEN), list(names), extra_path, _RESULT_MARKER])
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD_SOURCE, payload],
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=900,
    )
    for line in proc.stdout.splitlines():
        if line.startswith(_RESULT_MARKER):
            return json.loads(line[len(_RESULT_MARKER):])
    raise AssertionError(
        f"import subprocess exited with code {proc.returncode} without reporting results.\n"
        f"stdout (tail):\n{proc.stdout[-3000:]}\nstderr (tail):\n{proc.stderr[-3000:]}"
    )


@pytest.fixture(scope="module")
def import_results(tmp_path_factory):
    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES="",
        JAX_PLATFORMS="cpu",
        LIBERO_CONFIG_PATH=str(tmp_path_factory.mktemp("libero_config")),
        PYTHONDONTWRITEBYTECODE="1",
        WANDB_MODE="disabled",
    )
    return {
        "package": _import_in_fresh_interpreter(PACKAGE_MODULES, None, env),
        "scripts": _import_in_fresh_interpreter(ENTRY_SCRIPTS, str(SCRIPTS_DIR), env),
    }


def _check(name, result):
    if result["ok"]:
        return
    missing = result["missing"] or ""
    top_level = missing.split(".")[0]
    detail = f"{name}: {result['type']}: {result['message']}\n{result['traceback']}"
    if top_level in FORBIDDEN:
        pytest.fail(f"imports {missing!r}, which is in FORBIDDEN.\n{detail}")
    # Skip only when the whole package is absent; a missing submodule of an
    # installed package is a real error.
    if result["type"] == "ModuleNotFoundError" and missing in OPTIONAL_RUNTIME:
        pytest.skip(f"{name} needs {missing!r}, which is not installed here")
    pytest.fail(detail)


def test_package_modules_discovered():
    assert "anchorq.algorithms.frs_candidate_q.modeling_frs_candidate_q" in PACKAGE_MODULES
    assert "anchorq.algorithms.sac.modeling_sac" in PACKAGE_MODULES
    assert "anchorq.runners.serial_runner" in PACKAGE_MODULES


@pytest.mark.parametrize("name", PACKAGE_MODULES)
def test_package_module_imports(import_results, name):
    _check(name, import_results["package"][name])


@pytest.mark.parametrize("name", ENTRY_SCRIPTS)
def test_entry_script_imports(import_results, name):
    _check(f"scripts/{name}.py", import_results["scripts"][name])
