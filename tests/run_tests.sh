#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Test runner for AnchorQ-Learning
#
# Usage:
#   ./tests/run_tests.sh              # run all tests
#   ./tests/run_tests.sh unit         # unit tests only (everything not marked `integration`)
#   ./tests/run_tests.sh integration  # integration tests only (marked `integration`; slow)
#   ./tests/run_tests.sh fast         # unit tests, fail-fast
#
# Arguments after the mode are passed through to pytest, e.g.
#   ./tests/run_tests.sh unit -k candidate_q
#
# The interpreter is taken from $PYTHON (default: `python` on PATH), e.g.
#   PYTHON=.venv/bin/python ./tests/run_tests.sh unit
# The unit tests need only the CPU packages (torch, numpy, gymnasium, ...); they
# do not load pi0.5, LIBERO or a GPU.
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python}"

case "${1:-all}" in
  unit)
    "$PYTHON" -m pytest tests/ -m "not integration" "${@:2}"
    ;;
  integration)
    "$PYTHON" -m pytest tests/ -m integration "${@:2}"
    ;;
  fast)
    "$PYTHON" -m pytest tests/ -m "not integration" -x "${@:2}"
    ;;
  all)
    "$PYTHON" -m pytest tests/ "${@:2}"
    ;;
  *)
    echo "Usage: $0 {all|unit|integration|fast} [pytest args...]"
    exit 1
    ;;
esac
