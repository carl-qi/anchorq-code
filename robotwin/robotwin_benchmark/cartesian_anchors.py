"""Bimanual Cartesian anchors represented as absolute RoboTwin joint actions."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .types import ACTION_DIM

ARM_JOINT_DIM = 6
LEFT_JOINT_SLICE = slice(0, 6)
LEFT_GRIPPER_INDEX = 6
RIGHT_JOINT_SLICE = slice(7, 13)
RIGHT_GRIPPER_INDEX = 13

CARTESIAN_DIRECTIONS = (
    ("+x", np.asarray([1.0, 0.0, 0.0], dtype=np.float32)),
    ("-x", np.asarray([-1.0, 0.0, 0.0], dtype=np.float32)),
    ("+y", np.asarray([0.0, 1.0, 0.0], dtype=np.float32)),
    ("-y", np.asarray([0.0, -1.0, 0.0], dtype=np.float32)),
    ("+z", np.asarray([0.0, 0.0, 1.0], dtype=np.float32)),
    ("-z", np.asarray([0.0, 0.0, -1.0], dtype=np.float32)),
)
DIRECTION_LABELS = tuple(label for label, _ in CARTESIAN_DIRECTIONS)
DIRECTIONS_PER_ARM = len(CARTESIAN_DIRECTIONS)

# The FULL 6x6 product: every anchor commands BOTH arms at once.
#
# A one-arm-at-a-time set (move one arm, pin the other at its current qpos) is an
# off-distribution request: base pi0.5 moves both arms in essentially every
# RoboTwin chunk, so "hold this arm perfectly still" is itself hard to reverse
# through the flow. Row index is ``left_index * 6 + right_index`` (left varies
# slowest); with the base candidate this gives the 37 AnchorQ anchors.
CARTESIAN_REFERENCE_LABELS = tuple(
    f"L{left}_R{right}" for left in DIRECTION_LABELS for right in DIRECTION_LABELS
)
CANDIDATE_LABELS = ("base", *CARTESIAN_REFERENCE_LABELS)
CARTESIAN_REFERENCE_COUNT = len(CARTESIAN_REFERENCE_LABELS)
CANDIDATE_COUNT = len(CANDIDATE_LABELS)


def reference_row(left_index: int, right_index: int) -> int:
    """Row in the 36-reference block for a (left, right) direction pair."""
    if not 0 <= left_index < DIRECTIONS_PER_ARM:
        raise ValueError(f"left_index must be in [0, {DIRECTIONS_PER_ARM})")
    if not 0 <= right_index < DIRECTIONS_PER_ARM:
        raise ValueError(f"right_index must be in [0, {DIRECTIONS_PER_ARM})")
    return left_index * DIRECTIONS_PER_ARM + right_index


def split_reference_row(row: int) -> tuple[int, int]:
    """Inverse of :func:`reference_row`."""
    if not 0 <= row < CARTESIAN_REFERENCE_COUNT:
        raise ValueError(f"row must be in [0, {CARTESIAN_REFERENCE_COUNT})")
    return divmod(row, DIRECTIONS_PER_ARM)


@dataclass(frozen=True)
class ArmEndpointBatch:
    """IK endpoints for the six cardinal directions of one arm."""

    joints: np.ndarray
    success: np.ndarray
    position_error_m: np.ndarray
    rotation_error: np.ndarray


class CardinalEndpointSolver(Protocol):
    """Runtime-specific Cartesian endpoint IK interface."""

    def solve(
        self,
        current_joints: np.ndarray,
        *,
        translation_step_m: float,
    ) -> ArmEndpointBatch: ...


@dataclass(frozen=True)
class CartesianJointReferenceBatch:
    """Absolute 14-D action chunks for the 36 reference anchors, with IK diagnostics."""

    actions: np.ndarray
    ik_success: np.ndarray
    position_error_m: np.ndarray
    rotation_error: np.ndarray
    ik_seconds: float

    def row_diagnostics(self, batch_index: int, row: int) -> dict[str, float | bool]:
        """IK status for one 6x6 reference row.

        ``actions`` has 36 rows but ``ik_success``/``*_error`` have 12 -- IK is
        still solved once per (arm, direction), and the 36 rows are interpolated
        combinations of those solves. So a row must be looked up via its TWO
        query indices (left ``li``, right ``6 + ri``), never by the row number:
        indexing a 12-wide array with a row up to 35 is an IndexError.

        A row counts as successful only if BOTH arms solved; the reported errors
        are the worse of the two, since the chunk is only as good as its weaker arm.
        """
        left_index, right_index = split_reference_row(row)
        right_query = DIRECTIONS_PER_ARM + right_index
        return {
            "ik_success": bool(
                self.ik_success[batch_index, left_index]
                and self.ik_success[batch_index, right_query]
            ),
            "ik_success_left": bool(self.ik_success[batch_index, left_index]),
            "ik_success_right": bool(self.ik_success[batch_index, right_query]),
            "ik_position_error_m": float(
                max(
                    self.position_error_m[batch_index, left_index],
                    self.position_error_m[batch_index, right_query],
                )
            ),
            "ik_rotation_error": float(
                max(
                    self.rotation_error[batch_index, left_index],
                    self.rotation_error[batch_index, right_query],
                )
            ),
        }

    def diagnostics(self) -> dict[str, float | int]:
        query_count = int(self.ik_success.size)
        success_count = int(np.count_nonzero(self.ik_success))

        def finite_mean(values: np.ndarray) -> float:
            finite = np.asarray(values)[np.isfinite(values)]
            return float(np.mean(finite)) if finite.size else 0.0

        return {
            "ik_queries": query_count,
            "ik_successes": success_count,
            "ik_failures": query_count - success_count,
            "ik_success_rate": success_count / query_count if query_count else 0.0,
            "ik_position_error_m_mean": finite_mean(self.position_error_m),
            "ik_rotation_error_mean": finite_mean(self.rotation_error),
            "ik_seconds": float(self.ik_seconds),
        }


def _validate_joint_endpoints(
    endpoints: np.ndarray,
    *,
    batch_size: int,
    name: str,
) -> np.ndarray:
    array = np.asarray(endpoints, dtype=np.float32)
    expected = (batch_size, len(CARTESIAN_DIRECTIONS), ARM_JOINT_DIM)
    if array.shape != expected:
        raise ValueError(f"{name} endpoints must have shape {expected}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} endpoints contain non-finite values")
    return array


def build_absolute_joint_reference_chunks(
    *,
    current_actions: np.ndarray,
    left_joint_endpoints: np.ndarray,
    right_joint_endpoints: np.ndarray,
    action_horizon: int,
) -> np.ndarray:
    """Interpolate Cartesian IK endpoints into absolute 14-D qpos chunks.

    Returns the full 6x6 product: reference row ``left_index * 6 + right_index``
    moves BOTH arms, each from its current six-joint state to its own solved
    endpoint, linearly over the chunk. Both grippers hold their current absolute
    values (the gripper has no Cartesian direction to steer). RoboTwin's ALOHA
    action has no mobile-base dimensions.

    IK cost is unchanged by the product: the solvers still return six endpoints
    per arm, and the 36 combinations are formed here by interpolation alone.
    """
    if isinstance(action_horizon, bool) or not isinstance(action_horizon, int):
        raise ValueError("action_horizon must be a positive integer")
    if action_horizon <= 0:
        raise ValueError("action_horizon must be a positive integer")

    current = np.asarray(current_actions, dtype=np.float32)
    if current.ndim != 2 or current.shape[1] != ACTION_DIM:
        raise ValueError(
            f"current_actions must have shape (N, {ACTION_DIM}), got {current.shape}"
        )
    if not np.isfinite(current).all():
        raise ValueError("current_actions contain non-finite values")

    batch_size = current.shape[0]
    if batch_size <= 0:
        raise ValueError("current_actions must contain at least one state")
    left_endpoints = _validate_joint_endpoints(
        left_joint_endpoints,
        batch_size=batch_size,
        name="left",
    )
    right_endpoints = _validate_joint_endpoints(
        right_joint_endpoints,
        batch_size=batch_size,
        name="right",
    )

    references = np.broadcast_to(
        current[:, None, None, :],
        (
            batch_size,
            CARTESIAN_REFERENCE_COUNT,
            action_horizon,
            ACTION_DIM,
        ),
    ).copy()
    interpolation = np.linspace(
        1.0 / action_horizon,
        1.0,
        action_horizon,
        dtype=np.float32,
    )[None, None, :, None]

    # Per-arm ramps, one per cardinal direction: (batch, 6, horizon, 6).
    left_current = current[:, None, LEFT_JOINT_SLICE]
    left_ramp = (
        left_current[:, :, None, :]
        + (left_endpoints - left_current)[:, :, None, :] * interpolation
    )
    right_current = current[:, None, RIGHT_JOINT_SLICE]
    right_ramp = (
        right_current[:, :, None, :]
        + (right_endpoints - right_current)[:, :, None, :] * interpolation
    )

    # Product over the direction axis. Row = left*6 + right, so the LEFT index
    # varies slowest: repeat each left ramp six times, tile the right ramps six
    # times. This ordering is what ``reference_row`` / ``split_reference_row``
    # and CARTESIAN_REFERENCE_LABELS assume.
    references[:, :, :, LEFT_JOINT_SLICE] = np.repeat(
        left_ramp, DIRECTIONS_PER_ARM, axis=1
    )
    references[:, :, :, RIGHT_JOINT_SLICE] = np.tile(
        right_ramp, (1, DIRECTIONS_PER_ARM, 1, 1)
    )

    return np.ascontiguousarray(references, dtype=np.float32)


class BimanualCartesianJointMapper:
    """Map 12 Cartesian IK endpoints to the 36-row absolute-qpos anchor product.

    Twelve solves (six directions x two arms) become 36 reference chunks by
    interpolation, so ``actions`` is 36 wide while ``ik_success``/``*_error``
    stay 12 wide. Use ``CartesianJointReferenceBatch.row_diagnostics`` to go
    from a row to its two IK queries.
    """

    def __init__(
        self,
        *,
        left_solver: CardinalEndpointSolver,
        right_solver: CardinalEndpointSolver,
        translation_step_m: float,
    ):
        if not np.isfinite(translation_step_m) or translation_step_m <= 0.0:
            raise ValueError("translation_step_m must be finite and positive")
        self.left_solver = left_solver
        self.right_solver = right_solver
        self.translation_step_m = float(translation_step_m)

    def map(
        self,
        current_actions: np.ndarray,
        *,
        action_horizon: int,
    ) -> CartesianJointReferenceBatch:
        current = np.asarray(current_actions, dtype=np.float32)
        if current.ndim != 2 or current.shape[1] != ACTION_DIM:
            raise ValueError(
                f"current_actions must have shape (N, {ACTION_DIM}), got {current.shape}"
            )

        started = time.perf_counter()
        left = self.left_solver.solve(
            current[:, LEFT_JOINT_SLICE],
            translation_step_m=self.translation_step_m,
        )
        right = self.right_solver.solve(
            current[:, RIGHT_JOINT_SLICE],
            translation_step_m=self.translation_step_m,
        )
        ik_seconds = time.perf_counter() - started

        actions = build_absolute_joint_reference_chunks(
            current_actions=current,
            left_joint_endpoints=left.joints,
            right_joint_endpoints=right.joints,
            action_horizon=action_horizon,
        )
        return CartesianJointReferenceBatch(
            actions=actions,
            ik_success=np.ascontiguousarray(
                np.concatenate([left.success, right.success], axis=1),
                dtype=bool,
            ),
            position_error_m=np.ascontiguousarray(
                np.concatenate(
                    [left.position_error_m, right.position_error_m],
                    axis=1,
                ),
                dtype=np.float32,
            ),
            rotation_error=np.ascontiguousarray(
                np.concatenate([left.rotation_error, right.rotation_error], axis=1),
                dtype=np.float32,
            ),
            ik_seconds=ik_seconds,
        )
