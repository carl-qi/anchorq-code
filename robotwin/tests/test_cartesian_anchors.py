from __future__ import annotations

import numpy as np
import pytest

from robotwin_benchmark.cartesian_anchors import (
    CANDIDATE_COUNT,
    CANDIDATE_LABELS,
    CARTESIAN_REFERENCE_COUNT,
    DIRECTION_LABELS,
    ArmEndpointBatch,
    BimanualCartesianJointMapper,
    build_absolute_joint_reference_chunks,
    reference_row,
    split_reference_row,
)


def _endpoint_batch(
    current_joints: np.ndarray,
    *,
    scale: float,
    success: bool = True,
) -> ArmEndpointBatch:
    offsets = np.arange(1, 7, dtype=np.float32)[None, :, None] * scale
    joints = current_joints[:, None, :] + offsets
    shape = joints.shape[:2]
    return ArmEndpointBatch(
        joints=joints,
        success=np.full(shape, success, dtype=bool),
        position_error_m=np.full(shape, 0.001, dtype=np.float32),
        rotation_error=np.full(shape, 0.002, dtype=np.float32),
    )


class _FakeEndpointSolver:
    """Direction d (0..5) solves to ``current + (d + 1) * scale`` on every joint."""

    def __init__(self, *, scale: float, success: bool = True):
        self.scale = scale
        self.success = success
        self.calls: list[np.ndarray] = []

    def solve(
        self,
        current_joints: np.ndarray,
        *,
        translation_step_m: float,
    ) -> ArmEndpointBatch:
        assert translation_step_m == pytest.approx(0.02)
        self.calls.append(current_joints.copy())
        return _endpoint_batch(
            current_joints,
            scale=self.scale,
            success=self.success,
        )


def _current_state() -> np.ndarray:
    return np.asarray(
        [
            [
                0.0,
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                0.25,
                10.0,
                11.0,
                12.0,
                13.0,
                14.0,
                15.0,
                0.75,
            ]
        ],
        dtype=np.float32,
    )


def test_candidate_labels_are_base_then_the_6x6_direction_product():
    assert DIRECTION_LABELS == ("+x", "-x", "+y", "-y", "+z", "-z")
    assert CARTESIAN_REFERENCE_COUNT == 36
    assert CANDIDATE_COUNT == 37
    assert CANDIDATE_LABELS[0] == "base"
    assert CANDIDATE_LABELS[1:7] == (
        "L+x_R+x",
        "L+x_R-x",
        "L+x_R+y",
        "L+x_R-y",
        "L+x_R+z",
        "L+x_R-z",
    )
    assert CANDIDATE_LABELS[7] == "L-x_R+x"
    assert CANDIDATE_LABELS[-1] == "L-z_R-z"
    assert CANDIDATE_LABELS[1:] == tuple(
        f"L{left}_R{right}" for left in DIRECTION_LABELS for right in DIRECTION_LABELS
    )


def test_reference_rows_put_the_left_direction_slowest():
    for left in range(6):
        for right in range(6):
            row = reference_row(left, right)
            assert row == left * 6 + right
            assert split_reference_row(row) == (left, right)
            assert CANDIDATE_LABELS[row + 1] == (
                f"L{DIRECTION_LABELS[left]}_R{DIRECTION_LABELS[right]}"
            )
    with pytest.raises(ValueError, match="left_index"):
        reference_row(6, 0)
    with pytest.raises(ValueError, match="right_index"):
        reference_row(0, -1)
    with pytest.raises(ValueError, match="row must be"):
        split_reference_row(36)


def test_bimanual_mapper_builds_absolute_joint_product_chunks():
    current = _current_state()
    left_solver = _FakeEndpointSolver(scale=0.1)
    right_solver = _FakeEndpointSolver(scale=-0.2)
    mapper = BimanualCartesianJointMapper(
        left_solver=left_solver,
        right_solver=right_solver,
        translation_step_m=0.02,
    )

    result = mapper.map(current, action_horizon=4)

    # 12 IK solves (six directions per arm) become 36 two-arm reference chunks.
    assert result.actions.shape == (1, 36, 4, 14)
    assert result.ik_success.shape == (1, 12)
    assert result.position_error_m.shape == (1, 12)
    for left in range(6):
        for right in range(6):
            row = reference_row(left, right)
            # Linear ramp from the current joints to each arm's own endpoint.
            np.testing.assert_allclose(
                result.actions[0, row, 0, :6],
                current[0, :6] + 0.25 * (left + 1) * 0.1,
                rtol=1e-6,
            )
            np.testing.assert_allclose(
                result.actions[0, row, -1, :6],
                current[0, :6] + (left + 1) * 0.1,
                rtol=1e-6,
            )
            np.testing.assert_allclose(
                result.actions[0, row, -1, 7:13],
                current[0, 7:13] - (right + 1) * 0.2,
                rtol=1e-6,
            )
    # Both grippers hold their current absolute values in every chunk.
    np.testing.assert_array_equal(result.actions[..., 6], 0.25)
    np.testing.assert_array_equal(result.actions[..., 13], 0.75)
    assert result.diagnostics()["ik_success_rate"] == pytest.approx(1.0)
    assert result.diagnostics()["ik_queries"] == 12
    np.testing.assert_array_equal(left_solver.calls[0], current[:, :6])
    np.testing.assert_array_equal(right_solver.calls[0], current[:, 7:13])


def test_row_diagnostics_require_both_arms_to_solve():
    mapper = BimanualCartesianJointMapper(
        left_solver=_FakeEndpointSolver(scale=0.1),
        right_solver=_FakeEndpointSolver(scale=-0.2, success=False),
        translation_step_m=0.02,
    )

    result = mapper.map(_current_state(), action_horizon=4)
    diagnostics = result.row_diagnostics(0, reference_row(5, 5))

    assert diagnostics["ik_success_left"] is True
    assert diagnostics["ik_success_right"] is False
    assert diagnostics["ik_success"] is False
    assert diagnostics["ik_position_error_m"] == pytest.approx(0.001)
    assert result.diagnostics()["ik_failures"] == 6


def test_absolute_joint_references_interpolate_each_endpoint():
    current = np.zeros((2, 14), dtype=np.float32)
    left = np.ones((2, 6, 6), dtype=np.float32)
    right = np.full((2, 6, 6), 2.0, dtype=np.float32)

    references = build_absolute_joint_reference_chunks(
        current_actions=current,
        left_joint_endpoints=left,
        right_joint_endpoints=right,
        action_horizon=2,
    )

    assert references.shape == (2, 36, 2, 14)
    np.testing.assert_allclose(references[:, :, 0, :6], 0.5)
    np.testing.assert_allclose(references[:, :, 1, :6], 1.0)
    np.testing.assert_allclose(references[:, :, 0, 7:13], 1.0)
    np.testing.assert_allclose(references[:, :, 1, 7:13], 2.0)


def test_absolute_joint_references_validate_endpoint_shape():
    with pytest.raises(ValueError, match="left endpoints"):
        build_absolute_joint_reference_chunks(
            current_actions=np.zeros((1, 14), dtype=np.float32),
            left_joint_endpoints=np.zeros((1, 5, 6), dtype=np.float32),
            right_joint_endpoints=np.zeros((1, 6, 6), dtype=np.float32),
            action_horizon=5,
        )
