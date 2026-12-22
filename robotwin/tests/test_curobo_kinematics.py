from __future__ import annotations

import numpy as np

from robotwin_benchmark.curobo_kinematics import _quaternion_wxyz_to_matrix


def test_world_direction_rotates_into_robot_base_frame():
    half_sqrt_two = np.sqrt(0.5)
    base_to_world = _quaternion_wxyz_to_matrix(
        np.asarray([half_sqrt_two, 0.0, 0.0, half_sqrt_two])
    )

    world_positive_x_in_base = np.asarray([1.0, 0.0, 0.0]) @ base_to_world

    np.testing.assert_allclose(
        world_positive_x_in_base,
        np.asarray([0.0, -1.0, 0.0]),
        atol=1e-6,
    )
