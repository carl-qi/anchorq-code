"""CuRobo endpoint IK for RoboTwin Cartesian FRS anchors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .cartesian_anchors import (
    ARM_JOINT_DIM,
    CARTESIAN_DIRECTIONS,
    ArmEndpointBatch,
    BimanualCartesianJointMapper,
)
from .env_adapter import load_setup_kwargs


class CuroboKinematicsError(RuntimeError):
    """Raised when the pinned RoboTwin/CuRobo kinematics contract drifts."""


def _quaternion_wxyz_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    value = np.asarray(quaternion, dtype=np.float64).reshape(-1)
    if value.shape != (4,) or not np.isfinite(value).all():
        raise CuroboKinematicsError(
            f"Robot base quaternion must have shape (4,), got {value.shape}"
        )
    norm = float(np.linalg.norm(value))
    if norm <= 0.0:
        raise CuroboKinematicsError("Robot base quaternion has zero norm")
    w, x, y, z = value / norm
    return np.asarray(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float32,
    )


def _base_quaternion(embodiment: dict[str, Any], *, arm_index: int) -> np.ndarray:
    poses = embodiment.get("robot_pose")
    if not isinstance(poses, list) or not poses:
        raise CuroboKinematicsError("Embodiment config is missing robot_pose")
    pose_index = 0 if len(poses) == 1 else arm_index
    try:
        pose = np.asarray(poses[pose_index], dtype=np.float32).reshape(-1)
    except (IndexError, TypeError, ValueError) as exc:
        raise CuroboKinematicsError("Invalid embodiment robot_pose") from exc
    if pose.shape != (7,):
        raise CuroboKinematicsError(
            f"Embodiment robot_pose must have seven values, got {pose.shape}"
        )
    return pose[3:]


def _resolve_curobo_config(
    robot_root: str | Path,
    *,
    arm: str,
    dual_arm_embodied: bool,
) -> Path:
    root = Path(robot_root).resolve()
    candidates = (
        [root / f"curobo_{arm}.yml", root / "curobo.yml"]
        if dual_arm_embodied
        else [root / "curobo.yml", root / f"curobo_{arm}.yml"]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise CuroboKinematicsError(
        f"No CuRobo configuration for {arm} arm under {root}"
    )


class CuroboArmCardinalIK:
    """Solve six nearby Cartesian endpoints in one fixed-size GPU batch."""

    def __init__(
        self,
        *,
        robot_config_path: str | Path,
        base_quaternion_wxyz: np.ndarray,
        device: str,
        max_num_envs: int,
        num_seeds: int,
        position_threshold_m: float,
        rotation_threshold: float,
    ):
        if max_num_envs <= 0:
            raise ValueError("max_num_envs must be positive")
        if num_seeds <= 0:
            raise ValueError("num_seeds must be positive")
        try:
            import torch
            from curobo.types.base import TensorDeviceType
            from curobo.types.math import Pose
            from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
        except ImportError as exc:
            raise CuroboKinematicsError(
                "CuRobo is unavailable. Use the pinned RoboTwin benchmark runtime."
            ) from exc

        self._torch = torch
        self._pose_type = Pose
        self.device = torch.device(device)
        self.max_num_envs = int(max_num_envs)
        self.num_seeds = int(num_seeds)
        self.cardinal_count = len(CARTESIAN_DIRECTIONS)
        self.fixed_batch_size = self.max_num_envs * self.cardinal_count

        tensor_args = TensorDeviceType(device=self.device)
        config = IKSolverConfig.load_from_robot_config(
            str(Path(robot_config_path).resolve()),
            None,
            tensor_args=tensor_args,
            num_seeds=self.num_seeds,
            position_threshold=float(position_threshold_m),
            rotation_threshold=float(rotation_threshold),
            use_cuda_graph=True,
            self_collision_check=True,
            self_collision_opt=True,
            regularization=True,
            use_fixed_samples=True,
        )
        self.solver = IKSolver(config)
        if len(self.solver.joint_names) != ARM_JOINT_DIM:
            raise CuroboKinematicsError(
                "RoboTwin CuRobo arm must expose six active joints, got "
                f"{self.solver.joint_names}"
            )

        world_to_base_rotation = _quaternion_wxyz_to_matrix(base_quaternion_wxyz)
        # Kept so ``forward_kinematics`` can push a base-frame EE position back
        # into world axes: base = world @ R, therefore world = base @ R.T.
        self._world_to_base_rotation = np.ascontiguousarray(
            world_to_base_rotation,
            dtype=np.float32,
        )
        world_directions = np.stack(
            [direction for _, direction in CARTESIAN_DIRECTIONS]
        )
        base_directions = world_directions @ world_to_base_rotation
        repeated_directions = np.tile(base_directions, (self.max_num_envs, 1))
        self._base_directions = torch.as_tensor(
            repeated_directions,
            device=self.device,
            dtype=tensor_args.dtype,
        )

    def _pad_current_joints(self, current_joints: np.ndarray) -> np.ndarray:
        current = np.asarray(current_joints, dtype=np.float32)
        if current.ndim != 2 or current.shape[1] != ARM_JOINT_DIM:
            raise ValueError(
                "current_joints must have shape "
                f"(N, {ARM_JOINT_DIM}), got {current.shape}"
            )
        if current.shape[0] <= 0 or current.shape[0] > self.max_num_envs:
            raise ValueError(
                f"IK batch has {current.shape[0]} lanes; expected 1..{self.max_num_envs}"
            )
        if not np.isfinite(current).all():
            raise ValueError("current_joints contain non-finite values")
        if current.shape[0] == self.max_num_envs:
            return np.ascontiguousarray(current)
        padding = np.repeat(
            current[-1:],
            self.max_num_envs - current.shape[0],
            axis=0,
        )
        return np.ascontiguousarray(np.concatenate([current, padding], axis=0))

    def forward_kinematics(self, joints: np.ndarray) -> np.ndarray:
        """World-frame EE positions for ``(N, 6)`` arm joint configurations.

        Diagnostic helper: comparing the Cartesian direction an anchor *asked*
        for with the EE displacement the arm *actually* produced separates an
        IK/frame problem from a steering problem. Not used by training, which
        only ever needs ``solve``.
        """
        current = np.asarray(joints, dtype=np.float32)
        if current.ndim == 1:
            current = current[None, :]
        if current.ndim != 2 or current.shape[1] != ARM_JOINT_DIM:
            raise ValueError(
                f"joints must have shape (N, {ARM_JOINT_DIM}), got {current.shape}"
            )
        if not np.isfinite(current).all():
            raise ValueError("joints contain non-finite values")
        torch = self._torch
        with torch.inference_mode():
            state = self.solver.fk(
                torch.as_tensor(current, device=self.device, dtype=torch.float32)
            )
            base_positions = state.ee_position.detach().cpu().float().numpy()
        # base = world @ R  =>  world = base @ R.T
        return np.ascontiguousarray(
            base_positions @ self._world_to_base_rotation.T,
            dtype=np.float32,
        )

    @staticmethod
    def _first_solution(value, *, batch_size: int, name: str):
        if value.ndim == 1:
            value = value[:, None]
        if value.shape[0] != batch_size:
            raise CuroboKinematicsError(
                f"CuRobo {name} has batch {value.shape[0]}, expected {batch_size}"
            )
        if value.ndim >= 2 and value.shape[1] == 1:
            value = value[:, 0]
        return value

    def solve(
        self,
        current_joints: np.ndarray,
        *,
        translation_step_m: float,
    ) -> ArmEndpointBatch:
        current = np.asarray(current_joints, dtype=np.float32)
        requested_lanes = current.shape[0]
        padded = self._pad_current_joints(current)
        torch = self._torch

        lane_joints = torch.as_tensor(
            padded,
            device=self.device,
            dtype=torch.float32,
        )
        cardinal_joints = (
            lane_joints[:, None, :]
            .expand(self.max_num_envs, self.cardinal_count, ARM_JOINT_DIM)
            .reshape(self.fixed_batch_size, ARM_JOINT_DIM)
            .contiguous()
        )
        kinematic_state = self.solver.fk(cardinal_joints)
        goal_pose = self._pose_type(
            position=kinematic_state.ee_position
            + self._base_directions * float(translation_step_m),
            quaternion=kinematic_state.ee_quaternion,
        )
        result = self.solver.solve_batch(
            goal_pose,
            retract_config=cardinal_joints,
            # Pinned CuRobo expects (batch, provided_seeds, dof).
            seed_config=cardinal_joints.unsqueeze(1),
            return_seeds=1,
            num_seeds=self.num_seeds,
            use_nn_seed=False,
        )

        solution = self._first_solution(
            result.solution,
            batch_size=self.fixed_batch_size,
            name="solution",
        )
        success = self._first_solution(
            result.success,
            batch_size=self.fixed_batch_size,
            name="success",
        ).bool()
        position_error = self._first_solution(
            result.position_error,
            batch_size=self.fixed_batch_size,
            name="position_error",
        )
        rotation_error = self._first_solution(
            result.rotation_error,
            batch_size=self.fixed_batch_size,
            name="rotation_error",
        )

        if solution.ndim != 2 or solution.shape[1] != ARM_JOINT_DIM:
            raise CuroboKinematicsError(
                "CuRobo solution must have shape "
                f"({self.fixed_batch_size}, {ARM_JOINT_DIM}), got {tuple(solution.shape)}"
            )
        finite_solution = torch.isfinite(solution).all(dim=1)
        success = success.reshape(-1) & finite_solution
        solution = torch.where(success[:, None], solution, cardinal_joints)

        lane_slice = requested_lanes * self.cardinal_count
        endpoint_array = (
            solution[:lane_slice]
            .reshape(requested_lanes, self.cardinal_count, ARM_JOINT_DIM)
            .detach()
            .cpu()
            .float()
            .numpy()
        )
        success_array = (
            success[:lane_slice]
            .reshape(requested_lanes, self.cardinal_count)
            .detach()
            .cpu()
            .numpy()
        )
        position_error_array = (
            position_error[:lane_slice]
            .reshape(requested_lanes, self.cardinal_count)
            .detach()
            .cpu()
            .float()
            .numpy()
        )
        rotation_error_array = (
            rotation_error[:lane_slice]
            .reshape(requested_lanes, self.cardinal_count)
            .detach()
            .cpu()
            .float()
            .numpy()
        )
        return ArmEndpointBatch(
            joints=np.ascontiguousarray(endpoint_array, dtype=np.float32),
            success=np.ascontiguousarray(success_array, dtype=bool),
            position_error_m=np.ascontiguousarray(
                position_error_array,
                dtype=np.float32,
            ),
            rotation_error=np.ascontiguousarray(
                rotation_error_array,
                dtype=np.float32,
            ),
        )


def create_bimanual_cartesian_joint_mapper(
    *,
    robotwin_root: str | Path,
    task_name: str,
    task_config: str,
    device: str,
    max_num_envs: int,
    translation_step_m: float,
    num_seeds: int,
    position_threshold_m: float,
    rotation_threshold: float,
) -> BimanualCartesianJointMapper:
    """Build one fixed-capacity CuRobo IK solver per arm."""
    setup = load_setup_kwargs(robotwin_root, task_name, task_config)
    dual_arm = bool(setup["dual_arm_embodied"])
    left_config = _resolve_curobo_config(
        setup["left_robot_file"],
        arm="left",
        dual_arm_embodied=dual_arm,
    )
    right_config = _resolve_curobo_config(
        setup["right_robot_file"],
        arm="right",
        dual_arm_embodied=dual_arm,
    )
    left_solver = CuroboArmCardinalIK(
        robot_config_path=left_config,
        base_quaternion_wxyz=_base_quaternion(
            setup["left_embodiment_config"],
            arm_index=0,
        ),
        device=device,
        max_num_envs=max_num_envs,
        num_seeds=num_seeds,
        position_threshold_m=position_threshold_m,
        rotation_threshold=rotation_threshold,
    )
    right_solver = CuroboArmCardinalIK(
        robot_config_path=right_config,
        base_quaternion_wxyz=_base_quaternion(
            setup["right_embodiment_config"],
            arm_index=1,
        ),
        device=device,
        max_num_envs=max_num_envs,
        num_seeds=num_seeds,
        position_threshold_m=position_threshold_m,
        rotation_threshold=rotation_threshold,
    )
    return BimanualCartesianJointMapper(
        left_solver=left_solver,
        right_solver=right_solver,
        translation_step_m=translation_step_m,
    )
