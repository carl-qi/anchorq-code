#!/usr/bin/env python3
"""Apply the runtime's source patches, failing on source drift.

Four patches, each applied exactly once (a second run reports "already applied"):

* SAPIEN's URDF loader: read URDF/SRDF files as UTF-8 and find the ``.srdf``
  next to a URDF (RoboTwin's required SAPIEN patch);
* mplib's screw planner: drop the collision clause from the stop condition
  (RoboTwin's required mplib patch);
* RoboTwin ``envs/place_fan.py``: build its reward with ``Reward.build_top``;
* LeRobot ``envs/robotwin.py``: honor ``ROBOTWIN_DISABLE_LEROBOT_AUTO_RESET``
  (no hidden reset inside ``step`` after an episode ends) and
  ``ROBOTWIN_RESPECT_NATIVE_STEP_LIMIT`` (end the episode at RoboTwin's own
  step limit). ``robotwin_benchmark.env_adapter`` sets both.

The Dockerfile runs it after installing the pinned sources. A setup without
Docker must run it too, or rollouts silently differ.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path


def package_root(name: str) -> Path:
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        raise RuntimeError(f"Cannot locate installed package {name}")
    return Path(spec.origin).resolve().parent


def replace_once(source: str, old: str, new: str, label: str) -> tuple[str, str]:
    if old in source:
        if source.count(old) != 1:
            raise RuntimeError(f"{label}: expected one source occurrence")
        return source.replace(old, new, 1), "applied"
    if new in source:
        return source, "already applied"
    raise RuntimeError(f"{label}: pinned source pattern drifted")


def patch_sapien() -> None:
    path = package_root("sapien") / "wrapper" / "urdf_loader.py"
    source = path.read_text(encoding="utf-8")
    source, encoding_status = replace_once(
        source,
        'with open(urdf_file, "r") as f:',
        'with open(urdf_file, "r", encoding="utf-8") as f:',
        "SAPIEN URDF encoding",
    )
    source, extension_status = replace_once(
        source,
        'srdf_file = urdf_file[:-4] + "srdf"',
        'srdf_file = urdf_file[:-4] + ".srdf"',
        "SAPIEN SRDF extension",
    )
    source, srdf_encoding_status = replace_once(
        source,
        'with open(srdf_file, "r") as f:',
        'with open(srdf_file, "r", encoding="utf-8") as f:',
        "SAPIEN SRDF encoding",
    )
    path.write_text(source, encoding="utf-8")
    print(
        f"{path}: URDF encoding {encoding_status}, SRDF extension "
        f"{extension_status}, SRDF encoding {srdf_encoding_status}"
    )


def patch_mplib() -> None:
    path = package_root("mplib") / "planner.py"
    source = path.read_text(encoding="utf-8")
    source, status = replace_once(
        source,
        "if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:",
        "if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:",
        "mplib screw planner collision clause",
    )
    path.write_text(source, encoding="utf-8")
    print(f"{path}: collision clause {status}")


def patch_robotwin_place_fan() -> None:
    path = Path(os.environ.get("ROBOTWIN_ROOT", "/opt/robotwin")) / "envs" / "place_fan.py"
    source = path.read_text(encoding="utf-8")
    old = """        self.reward = Reward(
            subtasks=[
                Pick(base=self, max_reward=4, entity=self.fan, dist=0.19),
                Place(base=self, max_reward=4, entity=self.fan, target=place_target_pose),
                Success(base=None)
            ],
            transition_rewards=[
                1, 3
            ]
        )"""
    new = """        self.reward = Reward.build_top({
            "type": "Serial",
            "subtasks": [
                Pick(base=self, max_reward=4, entity=self.fan, dist=0.19),
                Place(base=self, max_reward=4, entity=self.fan, target=place_target_pose),
                Success(base=None)
            ],
            "transition_rewards": [
                1, 3
            ],
        })"""
    source, status = replace_once(
        source,
        old,
        new,
        "RoboTwin place_fan reward builder",
    )
    path.write_text(source, encoding="utf-8")
    print(f"{path}: reward builder {status}")


def patch_lerobot_robotwin_terminal_behavior() -> None:
    path = package_root("lerobot") / "envs" / "robotwin.py"
    source = path.read_text(encoding="utf-8")
    old = """            self.reset()

        return obs, reward, terminated, truncated, info"""
    new = """            if not _env_flag("ROBOTWIN_DISABLE_LEROBOT_AUTO_RESET"):
                self.reset()

        return obs, reward, terminated, truncated, info"""
    source, status = replace_once(
        source,
        old,
        new,
        "LeRobot RoboTwin terminal autoreset",
    )
    native_limit_old = """        truncated = self._step_count >= self.episode_length"""
    native_limit_new = """        native_step_limit = getattr(self._env, "step_lim", None)
        native_step_count = getattr(self._env, "take_action_cnt", None)
        native_step_limit_reached = (
            _env_flag("ROBOTWIN_RESPECT_NATIVE_STEP_LIMIT")
            and native_step_limit is not None
            and native_step_count is not None
            and native_step_count >= native_step_limit
        )
        truncated = (
            self._step_count >= self.episode_length
            or native_step_limit_reached
        )"""
    source, native_limit_status = replace_once(
        source,
        native_limit_old,
        native_limit_new,
        "LeRobot RoboTwin native step limit",
    )
    path.write_text(source, encoding="utf-8")
    print(
        f"{path}: terminal autoreset guard {status}, native step limit "
        f"{native_limit_status}"
    )


def main() -> int:
    patch_sapien()
    patch_mplib()
    patch_robotwin_place_fan()
    patch_lerobot_robotwin_terminal_behavior()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
