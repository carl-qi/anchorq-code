"""Frame-level steering annotations for LIBERO evaluation videos."""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np


STEERING_METADATA_KEY = "__steering__"

_AXIS_COLORS_RGB = (
    (255, 92, 82),
    (75, 220, 125),
    (75, 165, 255),
)
_NEUTRAL_COLOR_RGB = (255, 210, 70)
_OUTLINE_RGB = (18, 20, 24)


def find_mujoco_sim(env: Any) -> Optional[Any]:
    """Find a MuJoCo sim through regular or vectorized wrapper trees."""
    pending = [env]
    seen: set[int] = set()

    while pending and len(seen) < 100:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))

        try:
            sim = getattr(current, "sim", None)
        except (AttributeError, RuntimeError):
            sim = None
        if sim is not None and hasattr(sim, "model") and hasattr(sim, "data"):
            return sim

        try:
            inner = getattr(current, "env", None)
        except (AttributeError, RuntimeError):
            inner = None
        if inner is not None and inner is not current:
            pending.append(inner)

        try:
            sub_envs = getattr(current, "envs", None)
        except (AttributeError, RuntimeError):
            sub_envs = None
        if sub_envs is not None:
            pending.extend(reversed(list(sub_envs)))

    return None


def get_camera_transform(
    sim: Any,
    camera_name: str,
    image_height: int,
    image_width: int,
) -> np.ndarray:
    """Return robosuite's homogeneous world-to-camera projection matrix."""
    from robosuite.utils import camera_utils

    return np.asarray(
        camera_utils.get_camera_transform_matrix(
            sim=sim,
            camera_name=camera_name,
            camera_height=image_height,
            camera_width=image_width,
        ),
        dtype=np.float64,
    )


def project_world_points(
    points_world: np.ndarray,
    world_to_camera: np.ndarray,
    image_height: int,
    image_width: int,
    *,
    horizontal_flip: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Project world points into the pi0-processed front-camera image.

    Robosuite's camera matrix targets an upright OpenCV image. LIBERO runs with
    the OpenGL image convention and ``preprocess_obs_for_pi0`` flips both raw
    image axes, so the resulting pi0 image differs from the upright image by a
    horizontal flip only.
    """
    points = np.asarray(points_world, dtype=np.float64)
    if points.ndim == 1:
        points = points[None, :]
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points_world must have shape (N, 3), got {points.shape}")

    transform = np.asarray(world_to_camera, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError(
            f"world_to_camera must have shape (4, 4), got {transform.shape}"
        )

    homogeneous = np.concatenate(
        [points, np.ones((len(points), 1), dtype=np.float64)],
        axis=1,
    )
    projected = (transform @ homogeneous.T).T
    depths = projected[:, 2]
    valid = np.isfinite(projected).all(axis=1) & (depths > 1e-6)

    pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
    pixels[valid, 0] = projected[valid, 0] / depths[valid]
    pixels[valid, 1] = projected[valid, 1] / depths[valid]
    if horizontal_flip:
        pixels[valid, 0] = (image_width - 1) - pixels[valid, 0]

    valid &= (
        (pixels[:, 0] >= -image_width)
        & (pixels[:, 0] < 2 * image_width)
        & (pixels[:, 1] >= -image_height)
        & (pixels[:, 1] < 2 * image_height)
    )
    return pixels, valid


def draw_steering_overlay(
    frame_rgb: np.ndarray,
    metadata: dict[str, Any],
    *,
    world_to_camera: Optional[np.ndarray] = None,
    arrow_length_m: float = 0.12,
    horizontal_flip: bool = True,
) -> np.ndarray:
    """Draw one action annotation on an RGB front-camera frame."""
    frame = np.asarray(frame_rgb).copy()
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"frame_rgb must have shape (H, W, 3), got {frame.shape}")

    height, width = frame.shape[:2]
    action_name = str(metadata.get("action_name", "unknown"))
    action_index = int(metadata.get("action_index", -1))
    kind = str(metadata.get("kind", "other"))
    source = str(metadata.get("source", "coarse"))
    vector = _optional_vector(metadata.get("vector_world"))
    eef = _optional_vector(metadata.get("eef_world"))

    axis = int(np.argmax(np.abs(vector))) if vector is not None and np.any(vector) else 0
    color = (
        _AXIS_COLORS_RGB[axis]
        if kind == "translation" and source != "pi0"
        else _NEUTRAL_COLOR_RGB
    )

    start = None
    end = None
    if (
        kind == "translation"
        and vector is not None
        and eef is not None
        and world_to_camera is not None
        and np.linalg.norm(vector) > 0
    ):
        points = np.stack([eef, eef + float(arrow_length_m) * vector])
        pixels, valid = project_world_points(
            points,
            world_to_camera,
            height,
            width,
            horizontal_flip=horizontal_flip,
        )
        if valid.all():
            start, end = pixels

    if kind == "translation":
        if start is None or end is None:
            start, end = _fallback_arrow(vector, height, width)
        start, end = _prepare_arrow(start, end, height, width)
        _draw_arrow(frame, start, end, color)
    else:
        center = _project_anchor(
            eef,
            world_to_camera,
            height,
            width,
            horizontal_flip=horizontal_flip,
        )
        if center is None:
            center = (width - 28, height - 28)
        _draw_nontranslation_glyph(frame, center, kind, color)

    label = f"{action_index}: {action_name}" if action_index >= 0 else action_name
    _draw_label(frame, label, color)
    return frame


def _optional_vector(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        return None
    return vector


def _fallback_arrow(
    vector: Optional[np.ndarray],
    image_height: int,
    image_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    start = np.array([image_width - 40.0, image_height - 34.0])
    if vector is None or not np.any(vector):
        delta = np.array([0.0, -28.0])
    else:
        basis = np.array(
            [
                [0.80, -0.35],
                [-0.80, -0.35],
                [0.00, -1.00],
            ]
        )
        delta = vector @ basis
        norm = np.linalg.norm(delta)
        scale = max(0.5, float(np.linalg.norm(vector)))
        delta = delta / max(norm, 1e-6) * (32.0 * scale)
    return start, start + delta


def _prepare_arrow(
    start: np.ndarray,
    end: np.ndarray,
    image_height: int,
    image_width: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    delta = end - start
    length = float(np.linalg.norm(delta))
    if length < 8.0:
        delta *= 8.0 / max(length, 1e-6)
    elif length > 72.0:
        delta *= 72.0 / length
    end = start + delta

    margin = 7
    start[0] = np.clip(start[0], margin, image_width - margin - 1)
    start[1] = np.clip(start[1], margin, image_height - margin - 1)
    end[0] = np.clip(end[0], margin, image_width - margin - 1)
    end[1] = np.clip(end[1], margin, image_height - margin - 1)
    return tuple(np.rint(start).astype(int)), tuple(np.rint(end).astype(int))


def _draw_arrow(
    frame: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    cv2.arrowedLine(frame, start, end, _OUTLINE_RGB, 7, cv2.LINE_AA, tipLength=0.30)
    cv2.arrowedLine(frame, start, end, color, 4, cv2.LINE_AA, tipLength=0.30)
    cv2.circle(frame, start, 5, _OUTLINE_RGB, -1, cv2.LINE_AA)
    cv2.circle(frame, start, 3, color, -1, cv2.LINE_AA)


def _project_anchor(
    eef: Optional[np.ndarray],
    world_to_camera: Optional[np.ndarray],
    image_height: int,
    image_width: int,
    *,
    horizontal_flip: bool,
) -> Optional[tuple[int, int]]:
    if eef is None or world_to_camera is None:
        return None
    pixels, valid = project_world_points(
        eef,
        world_to_camera,
        image_height,
        image_width,
        horizontal_flip=horizontal_flip,
    )
    if not valid[0]:
        return None
    x = int(np.clip(round(pixels[0, 0]), 9, image_width - 10))
    y = int(np.clip(round(pixels[0, 1]), 9, image_height - 10))
    return x, y


def _draw_nontranslation_glyph(
    frame: np.ndarray,
    center: tuple[int, int],
    kind: str,
    color: tuple[int, int, int],
) -> None:
    cv2.circle(frame, center, 10, _OUTLINE_RGB, 5, cv2.LINE_AA)
    cv2.circle(frame, center, 10, color, 2, cv2.LINE_AA)
    if kind == "gripper":
        cv2.line(
            frame,
            (center[0] - 5, center[1] - 5),
            (center[0] + 5, center[1] + 5),
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.line(
            frame,
            (center[0] + 5, center[1] - 5),
            (center[0] - 5, center[1] + 5),
            color,
            2,
            cv2.LINE_AA,
        )
    else:
        cv2.circle(frame, center, 3, color, -1, cv2.LINE_AA)


def _draw_label(
    frame: np.ndarray,
    text: str,
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness,
    )
    x0, y0 = 7, 7
    x1 = min(frame.shape[1] - 1, x0 + text_width + 24)
    y1 = min(frame.shape[0] - 1, y0 + text_height + baseline + 12)

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), _OUTLINE_RGB, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0.0, frame)
    cv2.circle(frame, (x0 + 9, y0 + (y1 - y0) // 2), 4, color, -1, cv2.LINE_AA)
    cv2.putText(
        frame,
        text,
        (x0 + 18, y1 - baseline - 5),
        font,
        font_scale,
        (245, 247, 250),
        thickness,
        cv2.LINE_AA,
    )
