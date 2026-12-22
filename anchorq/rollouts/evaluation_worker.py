import numpy as np
import cv2
import os
from datetime import datetime
from typing import Dict, List
import torch

from anchorq.modules.base.modeling_actor import BaseActor
from anchorq.utils.gpu_utils import move_to_device, convert_to_tensor
from anchorq.loggers.logger import Logger
from anchorq.utils.steering_visualization import (
    STEERING_METADATA_KEY,
    draw_steering_overlay,
    find_mujoco_sim,
    get_camera_transform,
)
from loguru import logger


class EvaluationWorker:
    """Worker class for running evaluations and recording videos."""

    def __init__(
        self,
        eval_env,
        device,
        num_episodes: int = 10,
        record_video: bool = True,
        logger: Logger = None,
        image_keys: List[str] = None,
        draw_steering_vectors: bool = True,
        steering_camera_name: str = "agentview",
        steering_arrow_length_m: float = 0.12,
    ):
        self.eval_env = eval_env
        self.device = device
        self.num_episodes = num_episodes
        self.record_video = record_video
        self.logger = logger
        self.image_keys = image_keys
        self.draw_steering_vectors = bool(draw_steering_vectors)
        self.steering_camera_name = str(steering_camera_name)
        self.steering_arrow_length_m = float(steering_arrow_length_m)
        if self.steering_arrow_length_m <= 0.0:
            raise ValueError("steering_arrow_length_m must be positive")
        self._steering_sim = None
        self._steering_transform_cache = {}
        self._steering_overlay_frames = 0

    def run(self, actor: BaseActor):
        """Run evaluation episodes and optionally record video."""
        # Set actor to eval mode to disable dropout/batchnorm randomness
        was_training = actor.training
        actor.eval()

        try:
            # Run multiple evaluation episodes for statistics
            with torch.inference_mode():
                eval_metrics = self._run_evaluations(actor, num_episodes=self.num_episodes)

            # Record a video if requested
            if self.record_video:
                with torch.inference_mode():
                    video_metrics = self._record_evaluation_video(actor)
                eval_metrics.update(video_metrics)

            return eval_metrics
        finally:
            # Restore original training mode
            if was_training:
                actor.train()

    def _run_evaluations(self, actor: BaseActor, num_episodes: int = 10):
        """Run multiple evaluation episodes without video recording for statistics."""
        all_rewards = []
        all_steps = []
        all_success = []

        for episode_idx in range(num_episodes):
            sum_reward = 0
            is_done = False
            obs, info = self.eval_env.reset()
            step_count = 0
            # Reset per-episode actor state (needed by stateful actors whose
            # step counter must restart at 0 per episode).
            actor_state = actor.get_initial_state() if hasattr(actor, "get_initial_state") else None

            # Extract first env data for vectorized environments
            obs = self._extract_env_data(obs, 0)

            # Track if success was achieved at any point during the episode
            is_success = False

            while not is_done:
                # Get action and step environment
                obs_device = convert_to_tensor(obs)
                obs_device = move_to_device(obs_device, self.device)

                action, actor_state = actor.act(
                    obs_device, actor_state=actor_state, deterministic=True
                )
                action = action.detach().cpu().numpy()
                next_obs, rewards, dones, truncateds, infos = self.eval_env.step(action)

                # Extract data for first environment (index 0)
                reward = self._extract_scalar(rewards, 0)
                done = self._extract_scalar(dones, 0)
                truncated = self._extract_scalar(truncateds, 0)
                obs = self._extract_env_data(next_obs, 0)
                info = self._extract_info(infos, 0)

                # Check for success at every step - once success is achieved, it stays true
                if isinstance(info, dict):
                    if info.get("is_success", False) or info.get("success", False):
                        is_success = True

                sum_reward += reward
                is_done = done or truncated
                step_count += 1

            all_rewards.append(sum_reward)
            all_steps.append(step_count)
            all_success.append(is_success)

        # Compute statistics
        avg_reward = np.mean(all_rewards)
        std_reward = np.std(all_rewards)
        avg_steps = np.mean(all_steps)
        success_rate = np.mean(all_success)

        eval_metrics = {
            "avg_reward": avg_reward,
            "std_reward": std_reward,
            "min_reward": np.min(all_rewards),
            "max_reward": np.max(all_rewards),
            "avg_steps": avg_steps,
            "success_rate": success_rate,
            "num_eval_episodes": num_episodes,
        }

        logger.info(f"Evaluation over {num_episodes} episodes:")
        logger.info(f"  Average Reward: {avg_reward:.3f} ± {std_reward:.3f}")
        logger.info(f"  Success Rate: {success_rate:.1%}")
        logger.info(f"  Average Steps: {avg_steps:.1f}")

        return eval_metrics

    def _find_discrete_wrappers(self) -> List:
        """Return the list of DiscreteCardinalActionWrapper instances inside the
        (possibly vector) eval env. Empty list if none."""
        try:
            from anchorq.envs.discrete_action_wrapper import (
                DiscreteCardinalActionWrapper,
                _find_discrete_wrapper,
            )
        except ImportError:
            return []

        found: List = []
        cur = self.eval_env
        for _ in range(20):
            if isinstance(cur, DiscreteCardinalActionWrapper):
                found.append(cur)
                break
            inner_envs = getattr(cur, "envs", None)
            if inner_envs is not None:
                for sub in inner_envs:
                    w = _find_discrete_wrapper(sub)
                    if w is not None:
                        found.append(w)
                break
            inner = getattr(cur, "env", None)
            if inner is None or inner is cur:
                break
            cur = inner
        return found

    def _raw_last_obs(self):
        """Return env 0's raw last_obs from the discrete wrapper, or None if absent."""
        wrappers = self._find_discrete_wrappers()
        if not wrappers:
            return None
        return wrappers[0].last_obs

    def _set_chunk_frame_capture(self, enabled: bool) -> None:
        """Toggle per-inner-env-step frame capture on any DiscreteCardinalActionWrapper
        instances inside the (possibly vector) eval env.

        No-op if the wrapper isn't present. Frames appear on ``info["chunk_frames"]``
        after each outer step; see envs/discrete_action_wrapper.py.
        """
        for w in self._find_discrete_wrappers():
            w.capture_chunk_frames = enabled

    def _prepare_steering_overlay(self) -> None:
        """Initialize per-video projection state for a discrete LIBERO env."""
        self._steering_sim = None
        self._steering_transform_cache = {}
        self._steering_overlay_frames = 0
        if not self.draw_steering_vectors or not self._find_discrete_wrappers():
            return
        self._steering_sim = find_mujoco_sim(self.eval_env)

    def _steering_transform_for(self, frame: np.ndarray):
        if self._steering_sim is None:
            return None
        height, width = frame.shape[:2]
        key = (height, width)
        if key not in self._steering_transform_cache:
            try:
                self._steering_transform_cache[key] = get_camera_transform(
                    self._steering_sim,
                    self.steering_camera_name,
                    height,
                    width,
                )
            except Exception as exc:
                logger.warning(
                    "Could not project steering vectors through camera "
                    f"{self.steering_camera_name!r}; using the HUD fallback: {exc}"
                )
                self._steering_transform_cache[key] = None
        return self._steering_transform_cache[key]

    def _annotate_steering_frame(self, obs_for_frame: dict, front_key: str) -> dict:
        if not self.draw_steering_vectors or not isinstance(obs_for_frame, dict):
            return obs_for_frame
        metadata = obs_for_frame.get(STEERING_METADATA_KEY)
        frame = obs_for_frame.get(front_key)
        if not isinstance(metadata, dict) or not isinstance(frame, np.ndarray):
            return obs_for_frame
        if frame.ndim != 3 or frame.shape[-1] != 3:
            return obs_for_frame

        annotated = dict(obs_for_frame)
        try:
            annotated[front_key] = draw_steering_overlay(
                frame,
                metadata,
                world_to_camera=self._steering_transform_for(frame),
                arrow_length_m=self.steering_arrow_length_m,
            )
            self._steering_overlay_frames += 1
        except (TypeError, ValueError) as exc:
            logger.warning(f"Skipping malformed steering annotation: {exc}")
        return annotated

    def _record_evaluation_video(self, actor: BaseActor):
        """Record a single evaluation episode with video for visualization."""

        # Create videos directory (robust to missing logger or log_dir)
        if self.logger is not None and getattr(self.logger, "log_dir", None):
            base_dir = self.logger.log_dir
            video_dir = os.path.join(base_dir, "evaluation_videos")
        else:
            video_dir = os.path.join(os.getcwd(), "evaluation_videos")
        os.makedirs(video_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        sum_reward = 0
        is_done = False
        # Ask the chunked wrapper to buffer per-inner-env-step frames so the video
        # is one frame per env step (real-time) instead of one per chunk.
        self._set_chunk_frame_capture(True)
        try:
            obs, info = self.eval_env.reset()

            # Extract first env data for vectorized environments
            obs = self._extract_env_data(obs, 0)

            # Track if success was achieved at any point during the episode
            is_success = False

            # Reset per-episode actor state for stateful actors (e.g. actors
            # that count within-episode outer steps).
            actor_state = actor.get_initial_state() if hasattr(actor, "get_initial_state") else None

            # Identify image keys and initialize storage
            if self.image_keys is not None:
                image_keys = self.image_keys
            else:
                image_keys = (
                    [key for key in obs.keys() if "image" in key.lower() or "cam" in key.lower()]
                    if isinstance(obs, dict)
                    else []
                )
            frames_dict = {"stacked": []}
            self._prepare_steering_overlay()
            step_count = 0

            # Capture the reset frame so the video starts from t=0 rather than
            # after the first chunk. Prefer the raw frame stored on the
            # DiscreteCardinalActionWrapper's ``_last_obs`` so it comes from the
            # same camera images as chunk_frames. Falls back to the outer obs
            # otherwise.
            reset_frame_obs = self._raw_last_obs() or obs
            self._append_stacked_from_obs(reset_frame_obs, image_keys, frames_dict)

            while not is_done:
                # Get action and step environment
                obs_device = convert_to_tensor(obs)
                obs_device = move_to_device(obs_device, self.device)

                action, actor_state = actor.act(
                    obs_device, actor_state=actor_state, deterministic=True
                )
                action = action.detach().cpu().numpy()
                next_obs, rewards, dones, truncateds, infos = self.eval_env.step(action)

                # Extract data for first environment (index 0)
                reward = self._extract_scalar(rewards, 0)
                done = self._extract_scalar(dones, 0)
                truncated = self._extract_scalar(truncateds, 0)
                next_obs_i = self._extract_env_data(next_obs, 0)
                info = self._extract_info(infos, 0)

                # Prefer per-inner-env-step frames from the wrapper (one frame
                # per underlying env step). Fall back to the outer next_obs if
                # the wrapper didn't buffer any frames (non-chunked env).
                # Gymnasium SyncVectorEnv collates per-env infos into a batched
                # dict whose "chunk_frames" is a length-num_envs container; we
                # want env 0's frame list, which is itself a list of ndarrays.
                inner_frames = self._extract_chunk_frames(infos, env_idx=0)
                if inner_frames:
                    # Each frame is a dict {image_key: HxWx3} per env step; a
                    # bare HxWx3 ndarray is treated as the front camera.
                    front_key = self._pick_image_key(image_keys)
                    for f in inner_frames:
                        obs_for_frame = f if isinstance(f, dict) else {front_key: f}
                        obs_for_frame = self._annotate_steering_frame(
                            obs_for_frame,
                            front_key,
                        )
                        self._append_stacked_from_obs(obs_for_frame, image_keys, frames_dict)
                else:
                    self._append_stacked_from_obs(next_obs_i, image_keys, frames_dict)

                obs = next_obs_i

                # Check for success at every step - once success is achieved, it stays true
                if isinstance(info, dict):
                    if info.get("is_success", False) or info.get("success", False):
                        is_success = True

                sum_reward += reward
                is_done = done or truncated
                step_count += 1

                if step_count > 1000:
                    break
        finally:
            self._set_chunk_frame_capture(False)

        # Save the video and log it through the logger
        video_saved = False
        if frames_dict["stacked"]:
            video_path = os.path.join(video_dir, f"eval_{timestamp}_all_cameras.mp4")

            # LIBERO's OSC control loop runs at 20 Hz, so one frame per env step
            # played at 20 fps yields real-time playback.
            fps = 20

            # Resolutions can differ across frame sources (e.g. the discrete
            # wrapper's per-inner-step captures vs. the fallback next_obs path).
            # Normalize to the max HxW seen so np.stack / VideoWriter never see
            # a shape mismatch.
            frames = frames_dict["stacked"]
            target_h = max(f.shape[0] for f in frames)
            target_w = max(f.shape[1] for f in frames)
            frames = [
                cv2.resize(f, (target_w, target_h)) if f.shape[:2] != (target_h, target_w) else f
                for f in frames
            ]
            frames_dict["stacked"] = frames

            # Log the video to W&B if a logger is attached
            if self.logger is not None:
                video_frames_rgb = []
                for frame_bgr in frames:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    frame_chw = np.transpose(frame_rgb, (2, 0, 1))
                    video_frames_rgb.append(frame_chw)

                video_tensor = torch.from_numpy(np.stack(video_frames_rgb)).unsqueeze(0)
                self.logger.log_video(
                    "eval_video",
                    video=video_tensor,
                    step=step_count,
                    prefix="eval",
                    fps=fps,
                )

            # Save MP4 file
            self._save_video(frames_dict["stacked"], video_path, fps=fps)
            video_saved = True
            logger.success(f"📹 Saved evaluation video: {video_path} ({len(frames_dict['stacked'])} frames @ {fps} fps)")

        return {
            "video_reward": sum_reward,
            "video_steps": step_count,
            "video_saved": video_saved,
            "video_success": is_success,
            "video_steering_overlay_frames": self._steering_overlay_frames,
        }

    @staticmethod
    def _extract_chunk_frames(infos, env_idx: int) -> List:
        """Pull the per-inner-env-step frame list for one env out of the info.

        Gymnasium's SyncVectorEnv collates per-env infos into a batched dict:
        ``infos["chunk_frames"]`` is a container indexable by env, and
        ``infos["_chunk_frames"]`` (if present) is a boolean mask marking which
        envs actually populated the key. A list of per-env info dicts is
        accepted as well.
        """
        if infos is None:
            return []
        if isinstance(infos, list):
            per_env = infos[env_idx] if env_idx < len(infos) else None
            frames = (per_env or {}).get("chunk_frames") if isinstance(per_env, dict) else None
        elif isinstance(infos, dict):
            frames = infos.get("chunk_frames")
            mask = infos.get("_chunk_frames")
            if frames is None:
                return []
            # Batched dict: frames is either a list/ndarray of per-env entries,
            # or (rare) a single frame list if only one env populated it.
            if mask is not None:
                try:
                    if not bool(mask[env_idx]):
                        return []
                except Exception:
                    pass
            try:
                frames = frames[env_idx]
            except (TypeError, IndexError, KeyError):
                pass
        else:
            return []
        if frames is None:
            return []
        # Normalize into a list. Each element is either a HxWx3 uint8 ndarray
        # (single camera) or a multi-camera dict, which may also carry the
        # reserved frame-level steering metadata.
        if isinstance(frames, np.ndarray) and frames.ndim == 4:
            return [frames[i] for i in range(frames.shape[0])]
        if isinstance(frames, (list, tuple)):
            return [f for f in frames if isinstance(f, (np.ndarray, dict))]
        return []

    @staticmethod
    def _pick_image_key(image_keys: List[str]) -> str:
        """Preferred image key for pseudo-obs built from chunk_frames."""
        for k in image_keys:
            if "wrist" not in k.lower():
                return k
        return image_keys[0] if image_keys else "observation/image"

    def _append_stacked_from_obs(
        self,
        obs,
        image_keys: List[str],
        frames_dict: Dict[str, List[np.ndarray]],
    ) -> None:
        """Take a single obs (dict of images) and append one stacked frame."""
        if not isinstance(obs, dict) or not image_keys:
            return
        collected_frames: Dict[str, np.ndarray] = {}
        for key in image_keys:
            if key not in obs:
                continue
            frame = obs[key]
            if hasattr(frame, "detach"):
                frame = frame.detach().cpu().numpy()
            if not isinstance(frame, np.ndarray):
                continue
            if frame.dtype != np.uint8:
                frame = (frame * 255).astype(np.uint8) if frame.max() <= 1.0 else frame.astype(np.uint8)
            if len(frame.shape) == 4:
                frame = frame[0]
            elif len(frame.shape) == 3 and frame.shape[0] in (1, 3):
                frame = np.transpose(frame, (1, 2, 0))
            if len(frame.shape) == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            collected_frames[key] = frame
        if not collected_frames:
            return
        stacked = self._stack_frames(collected_frames, image_keys)
        if stacked is not None:
            frames_dict["stacked"].append(stacked)

    def _stack_frames(self, collected_frames: Dict[str, np.ndarray], image_keys: List[str]) -> np.ndarray:
        """Stack multiple camera frames horizontally."""
        frames_to_stack = []
        for key in sorted(image_keys):
            if key in collected_frames:
                frame = collected_frames[key]
                # Resize to match height if needed
                if frames_to_stack and frame.shape[0] != frames_to_stack[0].shape[0]:
                    target_height = frames_to_stack[0].shape[0]
                    aspect_ratio = frame.shape[1] / frame.shape[0]
                    new_width = int(target_height * aspect_ratio)
                    frame = cv2.resize(frame, (new_width, target_height))
                frames_to_stack.append(frame)

        return cv2.cvtColor(np.hstack(frames_to_stack), cv2.COLOR_RGB2BGR) if frames_to_stack else None

    def _save_video(self, frames: List[np.ndarray], video_path: str, fps: int = 20):
        """Save frames as MP4 video."""
        if not frames:
            return

        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))

        try:
            for frame in frames:
                if frame.shape[:2] != (height, width):
                    frame = cv2.resize(frame, (width, height))
                video_writer.write(frame)
        finally:
            video_writer.release()

    def _extract_env_data(self, batched_data, env_idx: int):
        """Extract data for a specific environment from batched format (like RolloutWorker)."""
        if isinstance(batched_data, dict):
            return {key: value[env_idx] for key, value in batched_data.items()}
        elif isinstance(batched_data, (list, tuple)) and len(batched_data) > 0:
            return batched_data[env_idx]
        else:
            return batched_data

    def _extract_scalar(self, batched_data, env_idx: int):
        """Extract scalar value for a specific environment."""
        if isinstance(batched_data, (list, np.ndarray)):
            return float(batched_data[env_idx])
        else:
            return float(batched_data)

    def _extract_info(self, infos, env_idx: int):
        """Extract info dict for a specific environment."""
        if infos is None:
            return {}
        if isinstance(infos, list) and env_idx < len(infos):
            return infos[env_idx] if infos[env_idx] is not None else {}
        elif isinstance(infos, dict):
            # Could be a dict with batched values or a single info dict
            # Try to extract per-env if possible, otherwise return the whole dict
            return infos
        return {}
