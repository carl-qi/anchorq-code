"""
DSRL Evaluation Worker

Evaluates a DSRL actor on LIBERO: the actor predicts pi0 noise
deterministically, pi0 decodes it into an action chunk, and the first
``action_exec_len`` actions are executed one at a time. An episode counts as a
success if any sub-step reports success.
"""

import numpy as np
import cv2
import os
from datetime import datetime
from typing import Dict, List
import torch
from tqdm import tqdm

from anchorq.modules.base.modeling_actor import BaseActor
from anchorq.loggers.logger import Logger
from loguru import logger
from anchorq.rollouts.evaluation_worker import EvaluationWorker
from anchorq.utils.pi0_integration import Pi0Wrapper
from anchorq.utils.dsrl_utils import resize_images


class DSRLEvaluationWorker(EvaluationWorker):
    """
    DSRL Evaluation Worker with Pi0 wrapper.
    Note: Overrides EvaluationWorker.run(); the actor is put in eval mode for the
    duration of the evaluation and restored afterwards.

    Args:
        eval_env: Evaluation environment
        device: PyTorch device
        pi0_wrapper: Pi0Wrapper instance for action generation
        action_exec_len: Number of actions to execute from each chunk
        gamma: Discount factor
        num_episodes: Number of episodes to evaluate
        record_video: Whether to record evaluation videos
        logger: Optional logger for metrics
        image_keys: Keys for image observations in video recording
    """

    def __init__(
        self,
        eval_env,
        device,
        pi0_wrapper: Pi0Wrapper,
        action_exec_len: int,
        gamma: float = 0.99,
        num_episodes: int = 10,
        record_video: bool = True,
        logger: Logger = None,
        image_keys: List[str] = None,
    ):
        super().__init__(
            eval_env=eval_env,
            device=device,
            num_episodes=num_episodes,
            record_video=record_video,
            logger=logger,
            image_keys=image_keys,
        )
        self.pi0 = pi0_wrapper
        self.action_exec_len = action_exec_len
        self.gamma = gamma

        self.dsrl_key_mapping = None
        if hasattr(eval_env, "envs"):
            self.dsrl_key_mapping = eval_env.envs[0].dsrl_key_mapping
        else:
            self.dsrl_key_mapping = eval_env.dsrl_key_mapping
        if self.dsrl_key_mapping is None:
            raise ValueError("DSRL key mapping not found in environment")

    def run(self, actor: BaseActor = None):
        """
        Run evaluation episodes and optionally record video.

        Args:
            actor: Policy actor that predicts the pi0 noise
        """
        if actor is None:
            raise ValueError("actor must be provided")

        # Set actor to eval mode for the evaluation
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

    def _process_obs_for_dsrl(self, obs: Dict) -> Dict:
        """
        Helper to process raw environment observation into DSRL format.
        Extracts VLM features, concatenates with proprio, and formats dict.

        Args:
            obs: Raw observation dict from environment (batched; kept batched for the actor)
        """
        # Handle list of prompts (vectorized envs)
        if isinstance(obs["prompt"], (list, tuple)):
            obs["prompt"] = obs["prompt"][0]

        # Extract VLM features from Pi0
        vlm_features = self.pi0.get_features(obs).to(self.device)  # (n_envs, 2048)

        # Observations are already batched, so no unsqueeze needed
        proprio = torch.from_numpy(obs[self.dsrl_key_mapping["state"]]).to(self.device).float()
        language = torch.from_numpy(obs[self.dsrl_key_mapping["language"]]).to(self.device).float()

        # Prepare final DSRL observation dict
        dsrl_obs = {
            "vlm_features": vlm_features,
            self.dsrl_key_mapping["state"]: proprio,
            "language": language,
        }
        # use dino features
        if "dino_embedding" in obs:
            dsrl_obs["dino_embedding"] = torch.from_numpy(obs["dino_embedding"]).to(self.device).float()
        else:
            # otherwise using image features
            for img_key in self.dsrl_key_mapping["image"]:
                img = resize_images(obs[img_key], 128)
                dsrl_obs[img_key] = torch.from_numpy(img).to(self.device)

        return dsrl_obs

    def _capture_frame(self, obs: Dict, image_keys: List[str], frames_dict: Dict) -> None:
        """Capture and process a frame from the current observation.

        Args:
            obs: Current observation dict (may be batched)
            image_keys: List of keys containing image data
            frames_dict: Dict to append stacked frames to
        """
        if not isinstance(obs, dict) or not image_keys:
            return

        collected_frames = {}

        for key in image_keys:
            if key in obs:
                frame = obs[key]

                # Convert torch tensor to numpy if needed
                if hasattr(frame, "detach"):
                    frame = frame.detach().cpu().numpy()

                if isinstance(frame, np.ndarray):
                    # Convert to uint8
                    if frame.dtype != np.uint8:
                        frame = (frame * 255).astype(np.uint8) if frame.max() <= 1.0 else frame.astype(np.uint8)

                    # Handle shape formats
                    if len(frame.shape) == 4:  # Remove batch dimension
                        frame = frame[0]
                    elif len(frame.shape) == 3 and frame.shape[0] in [1, 3]:  # CHW to HWC
                        frame = np.transpose(frame, (1, 2, 0))

                    # Convert grayscale to RGB
                    if len(frame.shape) == 2:
                        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)

                    collected_frames[key] = frame

        # Stack frames if any were collected
        if collected_frames:
            stacked_frame = self._stack_frames(collected_frames, image_keys)
            if stacked_frame is not None:
                frames_dict["stacked"].append(stacked_frame)

    def _run_evaluations(self, actor: BaseActor, num_episodes: int = 10):
        """Run multiple evaluation episodes without video recording for statistics."""
        if num_episodes <= 0:
            return {}
        all_rewards = []
        all_steps = []
        all_success = []

        for episode_idx in tqdm(range(num_episodes), desc="Evaluating episodes"):
            sum_reward = 0
            is_done = False
            obs, info = self.eval_env.reset()

            step_count = 0

            # Track if success was achieved at any point during the episode
            is_success = False

            while not is_done:
                with torch.inference_mode():
                    # Process observation using helper (keep obs batched for Pi0)
                    dsrl_obs = self._process_obs_for_dsrl(obs)
                    # Predict the pi0 noise with the actor
                    noise_a, _ = actor.act(dsrl_obs, deterministic=True)
                    dsrl_actions = noise_a.detach().cpu().numpy()

                    # Query Pi0 with noise to get actions (Pi0 expects batched observations)
                    result = self.pi0.infer(
                        observations=obs,
                        noise=dsrl_actions,
                    )

                    # Extract actions and add to queues
                    pi0_actions = result["actions"]  # (pi0 horizon, 7)

                    # Take first action_exec_len actions
                    action_chunk = pi0_actions[:self.action_exec_len]  # (action_exec_len, 7)

                    # Execute actions one at a time
                    for action in action_chunk:
                        action = np.expand_dims(action, axis=0)  # (1, 7)
                        next_obs, rewards, dones, truncateds, infos = self.eval_env.step(action)
                        if dones.squeeze() or truncateds.squeeze():
                            break

                # Extract data for first environment (index 0)
                reward = self._extract_scalar(rewards, 0)
                done = self._extract_scalar(dones, 0)
                truncated = self._extract_scalar(truncateds, 0)
                obs = next_obs  # Keep batched format for consistency with rollout worker
                info = self._extract_info(infos, 0)

                # Check for success at every step - once success is achieved, it stays true
                if isinstance(info, dict):
                    if info.get("is_success", False) or info.get("success", False):
                        is_success = True

                sum_reward += reward
                is_done = done or truncated
                step_count += 1

                if step_count > 1000:
                    break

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
        obs, info = self.eval_env.reset()

        # Track if success was achieved at any point during the episode
        is_success = False

        # Identify image keys and initialize storage (works with batched obs)
        if self.image_keys is not None:
            image_keys = self.image_keys
        else:
            image_keys = (
                [key for key in obs.keys() if "image" in key.lower() or "cam" in key.lower()]
                if isinstance(obs, dict)
                else []
            )
        frames_dict = {"stacked": []}
        step_count = 0

        while not is_done:
            # Capture one frame per outer decision
            self._capture_frame(obs, image_keys, frames_dict)

            with torch.inference_mode():
                # Predict the pi0 noise with the actor
                dsrl_obs = self._process_obs_for_dsrl(obs)
                noise_a, _ = actor.act(dsrl_obs, deterministic=True)
                dsrl_actions = noise_a.detach().cpu().numpy()

                # Query Pi0 with noise to get actions
                result = self.pi0.infer(
                    observations=obs,
                    noise=dsrl_actions,
                )

                # Extract actions and add to queues
                pi0_actions = result["actions"]  # (pi0 horizon, 7)

                # Take first action_exec_len actions
                action_chunk = pi0_actions[: self.action_exec_len]  # (action_exec_len, 7)

                # Execute actions one at a time
                for action in action_chunk:
                    action = np.expand_dims(action, axis=0)  # (1, 7)
                    next_obs, rewards, dones, truncateds, infos = self.eval_env.step(action)
                    if dones.squeeze() or truncateds.squeeze():
                        break

            # Extract data for first environment (index 0)
            reward = self._extract_scalar(rewards, 0)
            done = self._extract_scalar(dones, 0)
            truncated = self._extract_scalar(truncateds, 0)
            obs = next_obs  # Keep batched format for consistency with rollout worker
            info = self._extract_info(infos, 0)

            # Check for success at every step - once success is achieved, it stays true
            if isinstance(info, dict):
                if info.get("is_success", False) or info.get("success", False):
                    is_success = True

            sum_reward += reward
            is_done = done or truncated
            step_count += 1

        # Capture the final frame to ensure last observation is saved
        self._capture_frame(obs, image_keys, frames_dict)

        # Save video and log it through the logger
        video_saved = False
        if frames_dict["stacked"]:
            video_path = os.path.join(video_dir, f"eval_{timestamp}_all_cameras.mp4")

            # DSRL captures 1 frame per chunk (== action_exec_len env steps).
            # LIBERO runs at 20 Hz, so playing back at 20/action_exec_len fps
            # yields real-time speed matching the AnchorQ eval video.
            realtime_fps = max(1, int(round(20 / max(1, self.action_exec_len))))

            # Log the video if a logger is available
            if self.logger is not None:
                video_frames_rgb = []
                for frame_bgr in frames_dict["stacked"]:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    frame_chw = np.transpose(frame_rgb, (2, 0, 1))
                    video_frames_rgb.append(frame_chw)

                video_tensor = torch.from_numpy(np.stack(video_frames_rgb)).unsqueeze(0)
                self.logger.log_video("eval_video", video=video_tensor, step=step_count, prefix="eval", fps=realtime_fps)

            # Save MP4 file at the same real-time fps.
            self._save_video(frames_dict["stacked"], video_path, fps=realtime_fps)
            video_saved = True
            logger.success(f"📹 Saved evaluation video: {video_path}")

        return {
            "video_reward": sum_reward,
            "video_steps": step_count,
            "video_saved": video_saved,
            "video_success": is_success,
        }
