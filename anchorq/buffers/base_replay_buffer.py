import abc
import os
from dataclasses import dataclass
from typing import List, Dict, Any, Callable, Optional, TYPE_CHECKING
import numpy as np
from anchorq.utils.gpu_utils import move_to_device
from anchorq.utils.transition_utilities import (
    batch_transitions,
    unbatch_transitions,
    apply_transforms_batched,
)
from loguru import logger 

if TYPE_CHECKING:
    from anchorq.buffers.samplers import BaseSampler


@dataclass
class Transition:
    """Represents a single transition in a replay buffer."""

    obs: Dict[str, Any]
    action: Any
    reward: float
    next_obs: Dict[str, Any]
    done: bool
    truncated: bool = False
    episode_id: Any = None
    step_in_episode: int = 0
    max_steps_in_episode: int = 0
    timestamp: Optional[float] = None
    language_instruction: Optional[str] = None  # Raw language instruction
    info: Optional[Dict[str, Any]] = None  # Optional per-transition metadata

    def replace(self, **kwargs):
        """Create a copy of this transition with some fields replaced."""
        # Get all current field values
        current_values = {
            "obs": self.obs,
            "action": self.action,
            "reward": self.reward,
            "next_obs": self.next_obs,
            "done": self.done,
            "truncated": self.truncated,
            "episode_id": self.episode_id,
            "step_in_episode": self.step_in_episode,
            "max_steps_in_episode": self.max_steps_in_episode,
            "timestamp": self.timestamp,
            "language_instruction": self.language_instruction,
            "info": self.info,
        }
        # Update with provided kwargs
        current_values.update(kwargs)
        return Transition(**current_values)


class BaseReplayBuffer(abc.ABC):
    """
    Base class for replay buffers.

    Args:
        remove_obs_keys: List of keys to remove from the observation.
        post_transforms: List of Callables to transform the observation when sampling from the buffer.
        sampler: Sampling strategy to use for this buffer.
    """

    def __init__(
        self,
        remove_obs_keys: List[str] = None,
        post_transforms: List[Callable] = None,  # Can handle both batch and transition transforms
        sampler: "BaseSampler" = None,
    ):
        self.remove_obs_keys = remove_obs_keys or []
        self.post_transforms = post_transforms or []
        # Import here to avoid circular imports
        from anchorq.buffers.samplers import RandomSampler

        self.sampler = sampler or RandomSampler()

    @abc.abstractmethod
    def _add(self, obs, action, reward, next_obs, done, truncated, **kwargs):
        raise NotImplementedError

    @abc.abstractmethod
    def get_all_transitions(self) -> List[Transition]:
        """
        Return all transitions in the buffer.

        Note: Implementations should return direct references (not copies)
        for efficiency, since samplers only need read access.
        """
        pass

    def _batch_transitions(self, sampled: List[Transition]) -> Dict[str, Any]:
        # Check if obs is dict or array
        if not sampled:
            return {}

        first_obs = sampled[0].obs
        is_dict_obs = isinstance(first_obs, dict)

        if is_dict_obs:
            batched = {
                "obs": {k: [] for k in first_obs.keys()},
                "action": [],
                "reward": [],
                "next_obs": {k: [] for k in sampled[0].next_obs.keys()},
                "done": [],
                "truncated": [],
                "info": [],
            }
            for tr in sampled:
                for k, v in tr.obs.items():
                    batched["obs"][k].append(v)
                for k, v in tr.next_obs.items():
                    batched["next_obs"][k].append(v)
                batched["action"].append(tr.action)
                batched["reward"].append(tr.reward)
                batched["done"].append(tr.done)
                batched["truncated"].append(tr.truncated)
                batched["info"].append(tr.info if tr.info is not None else {})

            # Handle observations - avoid VisibleDeprecationWarning for ragged sequences
            for k in batched["obs"]:
                batched["obs"][k] = self._convert_obs_to_array(batched["obs"][k])

            for k in batched["next_obs"]:
                batched["next_obs"][k] = self._convert_obs_to_array(batched["next_obs"][k])
        else:
            batched = {
                "obs": np.array([tr.obs for tr in sampled]),
                "action": np.array([tr.action for tr in sampled]),
                "reward": np.array([tr.reward for tr in sampled]),
                "next_obs": np.array([tr.next_obs for tr in sampled]),
                "done": np.array([tr.done for tr in sampled]),
                "truncated": np.array([tr.truncated for tr in sampled]),
                "info": [tr.info if tr.info is not None else {} for tr in sampled],
            }

        # Post-process to match ReplayBuffer API - handle actions specially
        try:
            batched["action"] = np.array(batched["action"])
        except (ValueError, TypeError):
            # Actions might be tensors
            action_list = []
            for a in batched["action"]:
                if hasattr(a, "detach"):  # It's a tensor
                    action_list.append(a.detach().cpu().numpy())
                else:
                    action_list.append(a)
            try:
                batched["action"] = np.array(action_list)
            except (ValueError, TypeError):
                # Keep as object array if we can't create regular array
                batched["action"] = np.array(action_list, dtype=object)

        batched["reward"] = np.array(batched["reward"])
        batched["done"] = np.array(batched["done"])
        batched["truncated"] = np.array(batched["truncated"])
        batched["done"] = batched["done"] * (1 - batched["truncated"])

        return batched

    def _is_ragged_sequence(self, seq):
        """Check if a sequence contains arrays/tensors of different shapes."""
        if not seq or len(seq) <= 1:
            return False

        # Get shape of first element
        first_item = seq[0]
        if hasattr(first_item, "shape"):
            first_shape = first_item.shape
        elif isinstance(first_item, (list, tuple)):
            first_shape = np.array(first_item).shape
        else:
            return False

        # Check if all other elements have the same shape
        for item in seq[1:]:
            if hasattr(item, "shape"):
                item_shape = item.shape
            elif isinstance(item, (list, tuple)):
                item_shape = np.array(item).shape
            else:
                return True  # Mixed types = ragged

            if item_shape != first_shape:
                return True

        return False

    def _convert_obs_to_array(self, obs_list):
        """Convert observation list to numpy array, handling ragged sequences."""
        # Handle tensor conversion first
        converted_list = []
        for v in obs_list:
            if hasattr(v, "detach"):  # It's a tensor
                converted_list.append(v.detach().cpu().numpy())
            else:
                converted_list.append(v)

        # Check if sequence is ragged before attempting numpy array creation
        if self._is_ragged_sequence(converted_list):
            return np.array(converted_list, dtype=object)
        else:
            try:
                return np.array(converted_list)
            except (ValueError, TypeError):
                # Fallback to object array
                return np.array(converted_list, dtype=object)

    def sample(
        self,
        batch_size: int,
        device: str = None,
        dtype=None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Sample transitions with ``self.sampler`` and return a batched tensor dict.

        Args:
            batch_size: Number of transitions to sample
            device: Device to move tensors to (e.g., 'cuda', 'cpu')
            dtype: Data type for tensors (default: torch.float32)
            **kwargs: Passed through to the sampler
        """
        active_sampler = self.sampler
        sampled = active_sampler.sample(self, batch_size, **kwargs)

        # Apply post-transforms (prefer batched transforms for efficiency)
        if self.post_transforms:
            _batched = batch_transitions(sampled)
            _batched_out = apply_transforms_batched(_batched, self.post_transforms)
            sampled = unbatch_transitions(_batched_out)

        transition = self._batch_transitions(sampled)

        # Convert to tensors
        if transition:
            transition = self._convert_batch_to_tensors(transition, device, dtype)

        return transition

    def _convert_batch_to_tensors(self, batch: Dict[str, Any], device: str = None, dtype=None) -> Dict[str, Any]:
        """Convert batch from buffer to tensors on the specified device."""
        import torch

        # Set default dtype
        if dtype is None:
            dtype = torch.float32

        # Use pinned memory on CPU for faster HtoD copies
        pin = device is not None and isinstance(device, str) and device.startswith("cuda")

        # Handle different observation formats
        if isinstance(batch["obs"], dict):
            # Dictionary observations (CNN)
            obs = {}
            next_obs = {}
            for key in batch["obs"].keys():
                # Handle object arrays (e.g. ragged or per-transition tensors)
                if batch["obs"][key].dtype == object:
                    # Convert object array to tensor
                    obs_list = []
                    for item in batch["obs"][key]:
                        if isinstance(item, np.ndarray):
                            obs_list.append(torch.from_numpy(item))
                        elif hasattr(item, "detach"):  # Already a tensor
                            obs_list.append(item)
                        else:
                            obs_list.append(torch.tensor(item))

                    # Check if all tensors have the same shape
                    if len(obs_list) > 0:
                        shapes = [t.shape for t in obs_list]
                        if all(s == shapes[0] for s in shapes):
                            # All same shape, can stack normally
                            obs[key] = torch.stack(obs_list).to(dtype=dtype)
                        else:
                            # Different shapes means the batch is corrupted for learning.
                            # Silently repeating the first element poisons training and can look like "instability".
                            raise ValueError(
                                f"Variable shapes detected for obs key '{key}': {shapes[:10]} "
                                f"(showing up to 10). Fix upstream observation generation or add explicit padding."
                            )
                    else:
                        obs[key] = torch.empty(0).to(dtype=dtype)
                else:
                    t = torch.from_numpy(batch["obs"][key]).to(dtype=dtype)
                    if pin:
                        t = t.pin_memory()
                    obs[key] = t

                # Same for next_obs
                if batch["next_obs"][key].dtype == object:
                    next_obs_list = []
                    for item in batch["next_obs"][key]:
                        if isinstance(item, np.ndarray):
                            next_obs_list.append(torch.from_numpy(item))
                        elif hasattr(item, "detach"):  # Already a tensor
                            next_obs_list.append(item)
                        else:
                            next_obs_list.append(torch.tensor(item))

                    # Check if all tensors have the same shape
                    if len(next_obs_list) > 0:
                        shapes = [t.shape for t in next_obs_list]
                        if all(s == shapes[0] for s in shapes):
                            # All same shape, can stack normally
                            next_obs[key] = torch.stack(next_obs_list).to(dtype=dtype)
                        else:
                            raise ValueError(
                                f"Variable shapes detected for next_obs key '{key}': {shapes[:10]} "
                                f"(showing up to 10). Fix upstream observation generation or add explicit padding."
                            )
                    else:
                        next_obs[key] = torch.empty(0).to(dtype=dtype)
                else:
                    t = torch.from_numpy(batch["next_obs"][key]).to(dtype=dtype)
                    if pin:
                        t = t.pin_memory()
                    next_obs[key] = t

                if device is not None:
                    obs[key] = obs[key].to(device)
                    next_obs[key] = next_obs[key].to(device)
        else:
            # Simple observations (MLP)
            obs = torch.from_numpy(batch["obs"]).to(dtype=dtype)
            next_obs = torch.from_numpy(batch["next_obs"]).to(dtype=dtype)
            if pin:
                obs = obs.pin_memory()
                next_obs = next_obs.pin_memory()
            if device is not None:
                obs = obs.to(device)
                next_obs = next_obs.to(device)

        # Handle actions - might be an object array
        if batch["action"].dtype == object:
            action_list = []
            for item in batch["action"]:
                if isinstance(item, np.ndarray):
                    action_list.append(torch.from_numpy(item))
                elif hasattr(item, "detach"):  # Already a tensor
                    action_list.append(item)
                else:
                    action_list.append(torch.tensor(item))

            # Check if all tensors have the same shape
            if len(action_list) > 0:
                shapes = [t.shape for t in action_list]
                if all(s == shapes[0] for s in shapes):
                    # All same shape, can stack normally
                    actions = torch.stack(action_list).to(dtype=dtype)
                else:
                    # Different shapes - this shouldn't happen for actions but handle it
                    print(f"Warning: Variable action shapes detected: {shapes[:5]}...")
                    actions = torch.stack(action_list).to(dtype=dtype)  # This will fail, but that's expected
            else:
                actions = torch.empty(0).to(dtype=dtype)
        else:
            actions = torch.from_numpy(batch["action"]).to(dtype=dtype)
            if pin:
                actions = actions.pin_memory()

        rewards = torch.from_numpy(batch["reward"]).to(dtype=dtype)
        dones = torch.from_numpy(batch["done"]).to(dtype=dtype)
        truncateds = torch.from_numpy(batch["truncated"]).to(dtype=dtype)
        if pin:
            rewards = rewards.pin_memory()
            dones = dones.pin_memory()
            truncateds = truncateds.pin_memory()

        if device is not None:
            non_block = True
            actions = actions.to(device, non_blocking=non_block)
            rewards = rewards.to(device, non_blocking=non_block)
            dones = dones.to(device, non_blocking=non_block)
            truncateds = truncateds.to(device, non_blocking=non_block)

        return {
            "obs": obs,
            "action": actions,
            "reward": rewards,
            "next_obs": next_obs,
            "done": dones,
            "truncated": truncateds,
            "info": batch.get("info", [{}] * len(batch["reward"])),
        }

    def add(self, obs, action, reward, next_obs, done, truncated, **kwargs):
        # Put everything on the cpu
        obs = move_to_device(obs, "cpu")
        action = move_to_device(action, "cpu")
        reward = move_to_device(reward, "cpu")
        next_obs = move_to_device(next_obs, "cpu")
        done = move_to_device(done, "cpu")
        truncated = move_to_device(truncated, "cpu")

        self._add(obs=obs, action=action, reward=reward, next_obs=next_obs, done=done, truncated=truncated, **kwargs)

    @abc.abstractmethod
    def __len__(self):
        pass

    @abc.abstractmethod
    def size(self):
        pass

    @abc.abstractmethod
    def is_empty(self):
        pass

    @abc.abstractmethod
    def clear(self):
        pass

    def save_to_npz(self, save_path: str, save_images: bool = False, image_keys: List[str] = None):
        """
        Save the replay buffer to an npz file, organized by episodes.
        
        The saved file structure is:
        - episode_starts: array of starting indices for each episode
        - episode_lengths: array of length for each episode
        - episode_ids: array of episode IDs
        - episode_returns / episode_successes: per-episode return and success flag
        - For each data key (obs/*, next_obs/*, actions, rewards, etc.):
          The data is stored as a flat array, but can be reconstructed per-episode
          using episode_starts and episode_lengths.
        
        Args:
            save_path: Path to save the npz file (should end with .npz)
            save_images: If True, save raw image frames (can be large). If False, only save embeddings.
            image_keys: List of image keys to save (e.g., ['image', 'observation/image']). 
                       If None and save_images=True, saves all image-like keys found.
        """
        
        if save_images:
            logger.info("[ReplayBuffer.save_to_npz] save_images=True: Will save raw image frames (file may be large)")
        
        # Create directory if it doesn't exist
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        
        # Get all transitions
        transitions = self.get_all_transitions()
        
        if len(transitions) == 0:
            logger.warning("[ReplayBuffer.save_to_npz] Buffer is empty, nothing to save")
            return
        
        logger.info(f"[ReplayBuffer.save_to_npz] Saving {len(transitions)} transitions to {save_path}")
        
        # Group transitions by episode
        episodes = {}  # episode_id -> list of (original_idx, transition)
        for i, transition in enumerate(transitions):
            ep_id = transition.episode_id if transition.episode_id is not None else -1
            if ep_id not in episodes:
                episodes[ep_id] = []
            episodes[ep_id].append((i, transition))
        
        # Sort episodes by their first transition's index to maintain order
        sorted_episode_ids = sorted(episodes.keys(), key=lambda ep: episodes[ep][0][0])
        
        logger.info(f"[ReplayBuffer.save_to_npz] Found {len(sorted_episode_ids)} episodes")
        
        # Build episode metadata
        episode_starts = []
        episode_lengths = []
        episode_id_list = []
        episode_returns = []
        episode_successes = []
        
        # Organize data by keys (flat arrays, but in episode order)
        data_dict = {}
        current_idx = 0
        
        for ep_id in sorted_episode_ids:
            ep_transitions = episodes[ep_id]
            # Sort by step_in_episode within each episode
            ep_transitions.sort(key=lambda x: x[1].step_in_episode if x[1].step_in_episode is not None else x[0])
            
            episode_starts.append(current_idx)
            episode_lengths.append(len(ep_transitions))
            episode_id_list.append(ep_id)
            
            # Calculate episode return and success
            ep_return = sum(t.reward for _, t in ep_transitions)
            ep_success = any(t.done and not t.truncated for _, t in ep_transitions)
            # Also check info for success
            for _, t in ep_transitions:
                if t.info is not None and t.info.get("is_success", False):
                    ep_success = True
                    break
            
            episode_returns.append(ep_return)
            episode_successes.append(ep_success)
            
            # Add transitions for this episode
            for _, transition in ep_transitions:
                # Handle observations (dict format)
                if isinstance(transition.obs, dict):
                    for key, value in transition.obs.items():
                        # Skip image keys if save_images=False
                        if not save_images:
                            is_image_key = "image" in key.lower()
                            if is_image_key:
                                if isinstance(value, np.ndarray):
                                    if value.ndim >= 3 or (value.ndim == 2 and value.shape[0] > 100):
                                        continue
                        else:
                            if image_keys is not None and "image" in key.lower():
                                if not any(img_key in key for img_key in image_keys):
                                    continue
                        
                        obs_key = f"obs/{key}"
                        if obs_key not in data_dict:
                            data_dict[obs_key] = []
                        data_dict[obs_key].append(np.array(value))
                
                # Handle next_obs (dict format)
                if isinstance(transition.next_obs, dict):
                    for key, value in transition.next_obs.items():
                        if not save_images:
                            is_image_key = "image" in key.lower()
                            if is_image_key:
                                if isinstance(value, np.ndarray):
                                    if value.ndim >= 3 or (value.ndim == 2 and value.shape[0] > 100):
                                        continue
                        else:
                            if image_keys is not None and "image" in key.lower():
                                if not any(img_key in key for img_key in image_keys):
                                    continue
                        
                        next_obs_key = f"next_obs/{key}"
                        if next_obs_key not in data_dict:
                            data_dict[next_obs_key] = []
                        data_dict[next_obs_key].append(np.array(value))
                
                # Handle actions
                if "actions" not in data_dict:
                    data_dict["actions"] = []
                data_dict["actions"].append(np.array(transition.action))
                
                # Handle rewards
                if "rewards" not in data_dict:
                    data_dict["rewards"] = []
                data_dict["rewards"].append(float(transition.reward))
                
                # Handle dones
                if "dones" not in data_dict:
                    data_dict["dones"] = []
                data_dict["dones"].append(bool(transition.done))
                
                # Handle truncated
                if "truncated" not in data_dict:
                    data_dict["truncated"] = []
                data_dict["truncated"].append(bool(transition.truncated))
                
                # Handle step_in_episode
                if "step_in_episode" not in data_dict:
                    data_dict["step_in_episode"] = []
                data_dict["step_in_episode"].append(transition.step_in_episode if transition.step_in_episode is not None else -1)
                
                # Handle info dict if present
                if transition.info is not None and isinstance(transition.info, dict):
                    for key, value in transition.info.items():
                        info_key = f"info/{key}"
                        if info_key not in data_dict:
                            data_dict[info_key] = []
                        try:
                            data_dict[info_key].append(np.array(value))
                        except:
                            pass
                
                current_idx += 1
        
        # Convert lists to numpy arrays
        save_dict = {}
        
        # Add episode-level metadata
        save_dict["episode_starts"] = np.array(episode_starts, dtype=np.int64)
        save_dict["episode_lengths"] = np.array(episode_lengths, dtype=np.int64)
        save_dict["episode_ids"] = np.array(episode_id_list)
        save_dict["episode_returns"] = np.array(episode_returns, dtype=np.float32)
        save_dict["episode_successes"] = np.array(episode_successes, dtype=bool)
        
        # Add transition data
        for key, value_list in data_dict.items():
            try:
                save_dict[key] = np.array(value_list)
                logger.debug(f"[ReplayBuffer.save_to_npz] Saved {key} with shape {save_dict[key].shape}")
            except Exception as e:
                logger.warning(f"[ReplayBuffer.save_to_npz] Failed to convert {key} to numpy array: {e}")
        
        # Save to npz
        np.savez_compressed(save_path, **save_dict)
        
        # Log summary
        logger.info(f"[ReplayBuffer.save_to_npz] Successfully saved buffer to {save_path}")
        logger.info(f"  - Total transitions: {len(transitions)}")
        logger.info(f"  - Total episodes: {len(sorted_episode_ids)}")
        logger.info(f"  - Avg episode length: {np.mean(episode_lengths):.1f}")
        logger.info(f"  - Success rate: {np.mean(episode_successes) * 100:.1f}%")
        logger.info(f"  - Avg return: {np.mean(episode_returns):.4f}")
        
        # Log file size
        file_size_mb = os.path.getsize(save_path) / (1024 * 1024)
        logger.info(f"  - File size: {file_size_mb:.2f} MB")
