"""
DSRL Utility Functions

Helpers shared by the DSRL rollout and evaluation workers: the per-env action
queue used to execute pi0 action chunks one step at a time, and image resizing.
"""

from typing import Optional
import numpy as np
from PIL import Image


class ActionQueue:
    """
    Queue for managing action chunks in DSRL.

    Pi0 predicts chunks of actions (e.g., 10 steps), but we execute them
    one at a time. This queue manages the buffering.
    """

    def __init__(self, n_envs: int):
        """
        Initialize action queues.

        Args:
            n_envs: Number of parallel environments
        """
        self.n_envs = n_envs
        self.queues = [[] for _ in range(n_envs)]

    def add(self, env_idx: int, actions: np.ndarray):
        """
        Add actions to queue for specific environment.

        Args:
            env_idx: Environment index
            actions: np.ndarray of shape (action_len, action_dim) - action chunk
        """
        self.queues[env_idx].extend(list(actions))

    def pop(self, env_idx: int) -> Optional[np.ndarray]:
        """
        Pop next action from queue.

        Args:
            env_idx: Environment index

        Returns:
            action: np.ndarray of shape (action_dim,) or None if empty
        """
        if len(self.queues[env_idx]) > 0:
            return self.queues[env_idx].pop(0)
        return None

    def is_empty(self, env_idx: int) -> bool:
        """Check if queue is empty for given environment"""
        return len(self.queues[env_idx]) == 0

    def clear(self, env_idx: int):
        """Clear queue for specific environment"""
        self.queues[env_idx] = []


def resize_images(images: np.ndarray, target_size: int = 64) -> np.ndarray:
    """Resize images to target size"""
    B, H, W, C = images.shape
    if H == target_size and W == target_size:
        return images

    resized = []
    for img in images:
        pil_img = Image.fromarray(img)
        pil_img = pil_img.resize((target_size, target_size))
        resized.append(np.array(pil_img))
    return np.array(resized)
