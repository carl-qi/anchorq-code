"""Observation wrappers for generic Gymnasium environments."""

import gymnasium as gym


class FlatToDictObsWrapper(gym.ObservationWrapper):
    """
    Wraps a flat observation (e.g., np.ndarray) into a dict observation
    with key 'state'.
    """

    def __init__(self, env):
        super().__init__(env)
        # The new observation space is a Dict with a single key
        self.observation_space = gym.spaces.Dict({"state": env.observation_space})

    def observation(self, obs):
        return {"state": obs}
