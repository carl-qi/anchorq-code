"""
Transition-level transforms for modifying individual transitions.

These transforms operate on single Transition objects and can be applied
during sampling to modify rewards, observations, or other transition data.
"""

from anchorq.buffers.base_replay_buffer import Transition


class TransitionTransform:
    """
    Base class for transforms that operate on individual transitions.
    This is more flexible than batch-level transforms.
    """

    def __call__(self, transition: Transition) -> Transition:
        """Apply transform to a single transition."""
        raise NotImplementedError

    # By default, transforms do not support batched input
    supports_batch = False


class SuccessBonusTransform(TransitionTransform):
    """
    Transform that adds a bonus reward to successful episodes.

    The bonus is added to every transition with ``done=True`` (episode termination).
    """

    def __init__(self, bonus_value: float = 10.0, debug: bool = False):
        """
        Args:
            bonus_value: Bonus reward to add to successful episodes
            debug: Whether to print debug information about reward transformations
        """
        self.bonus_value = bonus_value
        self.debug = debug

    def __call__(self, transition: Transition) -> Transition:
        """
        Add success bonus to successful episodes.

        Args:
            transition: Input transition

        Returns:
            Modified transition with success bonus
        """
        # Add bonus to successful episodes (done=True)
        if transition.done:
            new_reward = transition.reward + self.bonus_value
            if self.debug:
                print(
                    f"SuccessBonusTransform: original_reward={transition.reward}, bonus={self.bonus_value}, new_reward={new_reward}"
                )
        else:
            new_reward = transition.reward

        # Create new transition with modified reward using replace helper
        return transition.replace(reward=new_reward)

    # This transform can be applied in batch by falling back to per-transition
    supports_batch = False

    def __repr__(self):
        return f"SuccessBonusTransform(bonus_value={self.bonus_value}, debug={self.debug})"
