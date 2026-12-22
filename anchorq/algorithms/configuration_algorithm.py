import abc
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class BaseAlgorithmConfig(abc.ABC):
    """
    Base configuration for an algorithm.

    Runtime objects (env, actor, critic, buffer, logger) are attached after the
    config is built; ``create()`` then instantiates ``algorithm_class``.
    """

    # Runtime fields (set at runtime, not from config) - use Any to avoid Hydra validation
    env: Optional[Any] = None
    actor: Optional[Any] = None
    critic: Optional[Any] = None
    buffer: Optional[Any] = None
    logger: Optional[Any] = None

    @property
    def algorithm_class(self):
        # Import BaseAlgorithm here to avoid circular import
        from anchorq.algorithms import BaseAlgorithm

        return BaseAlgorithm

    def create(self):
        algorithm_class = self.algorithm_class
        if algorithm_class is None:
            raise ValueError(f"algorithm_class not defined for {self.__class__.__name__}")
        return algorithm_class(self)
