"""RoboTwin 2.0 benchmark for AnchorQ, DSRL and base pi0.5 evaluation.

The reinforcement-learning algorithms come from the ``anchorq`` package at the
repository root; this package owns the RoboTwin environment, the pi0.5 policy
adapter, the Cartesian anchors and the training and evaluation loops.
"""

from .config import ProtocolConfig, load_protocol
from .task_registry import TaskRegistry, TaskSpec, load_task_registry

__all__ = [
    "ProtocolConfig",
    "TaskRegistry",
    "TaskSpec",
    "load_protocol",
    "load_task_registry",
]

__version__ = "0.1.0"
