from __future__ import annotations

import getpass
import os

import numpy as np
import pytest

from robotwin_benchmark.types import CAMERA_NAMES

# torch.optim imports torch._dynamo, whose cache-directory default calls
# getpass.getuser(). That raises when the suite runs under a uid without a passwd
# entry (for example ``docker run --user "$(id -u):$(id -g)"``), so name the user.
try:
    getpass.getuser()
except (KeyError, OSError):
    os.environ.setdefault("USER", "robotwin-tests")


class FakeObservationEncoder:
    embedding_dim = 6

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def encode(self, observations):
        self.batch_sizes.append(len(observations))
        encoded = []
        for observation in observations:
            camera_values = np.asarray(
                [
                    observation.images[name][0, 0, 0]
                    for name in CAMERA_NAMES
                ],
                dtype=np.float32,
            )
            encoded.append(
                {
                    "robot_state": np.ascontiguousarray(
                        observation.state,
                        dtype=np.float32,
                    ),
                    "dino_embedding": np.repeat(camera_values, 2),
                }
            )
        return encoded

    def metadata(self):
        return {
            "keys": ["robot_state", "dino_embedding"],
            "visual": {"embedding_dim": self.embedding_dim, "frozen": True},
            "robot_state": {"normalization": "fake-test-identity"},
        }


@pytest.fixture
def fake_observation_encoder() -> FakeObservationEncoder:
    return FakeObservationEncoder()
