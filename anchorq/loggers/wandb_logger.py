# Adapted from the W&B logger of TorchRL (https://github.com/pytorch/rl), whose
# notice follows:
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
import warnings
from typing import Optional, List, Dict

from torch import Tensor

from .logger import Logger
from .step_tracker import (
    StepTracker,
    GRADIENT_STEP_KEY,
    TOTAL_ENV_STEPS_KEY,
    TOTAL_CHUNK_STEPS_KEY,
)


try:
    import wandb

    _has_wandb = True
except ImportError:
    _has_wandb = False


class WandbLogger(Logger):
    """Wrapper for the wandb logger.

    Args:
        exp_name (str): The name of the experiment (the W&B run name).
        offline (bool): Log offline (``WANDB_MODE=dryrun``).
        project, entity, group: W&B project, entity and run group.
        log_dir (str): Local directory for the W&B run files.
        prefix (str): Default key prefix for logged metrics.
    """

    def __init__(
        self,
        exp_name: str,
        offline: bool = False,
        project: str = None,
        log_dir: str = None,
        prefix: str = None,
        entity: str = None,
        group: str = None,
    ) -> None:
        if not _has_wandb:
            raise ImportError("WandB is not installed")

        self.offline = offline
        self.project = project
        self.entity = entity
        self.group = group

        base_kwargs = {
            "dir": log_dir,
            "id": None,
            "project": project,
            **({"entity": entity} if entity is not None else {}),
        }
        if group is not None:
            base_kwargs["group"] = group
        base_kwargs["name"] = exp_name
        self._wandb_kwargs = base_kwargs
        super().__init__(exp_name=exp_name, log_dir=log_dir, prefix=prefix)
        if self.offline:
            os.environ["WANDB_MODE"] = "dryrun"

        self._has_imported_moviepy = False
        self._video_logging_disabled = False

        # StepTracker is attached by the runner via ``set_step_tracker``.
        # When set, every log call carries snapshots of all three counters as
        # scalars so wandb can plot any metric against any counter.
        self._step_tracker: Optional[StepTracker] = None

        self.initialize()

    def initialize(self) -> None:
        """
        Initialize the wandb logger.
        """
        if self.offline:
            os.environ["WANDB_MODE"] = "dryrun"

        if not _has_wandb:
            raise ImportError("Wandb is not installed")
        # Newer wandb versions look for the git repository from ``dir`` first and
        # warn "git root ... does not exist" if it has not been created yet (the
        # commit is still recorded, from the working directory).
        if self._wandb_kwargs.get("dir"):
            os.makedirs(self._wandb_kwargs["dir"], exist_ok=True)
        self.logger = wandb.init(**self._wandb_kwargs)

        # Every log call carries snapshots of gradient_step, total_env_steps,
        # and total_chunk_steps (see StepTracker). Pin the default x-axis to
        # gradient_step; the other two are declared so wandb also indexes
        # them and you can switch the x-axis in the UI.
        self.logger.define_metric(GRADIENT_STEP_KEY)
        self.logger.define_metric(TOTAL_ENV_STEPS_KEY)
        self.logger.define_metric(TOTAL_CHUNK_STEPS_KEY)
        self.logger.define_metric("*", step_metric=GRADIENT_STEP_KEY)

    def set_step_tracker(self, tracker: StepTracker) -> None:
        """Attach a shared StepTracker whose snapshot is stamped onto every log."""
        self._step_tracker = tracker

    def _tracker_snapshot(self) -> dict:
        if self._step_tracker is None:
            return {}
        return self._step_tracker.snapshot()

    def log_video(
        self,
        name: str,
        video: Tensor,
        step: Optional[int] = None,
        prefix: str = None,
        **kwargs,
    ) -> None:
        """Log videos inputs to wandb.

        Args:
            name (str): The name of the video.
            video (Tensor): The video to be logged, shaped (N, T, C, H, W).
            step: Ignored; the x-axis is driven by the StepTracker snapshot
                attached to each log payload (see ``initialize``).
            **kwargs: 'format' (default 'mp4') and 'fps' (default 6). Other
                kwargs are ignored.
        """
        # check for correct format of the video tensor ((N), T, C, H, W)
        # check that the color channel (C) is either 1 or 3
        if video.dim() != 5 or video.size(dim=2) not in {1, 3}:
            raise Exception("Wrong format of the video tensor. Should be ((N), T, C, H, W)")
        if self._video_logging_disabled:
            return
        if not self._has_imported_moviepy:
            try:
                import moviepy  # noqa

                self._has_imported_moviepy = True
            except ImportError:
                # wandb.Video needs moviepy. Without it, skip videos instead of ending a
                # long training run at its first evaluation; metrics are still logged.
                warnings.warn(
                    "moviepy is not installed, so evaluation videos are not logged to W&B "
                    "(moviepy is a dependency in pyproject.toml; reinstall with `uv sync`).",
                    stacklevel=2,
                )
                self._video_logging_disabled = True
                return
        fps = kwargs.pop("fps", 6)
        fmt = kwargs.pop("format", "mp4")
        # Handle prefix
        if prefix is None:
            prefix = self.prefix

        data = {f"{prefix}/{name}": wandb.Video(video, fps=fps, format=fmt), **self._tracker_snapshot()}
        self.logger.log(data)

    def log_dict(self, dictionary: dict, step: Optional[int] = None, prefix: str = None, **kwargs) -> None:
        # rename the keys of the dictionary to include the prefix. `step` is
        # ignored; x-axis is driven by the StepTracker snapshot instead.
        if prefix is None:
            prefix = self.prefix
        dictionary = {f"{prefix}/{k}": v for k, v in dictionary.items()}
        dictionary.update(self._tracker_snapshot())
        self.logger.log(dictionary, **kwargs)

    def log_hparams(self, cfg: dict) -> None:
        """Logs the hyperparameters of the experiment.

        Args:
            cfg (DictConfig): The configuration of the experiment.

        """
        self.logger.config.update(cfg, allow_val_change=True)

    def log_artifact(
        self,
        path: str,
        name: Optional[str] = None,
        type: str = "checkpoint",
        metadata: Optional[Dict] = None,
        aliases: Optional[List[str]] = None,
    ) -> None:
        """Log a file or directory as a W&B artifact.

        Args:
            path: File or directory to log.
            name: Optional artifact name; defaults to exp_name + basename.
            type: Artifact type, defaults to "checkpoint".
            metadata: Optional metadata dict.
            aliases: Optional list of aliases (e.g., ["latest", "final"]).
        """
        if not os.path.exists(path):
            warnings.warn(f"Artifact path does not exist: {path}. Skipping.")
            return

        base_name = os.path.basename(path.rstrip("/"))
        # W&B rejects artifact names longer than 128 characters.
        artifact_name = name if name is not None else f"{self.exp_name}-{base_name}"
        artifact = wandb.Artifact(name=artifact_name, type=type, metadata=metadata or {})

        if os.path.isdir(path):
            artifact.add_dir(path)
        else:
            artifact.add_file(path)

        if aliases is None:
            aliases = ["latest"]

        # Log the artifact to the current run
        self.logger.log_artifact(artifact, aliases=aliases)

    def finish(self) -> None:
        """Finalize/close the current W&B run."""
        try:
            if hasattr(self, "logger") and hasattr(self.logger, "finish"):
                self.logger.finish()
            else:
                wandb.finish()
        except Exception:
            try:
                wandb.finish()
            except Exception:
                pass
