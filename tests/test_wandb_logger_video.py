"""WandbLogger.log_video without moviepy: warn once and skip, never raise.

An evaluation video is logged at every evaluation; a missing optional dependency
must not end a long training run there. Metrics logging is unaffected.
"""

import sys
import warnings
from unittest import mock

import pytest
import torch

from anchorq.loggers.wandb_logger import WandbLogger


def _bare_logger():
    # Skip __init__ (it calls wandb.init); set only what log_video reads.
    logger = object.__new__(WandbLogger)
    logger._has_imported_moviepy = False
    logger._video_logging_disabled = False
    logger._step_tracker = None
    logger.prefix = None
    logger.logger = mock.Mock()
    return logger


def test_log_video_without_moviepy_warns_once_and_skips(monkeypatch):
    monkeypatch.setitem(sys.modules, "moviepy", None)  # makes `import moviepy` raise ImportError
    logger = _bare_logger()
    video = torch.zeros(1, 2, 3, 8, 8, dtype=torch.uint8)

    with pytest.warns(UserWarning, match="moviepy is not installed"):
        logger.log_video("eval_video", video=video, prefix="eval", fps=4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a second warning would raise here
        logger.log_video("eval_video", video=video, prefix="eval", fps=4)

    logger.logger.log.assert_not_called()


def test_log_video_still_rejects_bad_shapes(monkeypatch):
    monkeypatch.setitem(sys.modules, "moviepy", None)
    logger = _bare_logger()
    with pytest.raises(Exception, match="Wrong format"):
        logger.log_video("eval_video", video=torch.zeros(2, 3, 8, 8), prefix="eval")
