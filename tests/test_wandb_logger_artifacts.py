"""WandbLogger.log_artifact: the artifact gets the name it is given.

W&B rejects artifact names longer than 128 characters. The runner names a
checkpoint artifact ``<exp_name>-<tag>``; prefixing that with the run name a
second time made the names of long runs too long, and their checkpoints were
never uploaded.
"""

from unittest import mock

from anchorq.loggers import wandb_logger as wandb_logger_module
from anchorq.loggers.wandb_logger import WandbLogger

# The longest run name the launcher makes, with the timestamp the entry scripts add.
LONG_EXP_NAME = "anchorq_libero15_t81_s3_2026-12-16_16-40-18"


def _bare_logger(exp_name):
    # Skip __init__ (it calls wandb.init); set only what log_artifact reads.
    logger = object.__new__(WandbLogger)
    logger.exp_name = exp_name
    logger.logger = mock.Mock()
    return logger


def test_log_artifact_uses_the_given_name(tmp_path, monkeypatch):
    names = []
    monkeypatch.setattr(wandb_logger_module.wandb, "Artifact", lambda name, **kwargs: names.append(name) or mock.Mock())
    checkpoint = tmp_path / "interrupted"
    checkpoint.mkdir()
    logger = _bare_logger(LONG_EXP_NAME)

    logger.log_artifact(path=str(checkpoint), name=f"{LONG_EXP_NAME}-interrupted")
    logger.log_artifact(path=str(checkpoint))  # no name: <exp_name>-<basename>

    assert names == [f"{LONG_EXP_NAME}-interrupted"] * 2
    assert max(len(name) for name in names) <= 128
    assert logger.logger.log_artifact.call_count == 2
