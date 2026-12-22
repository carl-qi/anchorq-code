"""Console/file logging setup (loguru)."""

from __future__ import annotations

import os
import sys
from typing import Optional

from loguru import logger as _logger


def get_rank() -> int:
    """Process rank from the usual launcher environment variables (0 when not distributed)."""
    for key in ("LOCAL_RANK", "RANK"):
        if key in os.environ:
            return int(os.environ[key])
    return 0


def is_rank_0() -> bool:
    return get_rank() == 0


def get_logger():
    """Return the shared loguru logger."""
    return _logger


def setup_loguru_logging(log_level: str = "INFO", output_dir: Optional[str] = None) -> None:
    """Configure loguru for stderr and, optionally, ``<output_dir>/training.log``."""
    try:
        _logger.level("DEBUG2", no=8, color="<dim><cyan>")
    except (TypeError, ValueError):
        pass  # level already registered

    _logger.remove()
    level = log_level.upper()
    _logger.add(
        sys.stderr,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | <level>{message}</level>"
        ),
        level=level,
        colorize=True,
    )
    if output_dir and is_rank_0():
        os.makedirs(output_dir, exist_ok=True)
        _logger.add(
            os.path.join(output_dir, "training.log"),
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}\n",
            level=level,
            rotation="10 MB",
            retention="7 days",
            encoding="utf-8",
        )
