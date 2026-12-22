"""Helpers for turning Hydra configs into dataclasses."""

from __future__ import annotations

from typing import Type, TypeVar

from omegaconf import DictConfig, OmegaConf

from anchorq.utils.logging_utils import is_rank_0

T = TypeVar("T")


def display_config(cfg) -> None:
    """Pretty-print a config (rank 0 only)."""
    if not is_rank_0():
        return
    try:
        from rich.console import Console

        Console().print(cfg)
    except ImportError:  # rich is optional
        print(cfg)


def convert_hydra_to_dataclass(cfg: DictConfig, dataclass_type: Type[T]) -> T:
    """Resolve a Hydra ``DictConfig`` and build ``dataclass_type(**cfg)``."""
    if OmegaConf.is_struct(cfg):
        cfg_dict = OmegaConf.to_container(cfg, resolve=True, structured_config_mode="convert")
    else:
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    return dataclass_type(**cfg_dict)
