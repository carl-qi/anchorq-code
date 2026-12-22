#!/usr/bin/env python3
"""Evaluate a saved FRS candidate-Q (AnchorQ) checkpoint.

Loads the pickled critic ensemble (``critics.pt``) from a checkpoint directory
written by ``scripts/train.py`` and runs ``EvaluationWorker`` with an actor built
from the current ``online_algorithm`` settings.

Checkpoints store whole pickled modules (``BaseAlgorithm.save`` -> ``torch.save``
of the object), so the critic architecture is recovered from the file itself and
does not have to be re-derived from the config.

Checkpoints live under ``outputs/<run>/checkpoints/<rollout_step>`` (plus
``final``), where ``<rollout_step>`` counts outer decisions. The directory name is
used to recover rollout-step-dependent settings such as an annealed particle
sigma; for ``final`` pass ``+eval.checkpoint_rollout_step=<outer decisions>``.

Usage (from repo root). To reproduce the training run's settings, point Hydra
at the run's saved config:

    uv run python scripts/eval_frs_candidate_q.py \\
        --config-path=$PWD/outputs/<run>/.hydra \\
        --config-name=config \\
        training.load_dir=outputs/<run>/checkpoints/<rollout_step> \\
        eval.eval_num_episodes=25

The actor settings (particle tilt, adaptive beta/sigma, sigma annealing) are read
from the config, so the run's saved config reproduces the training-time policy
exactly.
"""

import os

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import json

import torch
from hydra import main as hydra_main
from hydra.core.hydra_config import HydraConfig
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from rich import print as rprint

from anchorq.modules.frs_candidate_q import (
    FRSCandidateActor,
)
from anchorq.modules.frs_candidate_q.checkpoint_eval import (
    build_checkpoint_actor,
)
from anchorq.rollouts.evaluation_worker import EvaluationWorker
from anchorq.utils.training_utils import setup_training

# Value of the overrides a paper preset (anchorq/configs/experiment/) leaves to
# the command line: env.task_id, training.seed and the hard-10 demo stem.
REQUIRED = "REQUIRED"


def _check_preset_overrides(cfg: DictConfig) -> None:
    """Fail fast on a DSRL preset and on a value that a paper preset leaves to the
    command line but the command line did not set (as scripts/train.py does,
    without its check that the demo file exists)."""
    choices = HydraConfig.get().runtime.choices if HydraConfig.initialized() else {}
    preset = choices.get("experiment")
    if preset is not None and str(preset).startswith("dsrl_"):
        raise ValueError(
            f"+experiment={preset} is a DSRL preset; this script evaluates AnchorQ "
            "checkpoints (the anchorq_* presets)."
        )

    def required(node, prefix=""):
        if isinstance(node, dict):
            for key, value in node.items():
                yield from required(value, f"{prefix}{key}.")
        elif node == REQUIRED:
            yield prefix[:-1]

    unset = sorted(set(required(OmegaConf.to_container(cfg))) | OmegaConf.missing_keys(cfg))
    if unset:
        raise ValueError(
            f"required config values are not set: {', '.join(unset)}. Pass the values "
            "of the training run, e.g. env.task_id=79 training.seed=0; "
            "training.warmstart_demo_path is the stem of the run's demo (its metadata "
            "sets env.discrete_step_scale and env.pi0_replan_steps), e.g. "
            "outputs/frs_mwe/demos/task3_ep0."
        )


def _load_critics(load_dir: str, device):
    """Load the pickled critic ensemble saved by ``BaseAlgorithm.save``."""
    path = os.path.join(load_dir, "critics.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No critics.pt under {load_dir!r}. Point training.load_dir at a "
            "checkpoint directory (e.g. outputs/<run>/checkpoints/final)."
        )
    critics = torch.load(path, map_location="cpu", weights_only=False)
    critics = critics.to(device)
    critics.eval()
    step = None
    state_path = os.path.join(load_dir, "training_state.json")
    if os.path.exists(state_path):
        with open(state_path) as handle:
            step = json.load(handle).get("step")
    return critics, step


@hydra_main(
    version_base=None,
    config_path="../anchorq/configs",
    config_name="libero_online_rl_frs_candidate_q",
)
def main(cfg: DictConfig):
    _check_preset_overrides(cfg)
    OmegaConf.resolve(cfg)

    load_dir = OmegaConf.select(cfg, "training.load_dir", default=None)
    if load_dir is None:
        raise ValueError(
            "training.load_dir is required: this script only evaluates an "
            "existing checkpoint."
        )

    # num_rollouts=0 keeps setup_training from building any training machinery;
    # we only need the env, the DINO/featurizer stack, and the eval env.
    cfg.training.num_rollouts = 0
    components = setup_training(cfg)
    cfg = components.cfg
    device = components.device

    critics, step = _load_critics(load_dir, device)
    logger.info(f"Loaded critics from {load_dir} (training step {step})")

    online_cfg = cfg.online_algorithm
    num_actions = int(
        (
            components.env.single_action_space
            if hasattr(components.env, "single_action_space")
            else components.env.action_space
        ).n
    )

    mode = str(online_cfg.particle_mode).lower()
    if mode == "none" or int(online_cfg.particle_count) <= 0:
        actor = FRSCandidateActor(
            critics,
            num_actions=num_actions,
            # Vector actions, so the executed noise is recorded/labelled as it
            # is for the particle actor.
            emit_noise_vector=True,
        ).to(device)
        rprint("[bold]eval policy:[/bold] untilted argmax over candidate centers")
    else:
        # Recover adaptive beta/sigma and the remaining inference settings too.
        # training_state.json contains optimizer updates, not rollout decisions.
        checkpoint_name = os.path.basename(os.path.normpath(load_dir))
        rollout_step = (
            int(checkpoint_name)
            if checkpoint_name.isdigit()
            else int(OmegaConf.select(cfg, "eval.checkpoint_rollout_step", default=0))
        )
        if (
            float(online_cfg.get("particle_sigma_start", -1)) >= 0
            and int(online_cfg.get("particle_sigma_anneal_steps", 0)) > 0
            and checkpoint_name == "final"
            and rollout_step == 0
        ):
            raise ValueError(
                "A final checkpoint with annealed sigma needs "
                "+eval.checkpoint_rollout_step=<outer decisions>."
            )
        actor = build_checkpoint_actor(
            critics,
            online_cfg,
            num_actions=num_actions,
            rollout_step=rollout_step,
        ).to(device)
        rprint(
            f"[bold]eval policy:[/bold] particle {mode} "
            f"M={online_cfg.particle_count} sigma={online_cfg.particle_sigma} "
            f"T={online_cfg.particle_temperature} "
            f"({num_actions} x {int(online_cfg.particle_count) + 1} scored/decision)"
        )
    actor.eval()

    worker = EvaluationWorker(
        eval_env=components.eval_env,
        device=device,
        num_episodes=cfg.eval.eval_num_episodes,
        record_video=cfg.eval.eval_record_video,
        logger=components.wandb_logger,
    )

    rprint("=" * 50)
    metrics = worker.run(actor)
    rprint("=" * 50)
    for key in sorted(metrics):
        rprint(f"  {key}: {metrics[key]}")

    if components.wandb_logger is not None:
        components.wandb_logger.log(metrics, prefix="eval_only")
        components.wandb_logger.finish()
    return metrics


if __name__ == "__main__":
    main()
