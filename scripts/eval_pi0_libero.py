#!/usr/bin/env python3
"""Zero-shot baseline eval of pi05-libero on LIBERO-90 tasks: no RL, no finetuning.

For each episode, run pi05.infer(obs, noise=None) to sample an action chunk,
execute the first ``replan_steps`` actions (FRS App. E.1: default 10), then
resample. This is the "defer to base policy" branch of the FRS MWE
(scripts/frs_libero_mwe.py) applied unconditionally.

Logs per-episode success + return + steps to W&B so the zero-shot pi0.5
baseline can be compared against the AnchorQ and DSRL runs. Example:

    python scripts/eval_pi0_libero.py --task-id 13 --seed 0 --num-episodes 20 \\
        --wandb-group pi05_zeroshot --wandb-name pi05_zeroshot_task13_seed0

The W&B entity defaults to $WANDB_ENTITY (or your W&B default entity) and the
project to $WANDB_PROJECT (or "anchorq"); pass --wandb-offline to log offline.
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from loguru import logger

from anchorq.envs.dsrl_env_wrappers import setup_libero_env
from anchorq.loggers.wandb_logger import WandbLogger
from anchorq.utils.pi0_integration import Pi0Wrapper


def run_episode(env, pi0: Pi0Wrapper, replan_steps: int, max_steps: int) -> dict:
    """Run one full episode with chunk-based pi0 execution."""
    obs, _ = env.reset()
    total_reward = 0.0
    success = False
    steps = 0
    while steps < max_steps:
        # Extract single-env obs (env is a SyncVectorEnv with n_envs=1).
        single_obs = {}
        for k, v in obs.items():
            if isinstance(v, np.ndarray):
                single_obs[k] = v[0]
            elif isinstance(v, (list, tuple)):
                single_obs[k] = v[0]
            else:
                single_obs[k] = v

        result = pi0.infer(single_obs, noise=None)
        chunk = np.asarray(result["actions"], dtype=np.float32)
        if chunk.ndim == 3 and chunk.shape[0] == 1:
            chunk = chunk[0]
        assert chunk.ndim == 2 and chunk.shape[-1] == 7, f"unexpected chunk shape {chunk.shape}"

        exec_len = min(replan_steps, len(chunk))
        for i in range(exec_len):
            action_batched = chunk[i][None, :]  # (1, 7) for vector env
            obs, reward, term, trunc, info = env.step(action_batched)
            total_reward += float(reward[0])
            steps += 1
            # 'success' key can come as bool or ndarray depending on wrapper depth
            done_flag = bool(term[0]) or bool(trunc[0])
            sf = info.get("success", info.get("is_success", False))
            if isinstance(sf, (list, np.ndarray)):
                sf = bool(sf[0])
            if sf:
                success = True
            if done_flag or steps >= max_steps or success:
                break
        if done_flag or success:
            break
    return {"success": success, "reward": total_reward, "steps": steps}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task-suite", default="libero_90")
    p.add_argument("--task-id", type=int, default=28)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--num-episodes", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--replan-steps", type=int, default=10,
                   help="FRS App. E.1 chunk execution horizon.")
    p.add_argument("--pi0-checkpoint",
                   default="gs://openpi-assets/checkpoints/pi05_libero")
    p.add_argument("--wandb-entity", default=None,
                   help="W&B entity (user or team). Default: unset, so W&B uses $WANDB_ENTITY "
                        "or the default entity of your API key.")
    p.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "anchorq"),
                   help="W&B project (default: $WANDB_PROJECT, else 'anchorq').")
    p.add_argument("--wandb-group", default=None,
                   help="W&B run group, e.g. one group per task split so all tasks and "
                        "seeds of a sweep are aggregated together.")
    p.add_argument("--wandb-name", default=None)
    p.add_argument("--wandb-offline", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    if args.wandb_name is None:
        args.wandb_name = (
            f"libero_task{args.task_id}_pi05_eval_seed{args.seed}"
        )

    wandb_logger = WandbLogger(
        exp_name=args.wandb_name,
        offline=args.wandb_offline,
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=args.wandb_group,
        log_dir=f"logs/wandb/pi05_eval_{args.wandb_name}",
        prefix="eval",
    )
    wandb_logger.log_hparams(vars(args))

    logger.info(f"Loading pi05 from {args.pi0_checkpoint} on {args.device}")
    t0 = time.perf_counter()
    pi0 = Pi0Wrapper(args.pi0_checkpoint, device=args.device)
    logger.info(f"pi05 loaded in {time.perf_counter() - t0:.1f}s "
                f"(action_horizon={pi0.action_horizon})")

    env, _ = setup_libero_env(
        task_suite_name=args.task_suite,
        task_id=args.task_id,
        n_envs=1,
        seed=args.seed,
        max_episode_steps=args.max_steps,
        use_discrete_actions=False,   # continuous 7-D so we can feed pi0 actions directly
    )

    successes = 0
    rewards = []
    steps_list = []
    for i in range(args.num_episodes):
        t_ep = time.perf_counter()
        ep = run_episode(env, pi0, replan_steps=args.replan_steps, max_steps=args.max_steps)
        successes += int(ep["success"])
        rewards.append(ep["reward"])
        steps_list.append(ep["steps"])
        wandb_logger.log(
            {
                "episode": i,
                "success": int(ep["success"]),
                "ep_reward": ep["reward"],
                "ep_steps": ep["steps"],
                "elapsed_s": time.perf_counter() - t_ep,
            },
            step=i,
        )
        logger.info(
            f"episode {i + 1}/{args.num_episodes}: "
            f"success={ep['success']}  reward={ep['reward']:.1f}  "
            f"steps={ep['steps']}  ({time.perf_counter() - t_ep:.1f}s)"
        )

    summary = {
        "success_rate": successes / args.num_episodes,
        "num_successes": successes,
        "num_episodes": args.num_episodes,
        "avg_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "avg_steps": float(np.mean(steps_list)),
    }
    logger.info(f"summary: {summary}")
    wandb_logger.log(summary, step=args.num_episodes)
    wandb_logger.finish()
    env.close()


if __name__ == "__main__":
    main()
