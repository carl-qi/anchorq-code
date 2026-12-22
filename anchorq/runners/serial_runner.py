import csv
import os
from datetime import datetime, timezone

import gymnasium as gym
from tqdm import tqdm
from loguru import logger as loguru_logger
import numpy as np

from anchorq.buffers.replay_buffer import ReplayBuffer
from anchorq.algorithms.modeling_algorithm import BaseAlgorithm
from anchorq.rollouts.rollout_worker import RolloutWorker
from anchorq.rollouts.dsrl_rollout_worker import DSRLRolloutWorker
from anchorq.modules.base.modeling_actor import BaseActor
from anchorq.loggers.logger import Logger
from anchorq.loggers.step_tracker import StepTracker
from anchorq.rollouts.evaluation_worker import EvaluationWorker

# Columns of the evaluations file (``SerialRunner(evaluations_path=...)``), which
# scripts/export_local_curves.py reads. ``decision`` is the outer-decision
# counter at the evaluation (``total_env_steps``, logged to W&B as
# ``train/total_chunk_steps``); ``time`` is the UTC time the evaluation ended.
EVALUATION_COLUMNS = ("decision", "success_rate", "avg_reward", "avg_steps", "time")
_EVALUATIONS_HEADER = ",".join(EVALUATION_COLUMNS) + "\n"


class SerialRunner:
    """
    A runner that runs the environment and collects data and sends it to the buffer.
    """

    def __init__(
        self,
        env: gym.Env,
        eval_env: gym.Env,
        algorithm: BaseAlgorithm,
        buffer: ReplayBuffer,
        actor: BaseAlgorithm,
        rollout_worker: RolloutWorker,
        num_rollouts: int = 1000,
        eval_freq: int = 250,
        logger: Logger = None,
        eval_kwargs: dict = None,
        save_dir: str = None,
        save_interval: int = None,
        # logging.log_checkpoint_artifacts: also upload every saved checkpoint
        # to the logger as an artifact (about 0.2 GB each with W&B).
        log_checkpoint_artifacts: bool = False,
        # One CSV row per evaluation (EVALUATION_COLUMNS); None writes no file.
        evaluations_path: str | None = None,
        evaluation_worker_class: type[EvaluationWorker] = None,
        eval_at_episode_boundary: bool = False,
        eval_on_first_step: bool = False,
        # Buffer saving options
        save_buffer_on_exit: bool = False,
        save_buffer_every: int = 0,
        save_buffer_images: bool = False,
        save_buffer_image_keys: list = None,
        save_buffer_dir: str = "replay_buffers",
        train_after_episode: bool = False,
        warmstart_demo_path: str | None = None,
        # Optional handles for warmstart demo preprocessing: if the online obs
        # replaces raw images with DINO embeddings, we need to embed the demo
        # images the same way before storing them in the buffer.
        dinov2_model=None,
        dinov2_processor=None,
        dino_image_keys: list | None = None,
        # Optional handle to pi0Wrapper. The DSRL rollout worker adds a
        # ``vlm_features`` observation (pi0's VLM prefix feature), so the demo
        # obs -- which only has raw images / state / dino_embedding -- needs the
        # same features computed at load time or a replay batch that mixes demo
        # and online transitions has ragged keys and crashes in
        # ``batch_transitions``.
        pi0_wrapper=None,
        # FRSCandidateQ only: rebuild the state-conditioned FRS candidate bank
        # for every warmstart-demo observation (demo files do not store it).
        # See ``_rebuild_demo_candidate_banks``.
        warmstart_rebuild_candidate_bank: bool = False,
        # training.warmstart_reward_offset: None derives the demo reward shift
        # from the demo's reward_convention; a number is added to every demo
        # reward as is. See ``_warmstart_reward_offset``.
        warmstart_reward_offset: float | None = None,
    ):
        """
        Args:
            env: Training environment
            eval_env: Evaluation environment (may be the same object as env)
            algorithm: RL algorithm
            buffer: Replay buffer
            actor: Actor model
            rollout_worker: Rollout worker for data collection
            num_rollouts: Maximum number of outer environment steps (rollout_worker "total_steps")
            eval_freq: Evaluate every N steps (will wait for episode boundary if eval_at_episode_boundary=True)
            logger: Logger instance
            eval_kwargs: Additional evaluation kwargs
            save_dir: Directory for checkpoints
            save_interval: Save checkpoint every N steps
            log_checkpoint_artifacts: Also log every saved checkpoint as an artifact
                                      of the logger (W&B upload); off by default
            evaluations_path: CSV file that gets one row per evaluation
                              (EVALUATION_COLUMNS), started anew by run(); the
                              entry scripts first move an earlier attempt's file
                              away (training_utils.start_run_record). None
                              writes no file
            evaluation_worker_class: Custom evaluation worker class
            eval_at_episode_boundary: If True, only evaluate when an episode completes,
                                      so evaluation never interrupts a training trajectory.
                                      When eval_env is the same object as env, this is automatically enabled.
            eval_on_first_step: If True, run evaluation before any training begins (at step 0).
        """
        self.env = env
        self.eval_env = eval_env
        self.algorithm = algorithm
        self.buffer = buffer
        self.actor = actor
        self.rollout_worker = rollout_worker
        self.num_rollouts = num_rollouts
        self.eval_freq = eval_freq
        self.logger = logger

        # Evaluation settings
        self.eval_kwargs = eval_kwargs or {}

        # If eval_env is the same object as env, force episode boundary evaluation
        # to avoid interrupting ongoing trajectories
        self.eval_at_episode_boundary = eval_at_episode_boundary or (eval_env is env)
        if self.eval_at_episode_boundary:
            print("Evaluation will only occur at episode boundaries (eval_at_episode_boundary=True)")

        # Whether to run evaluation before any training begins
        self.eval_on_first_step = eval_on_first_step

        # Track if evaluation is pending (waiting for episode boundary)
        self._eval_pending = False

        # Checkpointing settings
        self.save_dir = save_dir
        self.save_interval = save_interval
        self.log_checkpoint_artifacts = bool(log_checkpoint_artifacts)
        self.evaluations_path = evaluations_path
        if self.save_dir is not None:
            os.makedirs(self.save_dir, exist_ok=True)
        # Buffer saving settings
        self.save_buffer_on_exit = save_buffer_on_exit
        self.save_buffer_every = save_buffer_every
        self.save_buffer_images = save_buffer_images
        self.save_buffer_image_keys = save_buffer_image_keys or ["image"]
        self.save_buffer_dir = save_buffer_dir
        self._last_buffer_save_steps = 0
        self.train_after_episode = train_after_episode

        if self.save_buffer_on_exit or self.save_buffer_every > 0:
            os.makedirs(self.save_buffer_dir, exist_ok=True)
            loguru_logger.info(f"Buffer saving enabled: on_exit={save_buffer_on_exit}, every={save_buffer_every} steps")
        if self.train_after_episode:
            loguru_logger.info("Training is enabled only after episode completion.")

        self.warmstart_demo_path = warmstart_demo_path
        self._dinov2_model = dinov2_model
        self._dinov2_processor = dinov2_processor
        self._dino_image_keys = dino_image_keys or ["observation/image"]
        self._pi0_wrapper = pi0_wrapper
        self._warmstart_rebuild_candidate_bank = bool(
            warmstart_rebuild_candidate_bank
        )
        if warmstart_reward_offset is not None:
            if isinstance(warmstart_reward_offset, bool) or not isinstance(
                warmstart_reward_offset, (int, float)
            ) or not np.isfinite(warmstart_reward_offset):
                raise ValueError(
                    "training.warmstart_reward_offset must be null or a finite number, "
                    f"got {warmstart_reward_offset!r}."
                )
            warmstart_reward_offset = float(warmstart_reward_offset)
        self.warmstart_reward_offset = warmstart_reward_offset

        # Initialize evaluation worker if a custom one is not provided
        if evaluation_worker_class is None:
            self.evaluation_worker = EvaluationWorker(
                eval_env=eval_env,
                device=rollout_worker.device,
                logger=logger,
                **self.eval_kwargs,
            )
        else:
            self.evaluation_worker = evaluation_worker_class(
                eval_env=eval_env,
                device=rollout_worker.device,
                logger=logger,
                **self.eval_kwargs,
            )

        # Episode tracking
        self.total_episodes_completed = 0
        self.previous_total_episodes = 0
        self.total_env_steps = 0

        # Shared step counters. gradient_step is bumped by the algorithm;
        # total_env_steps (real MuJoCo steps) and total_chunk_steps (outer
        # decisions) are bumped by this runner. Attached to the logger so
        # every log call carries all three, and shared with the algorithm so
        # bumps happen in place.
        self.step_tracker = StepTracker()
        if self.logger is not None and hasattr(self.logger, "set_step_tracker"):
            self.logger.set_step_tracker(self.step_tracker)
        if self.algorithm is not None and hasattr(self.algorithm, "set_step_tracker"):
            self.algorithm.set_step_tracker(self.step_tracker)

    def _rebuild_demo_candidate_banks(self, data, T: int):
        """Recover the FRS candidate bank for every demo observation.

        ``FRSCandidateQ`` learns ``Q(s, z)`` over full reversed-noise
        trajectories drawn from a state-conditioned bank. The teleop demos
        (``scripts/frs_libero_mwe.py --record-demo``) store a coarse
        ``discrete_idx`` per outer decision but not the bank. The bank is a
        deterministic function of the observation
        (``z_c = reverse_flow(s, reference(c))``), so it can be
        rebuilt offline by replaying each recorded demo observation through the
        *same* wrapper code the online env uses -- which is why this calls
        ``build_frs_candidate_bank_for_obs`` rather than re-deriving the
        reference-chunk math here.

        Returns ``(banks, next_banks, action_rows, keep)``:

        - ``banks`` / ``next_banks``: ``(T, |A|, H, D)`` float16, matching the
          observation-space dtype the online wrapper publishes.
        - ``action_rows``: ``(T, |A|)``-indexed coarse action per transition,
          remapped from the demo's recording layout into the current one.
        - ``keep``: bool mask of transitions that survived the remap.

        Returns ``None`` when the bank cannot be rebuilt (no discrete wrapper, no
        pi0, or the demo lacks pi0-formatted images), leaving the caller to skip
        the preload rather than silently training on a bankless transition.
        """
        import numpy as _np

        from anchorq.envs.discrete_action_wrapper import (
            find_frs_candidate_bank_wrapper,
        )

        wrapper = find_frs_candidate_bank_wrapper(self.env)
        if wrapper is None or not getattr(
            wrapper, "_frs_candidate_bank_enabled", False
        ):
            loguru_logger.warning(
                "warmstart: no FRS-candidate-bank env wrapper found; cannot "
                "rebuild demo candidate banks. Skipping preload."
            )
            return None
        required = ("obs.image", "obs.wrist_image", "obs.state")
        missing = [key for key in required if key not in data.files]
        if missing:
            loguru_logger.warning(
                f"warmstart: demo is missing {missing}; cannot rebuild FRS "
                "candidate banks. Skipping preload."
            )
            return None
        if "discrete_idx" not in data.files:
            loguru_logger.warning(
                "warmstart: demo has no discrete_idx; cannot map its actions "
                "onto the FRS candidate bank. Skipping preload."
            )
            return None

        num_actions = self._candidate_num_actions(wrapper)
        prompt = str(data["task_language"]) if "task_language" in data.files else ""

        # The demos were recorded in the default eight-action layout
        # (0=defer, 1..6=cardinals, 7=gripper toggle). The candidate-bank layout
        # requires override_gripper=false, so it has NO toggle row and, when
        # include_pi0_action=false, no defer row either. Remap by NAME rather
        # than by raw index -- the indices shift between layouts.
        demo_names = {
            0: "defer_pi0",
            1: "+x",
            2: "-x",
            3: "+y",
            4: "-y",
            5: "+z",
            6: "-z",
            7: "toggle_gripper",
        }
        live_name_to_idx = {}
        if wrapper.pi0_action_idx is not None:
            live_name_to_idx["defer_pi0"] = int(wrapper.pi0_action_idx)
        for idx, spec in wrapper._steer_action_specs.items():
            live_name_to_idx[spec.name] = int(idx)

        demo_idx = data["discrete_idx"].astype(_np.int64)
        action_rows = _np.full(T, -1, dtype=_np.int64)
        dropped: dict[str, int] = {}
        for t in range(T):
            name = demo_names.get(int(demo_idx[t]))
            live = live_name_to_idx.get(name) if name is not None else None
            if live is None:
                key = name if name is not None else f"idx{int(demo_idx[t])}"
                dropped[key] = dropped.get(key, 0) + 1
                continue
            action_rows[t] = live
        keep = action_rows >= 0
        if dropped:
            # Loud on purpose: a gripper toggle is a real part of the
            # demonstrated solution, and this arm cannot represent it. Dropping
            # those transitions leaves a discontinuity in the demo trajectory
            # (its next_obs no longer follows from the previous obs), so the
            # remaining rows are still valid one-step transitions but no longer
            # form one contiguous episode.
            loguru_logger.warning(
                "warmstart: dropped "
                + ", ".join(f"{count}x {name}" for name, count in sorted(dropped.items()))
                + " transition(s) with no counterpart in the current "
                f"{num_actions}-action candidate layout "
                f"({int(keep.sum())}/{T} kept)."
            )
        if not bool(keep.any()):
            loguru_logger.warning(
                "warmstart: no demo transition maps onto the current candidate "
                "layout. Skipping preload."
            )
            return None

        candidate_shape = (
            int(wrapper._action_horizon),
            int(wrapper._z_latent_dim),
        )
        banks = _np.zeros((T, num_actions, *candidate_shape), dtype=_np.float16)
        next_banks = _np.zeros_like(banks)

        loguru_logger.info(
            f"warmstart: rebuilding FRS candidate banks for {int(keep.sum())} demo "
            f"transitions via pi0.reverse_flow (2 x {int(keep.sum())} calls, "
            f"{num_actions} rows of {candidate_shape})..."
        )

        def _obs_at(prefix: str, t: int) -> dict:
            return {
                "observation/image": data[prefix + "image"][t],
                "observation/wrist_image": data[prefix + "wrist_image"][t],
                "observation/state": data[prefix + "state"][t],
                "prompt": prompt,
            }

        built = 0
        for t in range(T):
            if not keep[t]:
                continue
            try:
                banks[t] = wrapper.build_frs_candidate_bank_for_obs(
                    _obs_at("obs.", t)
                )
                next_banks[t] = wrapper.build_frs_candidate_bank_for_obs(
                    _obs_at("next_obs.", t)
                )
            except Exception as exc:
                loguru_logger.exception(
                    f"warmstart: candidate-bank rebuild failed at t={t}: {exc}"
                )
                return None
            built += 1
            if built % 10 == 0:
                loguru_logger.info(f"  rebuilt {built} / {int(keep.sum())}")
        loguru_logger.info(f"warmstart: rebuilt {built} candidate banks")
        return banks, next_banks, action_rows, keep

    @staticmethod
    def _candidate_num_actions(wrapper) -> int:
        """Return the discrete row count for serial or vector candidate wrappers."""
        action_space = getattr(wrapper, "single_action_space", None)
        if action_space is None:
            action_space = wrapper.action_space
        if not hasattr(action_space, "n"):
            raise TypeError(
                "FRS candidate wrapper must expose a discrete single action space, "
                f"got {action_space}."
            )
        return int(action_space.n)

    @staticmethod
    def _warmstart_reward_offset(data, explicit: float | None = None) -> float:
        """Additive shift applied to every warm-start demo reward.

        ``explicit`` (``training.warmstart_reward_offset``) is returned as is
        when it is not None; the demo's ``reward_convention`` is then ignored.

        Otherwise the shift maps the demo rewards onto the online convention.
        ``scripts/frs_libero_mwe.py`` steps a bare ``OffScreenRenderEnv``, so it
        records LIBERO's native reward: 0 everywhere, +1 on the success step.
        Training steps that same env under ``LiberoPI0Wrapper``, which applies
        ``reward -= 1`` -- so online transitions are {-1, 0}. Loading the demo
        rewards verbatim puts two conventions in one buffer: every demo step
        carries the reward that online means *success*, and the demo's terminal
        +1 is unreachable online. With gamma^action_exec_len ~ 0.99 that inflates
        the demo's Q targets by up to ~1/(1-gamma) = 100 on a true range of
        [-100, 0], and flips their sign. (The paper's hard-10 runs predate this
        shift and loaded the demo rewards verbatim, so their presets set
        ``training.warmstart_reward_offset: 0.0``.)

        Demo files without a ``reward_convention`` key use the ``libero_raw``
        convention, so a missing key is treated as such.
        """
        if explicit is not None:
            return float(explicit)
        convention = "libero_raw"
        if "reward_convention" in data.files:
            convention = str(data["reward_convention"])
        if convention == "libero_raw":
            return -1.0
        if convention == "env_shifted":
            return 0.0
        raise ValueError(
            f"Unknown warmstart demo reward_convention {convention!r}; expected "
            "'libero_raw' or 'env_shifted'."
        )

    def _warmstart_actor_emits_noise(self) -> bool:
        """True when the online FRSCandidateQ rollout actor executes a full noise
        trajectory ``(H, D)`` rather than a bank index.

        Mirrors ``scripts/train.py``'s actor construction:
        - ``particle_mode != "none"`` builds the particle actor (has ``tilt``),
          which always emits the selected/tilted noise;
        - the plain ``FRSCandidateActor`` emits noise only with
          ``emit_noise_vector=True`` (used by checkpoint evaluation); during
          training it returns the bank index.

        Used to store warmstart demo actions in the same shape, since the replay
        buffer cannot collate a batch of mixed action shapes.
        """
        actor = getattr(self.algorithm, "actor", None)
        if actor is None:
            return False
        if hasattr(actor, "tilt"):
            return True
        return bool(getattr(actor, "emit_noise_vector", False))

    def _load_warmstart_demo(self) -> None:
        """Preload a successful teleop episode into the replay buffer.

        Expects the stem passed via ``warmstart_demo_path``. Selects the
        artifact matching the algorithm:

        - ``DSRLRolloutWorker`` -> ``<stem>_noise.npz`` (action = mean-over-horizon
          32-D noise recovered from pi0.reverse_flow at collection time).
        - anything else -> ``<stem>_raw.npz`` (action = the demo's coarse
          ``discrete_idx``; with ``warmstart_rebuild_candidate_bank`` the action
          is re-expressed on the FRS candidate bank, see
          ``_rebuild_demo_candidate_banks``).

        Demos are read from local disk; ``s3://`` stems are rejected.

        Rewards are shifted into the online convention, or by the explicit
        ``warmstart_reward_offset`` when one is given -- see
        ``_warmstart_reward_offset``. The final transition of a successful
        episode has ``done=True``, matching the online loop's terminal
        semantics.
        """
        if self.warmstart_demo_path is None:
            return
        import numpy as _np
        import os as _os

        stem = str(self.warmstart_demo_path)
        is_dsrl = isinstance(self.rollout_worker, DSRLRolloutWorker)
        suffix = "_noise.npz" if is_dsrl else "_raw.npz"

        # Remote stems are not fetched: the demos must be on local disk.
        if stem.startswith("s3://"):
            raise ValueError(
                f"warmstart_demo_path={stem!r} is a remote s3:// path, which is not "
                f"supported. Download the demo artifact (<stem>{suffix}) to local "
                "disk and pass the local stem instead."
            )

        # Accept either a stem or the full path to one of the artifacts.
        candidates = [
            stem + suffix,
            stem.replace("_raw.npz", suffix).replace("_noise.npz", suffix),
        ]
        path = next((p for p in candidates if _os.path.exists(p)), None)
        if path is None:
            loguru_logger.warning(f"Warmstart demo not found at {stem}{suffix}; skipping preload.")
            return

        loguru_logger.info(f"Loading warmstart demo from {path}")
        data = _np.load(path, allow_pickle=True)
        # getattr: unit tests build the runner without __init__.
        explicit_offset = getattr(self, "warmstart_reward_offset", None)
        reward_offset = self._warmstart_reward_offset(data, explicit_offset)
        if explicit_offset is not None:
            loguru_logger.info(
                f"warmstart: adding training.warmstart_reward_offset={reward_offset:+g} "
                "to every demo reward (the demo's reward_convention is ignored)."
            )
        elif reward_offset != 0.0:
            loguru_logger.info(
                f"warmstart: shifting demo rewards by {reward_offset:+g} to match "
                "the online {-1, 0} convention (LiberoPI0Wrapper's reward -= 1)."
            )

        def _read_obs(prefix: str, t: int) -> dict:
            out = {}
            for key in data.files:
                if key.startswith(prefix):
                    inner = key[len(prefix):]
                    val = data[key][t]
                    # Map file keys back to observation-dict keys used online.
                    if inner == "image":
                        out["observation/image"] = val
                    elif inner == "wrist_image":
                        out["observation/wrist_image"] = val
                    elif inner == "state":
                        out["observation/state"] = val
                    else:
                        out[inner] = val
            return out

        T = int(data["rewards"].shape[0])
        if is_dsrl:
            noise = data["noise_mean"].astype(_np.float32)  # (T, 32)
        else:
            discrete_idx = data["discrete_idx"].astype(_np.int64)  # (T,)

        # FRSCandidateQ: recover the state-conditioned candidate bank and use the
        # demo's coarse choice to select the executed noise trajectory out of it.
        candidate_banks = None
        candidate_next_banks = None
        candidate_actions = None
        candidate_keep = None
        if self._warmstart_rebuild_candidate_bank:
            rebuilt = self._rebuild_demo_candidate_banks(data, T)
            if rebuilt is None:
                return
            (
                candidate_banks,
                candidate_next_banks,
                candidate_actions,
                candidate_keep,
            ) = rebuilt

        # If online obs uses DINO embeddings (e.g. the AnchorQ config's dinov2_model
        # + dino_image_keys), embed the demo images the same way so buffer
        # entries match the network's expected obs schema. Cache one call per
        # image tensor by batching over T (well within GPU memory for ~50 frames).
        dino_obs, dino_next = None, None
        if self._dinov2_model is not None and self._dinov2_processor is not None:
            import torch as _torch
            device = next(self._dinov2_model.parameters()).device
            # dino_image_keys are the *raw* image keys the wrapper consumes
            # (e.g. "observation/image"); the resulting single embedding is
            # stored under "dino_embedding".
            def _embed(prefix: str) -> _np.ndarray | None:
                # concat all requested image keys along channel-then-feature.
                imgs_per_key = []
                for full_key in self._dino_image_keys:
                    file_key = prefix + full_key.replace("observation/", "")
                    if file_key not in data.files:
                        return None
                    imgs_per_key.append(data[file_key])  # (T, H, W, 3) uint8
                # DINOv2 processor expects channel-first float; use it directly.
                embeds_per_key = []
                for imgs in imgs_per_key:
                    imgs_t = _torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0
                    with _torch.inference_mode():
                        pixel = self._dinov2_processor(images=imgs_t, return_tensors="pt", do_rescale=False)
                        pixel = {k: v.to(device, non_blocking=True) for k, v in pixel.items()}
                        emb = self._dinov2_model(**pixel).pooler_output  # (T, D)
                    embeds_per_key.append(emb.cpu().numpy())
                # Match DinoEmbeddingWrapper: single concatenated embedding.
                return _np.concatenate(embeds_per_key, axis=-1).astype(_np.float32)
            dino_obs = _embed("obs.")
            dino_next = _embed("next_obs.")
            if dino_obs is not None:
                loguru_logger.info(
                    f"warmstart: computed DINO embeddings for {dino_obs.shape[0]} demo obs "
                    f"(dim={dino_obs.shape[1]})"
                )

        # If the online DSRL env attaches ``vlm_features`` (from pi0's VLM),
        # the demo obs must carry the same key or ``batch_transitions`` builds
        # ragged per-key lists and crashes. Compute pi0.get_features on the
        # demo images (already 224x224, pi0-formatted) at load time.
        vlm_obs, vlm_next = None, None
        if is_dsrl and self._pi0_wrapper is not None and "obs.image" in data.files:
            prompt = str(data["task_language"]) if "task_language" in data.files else ""
            def _vlm(prefix: str) -> _np.ndarray | None:
                if (prefix + "image") not in data.files or (prefix + "state") not in data.files:
                    return None
                imgs = data[prefix + "image"]           # (T, H, W, 3)
                wrist = data[prefix + "wrist_image"]
                state = data[prefix + "state"]
                T_ = int(imgs.shape[0])
                # openpi's tokenizer expects a single-str `prompt` per call;
                # passing a list of strings crashes in its transforms
                # (prompt.item()). Loop per-sample; demo is short (<100).
                feats = []
                for i in range(T_):
                    feat = self._pi0_wrapper.get_features({
                        "observation/image": imgs[i][None, ...],
                        "observation/wrist_image": wrist[i][None, ...],
                        "observation/state": state[i][None, ...],
                        "prompt": prompt,
                    }).detach().cpu().numpy()
                    feats.append(_np.asarray(feat, dtype=_np.float32).reshape(-1))
                return _np.stack(feats, axis=0)
            vlm_obs = _vlm("obs.")
            vlm_next = _vlm("next_obs.")
            if vlm_obs is not None:
                loguru_logger.info(
                    f"warmstart: computed VLM features for {vlm_obs.shape[0]} demo obs "
                    f"(dim={vlm_obs.shape[1]})"
                )

        added = 0
        for t in range(T):
            if candidate_keep is not None and not candidate_keep[t]:
                continue
            obs = _read_obs("obs.", t)
            next_obs = _read_obs("next_obs.", t)
            if dino_obs is not None:
                # Replace raw images with dino_embedding to match live-rollout obs.
                obs["dino_embedding"] = dino_obs[t]
                next_obs["dino_embedding"] = dino_next[t]
                for k in ("observation/image", "observation/wrist_image"):
                    obs.pop(k, None)
                    next_obs.pop(k, None)
            if vlm_obs is not None:
                obs["vlm_features"] = vlm_obs[t]
                next_obs["vlm_features"] = vlm_next[t]
            reward = float(data["rewards"][t]) + reward_offset
            done = bool(data["dones"][t])
            # Match live-rollout action shape: the discrete rollout worker stores
            # each discrete action as a length-1 int array, so use the same
            # shape here (bare Python ints stack as 0-d and collide with the
            # live entries when the replay buffer collates a mixed batch).
            action = noise[t] if is_dsrl else _np.array([int(discrete_idx[t])], dtype=_np.int64)
            demo_info = None
            if candidate_banks is not None:
                from anchorq.envs.discrete_action_wrapper import (
                    FRS_CANDIDATE_BANK_KEY,
                )

                obs[FRS_CANDIDATE_BANK_KEY] = candidate_banks[t]
                next_obs[FRS_CANDIDATE_BANK_KEY] = candidate_next_banks[t]
                # The stored action MUST match the shape the online rollout
                # actor emits, or the replay buffer's collate raises
                # "stack expects each tensor to be equal size" the first time a
                # sampled batch straddles a demo and an online transition.
                # Which shape that is depends on the actor:
                #   * the particle actor (particle_mode=tilt/select)
                #     emits the NOISE TRAJECTORY (H, D);
                #   * the plain candidate actor (particle_mode=none) emits the
                #     bank INDEX as a length-1 int array.
                # The demonstrated coarse index is also recorded in the
                # transition info (``demo_candidate_idx``).
                row = int(candidate_actions[t])
                if self._warmstart_actor_emits_noise():
                    action = candidate_banks[t][row].astype(_np.float32)
                else:
                    action = _np.array([row], dtype=_np.int64)
                demo_info = {"demo_candidate_idx": row}
            try:
                self.buffer.add(
                    obs=obs,
                    action=action,
                    reward=reward,
                    next_obs=next_obs,
                    done=done,
                    truncated=False,
                    episode_id=-1,  # sentinel: pre-training warmstart episode
                    info=demo_info,
                )
                added += 1
            except Exception as exc:
                loguru_logger.exception(f"warmstart buffer.add failed at t={t}: {exc}")
                break
        loguru_logger.info(f"Warmstart: added {added} transitions to replay buffer (buffer size now {len(self.buffer)})")

    def run(self):
        # Create progress bar for training rollouts
        train_metrics = None
        rollout_metrics = None

        # Track last evaluation and save points (based on env steps)
        last_eval_steps = 0
        last_save_steps = 0

        # A run starts from decision 0, also when it reuses a run directory.
        self._start_evaluations_file()

        # Preload teleop demo if configured (before any rollouts).
        self._load_warmstart_demo()

        # NOTE:
        # - self.rollout_worker.num_rollouts controls how many steps/episodes a *single*
        #   rollout_worker.run() call collects.
        # - self.num_rollouts (training.num_rollouts) is the budget of *outer decisions*
        #   (one executed action chunk each) for the overall training run, compared
        #   against self.total_env_steps, which despite its name counts those decisions.
        max_env_steps = self.num_rollouts

        # Evaluate on first step if configured (before any training)
        if self.eval_on_first_step and self.eval_env is not None:
            loguru_logger.info("Running initial evaluation before training...")
            eval_metrics = self.evaluate(self.actor)
            if self.logger is not None:
                self.logger.log(eval_metrics, prefix="eval")
            self._print_detailed_eval_metrics(eval_metrics)
            self._record_evaluation(eval_metrics)

        with tqdm(
            total=max_env_steps,
            desc="Training Rollouts",
            unit="step",
        ) as pbar:
            current_rollouts = 0
            prev_steps_this_episode = 0
            # Stop when we reach the environment step budget.
            while self.total_env_steps < max_env_steps:
                # Training starts once learning_starts outer decisions were collected
                learning_starts = (
                    getattr(self.algorithm.config, "learning_starts", 0) if self.algorithm is not None else 0
                )
                can_train = self.total_env_steps >= learning_starts
                # collect environment rollouts
                rollout_metrics = self.rollout_worker.run(can_train=can_train)
                buffer_size = len(self.buffer)

                self.total_episodes_completed = self.rollout_worker.total_episodes

                # Track total environment steps and steps in this iteration.
                # NOTE: ``self.total_env_steps`` counts outer decisions (one
                # executed action chunk each, == rollout_metrics["total_steps"]);
                # learning_starts, eval_freq, save_interval and num_rollouts are
                # all compared against it. The real MuJoCo step count lives on
                # the step tracker as ``total_env_steps``.
                steps_this_iter = 0
                if rollout_metrics and "total_steps" in rollout_metrics:
                    prev_steps = self.total_env_steps
                    self.total_env_steps = rollout_metrics["total_steps"]
                    steps_this_iter += self.total_env_steps - prev_steps
                    self.step_tracker.total_chunk_steps = int(self.total_env_steps)
                if rollout_metrics and "total_env_steps" in rollout_metrics:
                    self.step_tracker.total_env_steps = int(rollout_metrics["total_env_steps"])

                episodes_actually_completed = self.total_episodes_completed > self.previous_total_episodes
                self.previous_total_episodes = self.total_episodes_completed

                # Notify the algorithm about *new* online successes finalized in
                # this iteration. Consumed by SAC's ``on_episode_success`` to
                # decay ``bc_weight`` per FRS App. E.3.2 Table 1 (0.5 per
                # success). No-op when the algorithm doesn't implement the hook
                # or when ``bc_decay_per_success == 1.0`` (standard SAC).
                if episodes_actually_completed and self.algorithm is not None and hasattr(
                    self.algorithm, "on_episode_success"
                ):
                    tracker = getattr(self.rollout_worker, "episode_tracker", None)
                    completed = getattr(tracker, "completed_successes", None) if tracker is not None else None
                    if completed is not None:
                        prev_completed_count = getattr(self, "_prev_completed_count", 0)
                        new_successes = int(sum(1 for s in completed[prev_completed_count:] if s))
                        for _ in range(new_successes):
                            self.algorithm.on_episode_success()
                        self._prev_completed_count = len(completed)

                # Debug: log when we first reach learning_starts
                if can_train and not hasattr(self, "_training_started_logged"):
                    loguru_logger.info(
                        f"✓ Total env steps {self.total_env_steps} >= {learning_starts} (learning starts), starting training!"
                    )
                    self._training_started_logged = True

                # train the actor with the algorithm (only if we have enough data)
                # UTD (updates-to-data ratio): number of gradient steps per env step.
                # Pulled from the algorithm's config field ``num_updates_per_train_step``
                # if present; defaults to 1. Only applied in the step-based training
                # path (train_after_episode=False).
                utd = 1
                if self.algorithm is not None:
                    utd = int(getattr(self.algorithm.config, "num_updates_per_train_step", 1) or 1)
                train_updates = 0
                if self.train_after_episode:
                    # Only train after an episode completes, using steps from that episode
                    if can_train and episodes_actually_completed and steps_this_iter > 0:
                        train_updates = self.total_env_steps - prev_steps_this_episode
                        prev_steps_this_episode = self.total_env_steps
                        if isinstance(self.rollout_worker, DSRLRolloutWorker):
                            train_updates = train_updates // self.rollout_worker.action_exec_len
                else:
                    if can_train:
                        # A VecEnv call contributes one transition per lane.
                        # Scale updates by newly collected transitions so UTD
                        # retains its existing per-transition meaning.
                        train_updates = utd * max(steps_this_iter, 1)

                if self.algorithm is not None and train_updates > 0:
                    train_metrics = None
                    if self.train_after_episode:
                        loguru_logger.info(f"Training {train_updates} updates")
                    for _ in range(train_updates):
                        train_metrics = self.algorithm.train_step(logging_prefix="online/policy")
                else:
                    train_metrics = None

                # update the actor with the algorithm (only if we trained)
                if train_updates > 0:
                    self.rollout_worker.update_actor(self.actor)

                # Route warmup metrics under a ``warmup/*`` prefix so the
                # primary ``train/*`` / ``buffer/*`` curves start at
                # learning_starts (no random-init pollution, no visible gap
                # on the env/chunk axes).
                log_prefix_buffer = "buffer" if can_train else "warmup/buffer"
                log_prefix_train = "train" if can_train else "warmup/train"
                if self.logger is not None and episodes_actually_completed:
                    buffer_stats = self._get_buffer_stats()
                    if buffer_stats:
                        self.logger.log(buffer_stats, prefix=log_prefix_buffer)

                if self.logger is not None and rollout_metrics and episodes_actually_completed:
                    self.logger.log(rollout_metrics, prefix=log_prefix_train)

                current_rollouts += 1

                # Update progress bar with training metrics
                postfix_dict = {
                    "buffer_size": buffer_size,
                    "episodes": self.total_episodes_completed,
                    "env_steps": self.total_env_steps,
                }

                # Add training status indicator
                if not can_train:
                    # Show both buffer size (transitions) and env steps for clarity
                    postfix_dict["status"] = f"collecting (buffer size:{buffer_size}/{learning_starts})"
                else:
                    postfix_dict["status"] = "✓ training"

                # Add rollout metrics if available
                if rollout_metrics:
                    postfix_dict.update(
                        {
                            k: f"{v:.2f}"
                            for k, v in rollout_metrics.items()
                            if k in ["ep_avg_reward", "success_rate"]
                        }
                    )

                if train_metrics:
                    postfix_dict.update(
                        {
                            k: f"{v:.4f}"
                            for k, v in train_metrics.items()
                            if k in ["q_values_mean", "actor_loss", "ent_coef"]
                        }
                    )

                pbar.set_postfix(postfix_dict)
                # Update progress bar by actual environment steps collected
                pbar.update(steps_this_iter if steps_this_iter > 0 else self.rollout_worker.num_rollouts)

                # Evaluate the actor (based on environment steps).
                # Skip during warmup: pre-training-updates evals just measure a
                # random-init policy and burn ~eval_num_episodes*max_episode_steps
                # sim steps each time.
                should_schedule_eval = False
                if self.eval_env is not None and can_train:
                    if self.eval_freq > 0 and (self.total_env_steps - last_eval_steps >= self.eval_freq):
                        should_schedule_eval = True

                if should_schedule_eval:
                    if self.eval_at_episode_boundary:
                        # Mark evaluation as pending - will execute when episode completes
                        if not self._eval_pending:
                            loguru_logger.info(
                                f"[EVAL] Evaluation scheduled at step {self.total_env_steps}, waiting for episode boundary..."
                            )
                        self._eval_pending = True
                    else:
                        # Execute evaluation immediately
                        self._eval_pending = True

                # Execute pending evaluation
                # If eval_at_episode_boundary is True, only eval when an episode actually completed
                should_eval_now = self._eval_pending and (
                    not self.eval_at_episode_boundary or episodes_actually_completed
                )

                # Debug: Log why evaluation isn't happening
                if self._eval_pending and not should_eval_now:
                    loguru_logger.debug(
                        f"[EVAL] Pending but not executing: eval_at_episode_boundary={self.eval_at_episode_boundary}, episodes_completed={episodes_actually_completed}"
                    )

                if should_eval_now:
                    loguru_logger.info(
                        f"Starting evaluation at step {self.total_env_steps} (episode {self.total_episodes_completed})"
                    )
                    eval_metrics = self.evaluate(self.actor)
                    if self.logger is not None:
                        self.logger.log(eval_metrics, prefix="eval")
                    self._print_detailed_eval_metrics(eval_metrics)
                    self._record_evaluation(eval_metrics)
                    last_eval_steps = self.total_env_steps
                    self._eval_pending = False

                    # If eval_env is the same object as the training env, force reset
                    # the rollout worker state since evaluation used the same env
                    if self.eval_env is self.env:
                        loguru_logger.info("[EVAL] Resetting rollout worker state after evaluation (shared env)")
                        if hasattr(self.rollout_worker, "force_reset"):
                            self.rollout_worker.force_reset()
                        else:
                            # Fallback for rollout workers without force_reset
                            self.rollout_worker.recent_obs = None
                            if hasattr(self.rollout_worker, "needs_reset"):
                                self.rollout_worker.needs_reset = [True] * self.rollout_worker.num_envs

                # Periodic checkpointing and artifact logging (based on environment steps)
                should_save = False
                if self.save_dir is not None and self.save_interval is not None and self.save_interval > 0:
                    if self.total_env_steps - last_save_steps >= self.save_interval:
                        should_save = True

                if should_save:
                    self._save_checkpoint(
                        tag=self.total_env_steps,
                        metadata={
                            "env_steps": self.total_env_steps,
                            "rollouts_completed": current_rollouts,
                            "episodes": self.total_episodes_completed,
                            "algo_step": getattr(self.algorithm, "step_counter", None),
                        },
                    )
                    last_save_steps = self.total_env_steps

                # Periodic buffer saving (overwrites same file each time)
                if self.save_buffer_every > 0:
                    if self.total_env_steps - self._last_buffer_save_steps >= self.save_buffer_every:
                        self._save_buffer(tag="latest", use_timestamp=False)
                        self._last_buffer_save_steps = self.total_env_steps

                # Print detailed metrics only when episodes were actually completed
                if episodes_actually_completed:
                    self._print_detailed_metrics(rollout_metrics, train_metrics)

            # Final checkpoint at the end
            if self.save_dir is not None:
                self._save_checkpoint(
                    tag="final",
                    metadata={
                        "env_steps": self.total_env_steps,
                        "rollouts_completed": current_rollouts,
                        "episodes": self.total_episodes_completed,
                        "algo_step": getattr(self.algorithm, "step_counter", None),
                    },
                )

            # Final buffer save at the end (unique filename with timestamp)
            if self.save_buffer_on_exit:
                self._save_buffer(tag="final", use_timestamp=True)

    def _print_detailed_metrics(self, rollout_metrics, train_metrics):
        """Print detailed metrics."""
        loguru_logger.info(f"\n--- Episode {self.total_episodes_completed} Metrics ---")

        if rollout_metrics:
            loguru_logger.info(f"Average Reward: {rollout_metrics.get('ep_avg_reward', 0):.3f}")
            loguru_logger.info(
                f"Min/Max Reward: {rollout_metrics.get('ep_min_reward', 0):.3f} / {rollout_metrics.get('ep_max_reward', 0):.3f}"
            )
            loguru_logger.info(f"Success Rate: {rollout_metrics.get('success_rate', 0):.1%}")

        if train_metrics:
            loguru_logger.info(f"[TRAIN] Critic Loss: {train_metrics.get('critic_loss', 0):.6f}")
            loguru_logger.info(f"[TRAIN] Actor Loss: {train_metrics.get('actor_loss', 0):.6f}")
            loguru_logger.info(f"[TRAIN] Entropy Coef: {train_metrics.get('ent_coef', 0):.6f}")

        loguru_logger.info("---")  # Separator line

    def _print_detailed_eval_metrics(self, eval_metrics):
        """Print detailed evaluation metrics."""
        loguru_logger.info(f"[EVAL] Avg Reward: {eval_metrics.get('avg_reward', 0):.3f}")
        loguru_logger.info(f"[EVAL] Std Reward: {eval_metrics.get('std_reward', 0):.3f}")
        loguru_logger.info(f"[EVAL] Min Reward: {eval_metrics.get('min_reward', 0):.3f}")
        loguru_logger.info(f"[EVAL] Max Reward: {eval_metrics.get('max_reward', 0):.3f}")
        loguru_logger.info(f"[EVAL] Success Rate: {eval_metrics.get('success_rate', 0):.1%}")
        loguru_logger.info(f"[EVAL] Avg Steps: {eval_metrics.get('avg_steps', 0):.1f}")
        loguru_logger.info("---")  # Separator line

    def _start_evaluations_file(self) -> None:
        """Write the header of the evaluations file, replacing an earlier file."""
        if self.evaluations_path is None:
            return
        try:
            directory = os.path.dirname(self.evaluations_path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            with open(self.evaluations_path, "w", newline="") as handle:
                handle.write(_EVALUATIONS_HEADER)
        except OSError as exc:
            loguru_logger.warning(f"Could not start the evaluations file {self.evaluations_path}: {exc!r}")

    def _evaluations_lead(self) -> str:
        """What goes before the next row of the evaluations file: the header if the
        file is missing or empty (starting it failed), a line break if a failed write
        left the last row unfinished. So the rows after a failed write stay readable."""
        try:
            with open(self.evaluations_path, "rb") as handle:
                if handle.seek(0, os.SEEK_END) == 0:
                    return _EVALUATIONS_HEADER
                handle.seek(-1, os.SEEK_END)
                return "" if handle.read(1) == b"\n" else "\n"
        except FileNotFoundError:
            return _EVALUATIONS_HEADER

    def _record_evaluation(self, eval_metrics: dict) -> None:
        """Append one evaluation to the evaluations file (never breaks training)."""
        if self.evaluations_path is None:
            return

        def number(key):
            value = eval_metrics.get(key)
            return "" if value is None else repr(float(value))

        row = (
            int(self.total_env_steps),
            number("success_rate"),
            number("avg_reward"),
            number("avg_steps"),
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        try:
            lead = self._evaluations_lead()
            with open(self.evaluations_path, "a", newline="") as handle:
                handle.write(lead)
                csv.writer(handle, lineterminator="\n").writerow(row)
        except OSError as exc:
            loguru_logger.warning(f"Could not record the evaluation in {self.evaluations_path}: {exc!r}")

    def evaluate(self, actor: BaseActor):
        """Evaluate the actor using the evaluation worker."""
        return self.evaluation_worker.run(actor)

    def _get_buffer_stats(self) -> dict:
        """Get buffer statistics: size, buffer-specific statistics and stored-reward summary."""
        stats = {
            "buffer/total_size": len(self.buffer),
        }

        # Add buffer-specific stats if available
        if hasattr(self.buffer, "get_statistics"):
            try:
                buffer_stats = self.buffer.get_statistics()
                for key, value in buffer_stats.items():
                    if isinstance(value, (int, float)):
                        stats[f"buffer/{key}"] = value
            except Exception:
                pass

        # Summarize the rewards as stored (sampling-time post_transforms, e.g. a
        # success bonus, are not applied here).
        all_transitions = self.buffer.get_all_transitions()
        total_rewards = []

        for transition in all_transitions:
            if transition.reward is not None:
                total_rewards.append(float(transition.reward))

        if total_rewards:
            stats["buffer/avg_total_reward"] = float(np.mean(total_rewards))
            stats["buffer/min_total_reward"] = float(np.min(total_rewards))
            stats["buffer/max_total_reward"] = float(np.max(total_rewards))
            stats["buffer/std_total_reward"] = float(np.std(total_rewards))

        return stats

    def _save_buffer(self, tag: str = "buffer", use_timestamp: bool = False) -> None:
        """Save replay buffer to npz file.
        
        Args:
            tag: Tag for the filename (e.g., "latest", "final", "signal_exit")
            use_timestamp: If True, include timestamp in filename (for unique saves like final)
        """
        from datetime import datetime
        
        if self.buffer is None or len(self.buffer) == 0:
            loguru_logger.warning("Buffer is empty, skipping save")
            return
        
        # Generate filename - periodic saves overwrite, final/signal saves are unique
        if use_timestamp:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(self.save_buffer_dir, f"buffer_{tag}_{timestamp}.npz")
        else:
            save_path = os.path.join(self.save_buffer_dir, f"buffer_{tag}.npz")
        
        loguru_logger.info(f"Saving buffer to {save_path}...")
        loguru_logger.info(f"  - Buffer size: {len(self.buffer)}")
        loguru_logger.info(f"  - Episodes: {self.total_episodes_completed}")
        loguru_logger.info(f"  - Env steps: {self.total_env_steps}")
        loguru_logger.info(f"  - Save images: {self.save_buffer_images}")
        
        try:
            self.buffer.save_to_npz(
                save_path,
                save_images=self.save_buffer_images,
                image_keys=self.save_buffer_image_keys if self.save_buffer_images else None,
            )
            loguru_logger.info(f"Buffer saved successfully to {save_path}")
        except Exception as e:
            loguru_logger.error(f"Failed to save buffer: {e}")
            import traceback
            traceback.print_exc()

    def save_buffer_on_signal(self) -> None:
        """Public method to save buffer (can be called from signal handler)."""
        if self.save_buffer_on_exit and self.buffer is not None and len(self.buffer) > 0:
            self._save_buffer(tag="signal_exit", use_timestamp=True)

    def _save_checkpoint(self, tag, metadata: dict | None = None) -> None:
        """Save algorithm state; with log_checkpoint_artifacts, also log it as an
        artifact of the logger."""
        if self.save_dir is None:
            return
        checkpoint_dir = os.path.join(self.save_dir, str(tag))
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.algorithm.save(checkpoint_dir)

        if self.logger is not None and self.log_checkpoint_artifacts:
            try:
                aliases = ["latest"]
                try:
                    aliases.append(f"rollout-{int(tag)}")
                except Exception:
                    aliases.append(str(tag))
                self.logger.log_artifact(
                    path=checkpoint_dir,
                    name=f"{self.logger.exp_name}-{tag}",
                    type="checkpoint",
                    metadata=metadata or {},
                    aliases=aliases,
                )
            except Exception as exc:
                # Never break training due to artifact failures, but say so: the
                # checkpoint is still saved locally.
                loguru_logger.warning(f"Could not log checkpoint {tag} as a W&B artifact: {exc!r}")
