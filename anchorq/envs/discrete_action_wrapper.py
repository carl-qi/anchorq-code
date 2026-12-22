"""Discrete coarse actions over an FRS candidate bank (AnchorQ / FRS Candidate-Q).

Maps a configurable discrete action space onto LIBERO's continuous 7-D
delta-EE action through pi0's noise space, using the FRS reference-action
scheme (see scripts/frs_libero_mwe.py).

Candidate bank:
    After every reset and step, the wrapper publishes the observation key
    ``FRS_CANDIDATE_BANK_KEY``: one full pi0 noise trajectory of shape
    ``(action_horizon, latent_dim)`` per discrete action, stored as float16.

    * Steer rows (+x, -x, +y, -y, +z, -z) come from one batched
      ``pi0.reverse_flow(obs, reference_chunks)`` call (always Euler).
    * The defer row (index 0 when ``include_pi0_action=True``) is fresh
      ``N(0, I)`` noise, i.e. a plain pi0 sample.

    Executing discrete action ``c`` denoises exactly the published row ``c``
    with ``pi0.infer(obs, noise=z_c)``, so the critic scores Q(s, z_c) on the
    noise that is actually executed. A continuous action of shape
    ``(action_horizon, latent_dim)`` (for example a tilted particle
    barycenter) is denoised directly.

Action indices (``coarse_action_space="cardinal"``, the only layout):
    0: defer to pi0 (``include_pi0_action=True``)
    1: +x forward     2: -x back
    3: +y left        4: -y right
    5: +z up          6: -z down
    ``include_pi0_action=False`` removes the defer action and shifts every
    remaining action down by one. The candidate bank requires
    ``override_gripper=False``: a latched gripper toggle has no corresponding
    pi0 noise trajectory, so pi0 keeps control of the gripper channel.

Chunk semantics (matches FRS App. E.1):
    Each discrete action executes up to ``replan_steps`` env steps of a single
    pi0 action chunk and returns the last observation. The reward is the last
    substep's reward (one outer decision has a {-1, 0} reward, as in DSRL), and
    execution stops early on done/truncated.

Cardinal reference chunks (App. D.2 reference-action convention):
    Builds a normalized-space reference chunk (+/-step_scale on the commanded
    axis, 0 elsewhere; gripper at normalized 0), applies the inverse quantile
    transform using the pi0 policy's own q01/q99 stats so that Normalize inside
    reverse_flow maps it back to +/-step_scale, and calls ``pi0.reverse_flow``
    to get that direction's noise trajectory.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional, Tuple

import gymnasium as gym
import numpy as np


FRS_CANDIDATE_BANK_KEY = "frs_z_candidates"

# Idx -> (axis_index, sign). Axis 0=x, 1=y, 2=z.
_CARDINAL_TO_AXIS: dict[int, Tuple[int, int]] = {
    1: (0, +1),
    2: (0, -1),
    3: (1, +1),
    4: (1, -1),
    5: (2, +1),
    6: (2, -1),
}

COARSE_ACTION_SPACE_CARDINAL = "cardinal"
COARSE_ACTION_SPACE_CHOICES = (COARSE_ACTION_SPACE_CARDINAL,)

_AXIS_NAMES = ("x", "y", "z")
_SIGNED_AXIS_ORDER = (
    (0, +1),
    (0, -1),
    (1, +1),
    (1, -1),
    (2, +1),
    (2, -1),
)


@dataclass(frozen=True)
class _SteerActionSpec:
    """One coarse steering action in the underlying 7-D delta-EE space."""

    axis: int
    sign: int
    name: str


def _build_steer_action_specs(
    coarse_action_space: str,
    small_step_ratio: float,
    override_gripper: bool = True,
    include_pi0_action: bool = True,
) -> dict[int, _SteerActionSpec]:
    """Build the index-stable steering layout: one translation per signed axis.

    The cardinal layout does not depend on ``small_step_ratio`` or
    ``override_gripper``; both stay in the signature for the callers.
    """
    variant = str(coarse_action_space).lower()
    if variant not in COARSE_ACTION_SPACE_CHOICES:
        choices = ", ".join(COARSE_ACTION_SPACE_CHOICES)
        raise ValueError(f"coarse_action_space must be one of [{choices}], got {coarse_action_space!r}")

    first_steer_idx = int(bool(include_pi0_action))
    return {
        idx: _SteerActionSpec(
            axis=axis,
            sign=sign,
            name=f"{'+' if sign > 0 else '-'}{_AXIS_NAMES[axis]}",
        )
        for idx, (axis, sign) in enumerate(_SIGNED_AXIS_ORDER, start=first_steer_idx)
    }


def num_discrete_actions_for(
    coarse_action_space: str,
    small_step_ratio: float = 0.5,
    override_gripper: bool = True,
    include_pi0_action: bool = True,
) -> int:
    """Return the action count of the coarse-action layout."""
    specs = _build_steer_action_specs(
        coarse_action_space,
        small_step_ratio,
        include_pi0_action=include_pi0_action,
        override_gripper=override_gripper,
    )
    return len(specs) + int(bool(include_pi0_action)) + int(bool(override_gripper))


def _extract_libero_action_quantiles(policy) -> Tuple[np.ndarray, np.ndarray]:
    """Pull LIBERO action q01/q99 from the loaded openpi policy's transform chain.

    Mirrors scripts/frs_libero_mwe.py::_extract_libero_action_quantiles.
    """
    from openpi.transforms import CompositeTransform, Normalize

    transform = policy._input_transform
    normalize = None
    if isinstance(transform, CompositeTransform):
        for t in transform.transforms:
            if isinstance(t, Normalize) and t.norm_stats is not None:
                normalize = t
                break
    if normalize is None:
        raise RuntimeError("Could not locate the Normalize transform on the pi0 policy.")
    if not normalize.use_quantiles:
        raise RuntimeError(
            "pi0.5-LIBERO is expected to use quantile normalization; got z-score."
        )
    stats = normalize.norm_stats["actions"]
    q01 = np.asarray(stats.q01, dtype=np.float32)
    q99 = np.asarray(stats.q99, dtype=np.float32)
    return q01, q99


def _make_reference_chunk(
    direction: np.ndarray,
    action_horizon: int,
    step_scale: float,
    action_q01: np.ndarray,
    action_q99: np.ndarray,
    raw_action_dim: int = 7,
) -> np.ndarray:
    """Build the FRS reference chunk in raw units (so pi0.reverse_flow's inner
    Normalize maps it back to the requested normalized magnitude). Translation
    behavior mirrors the MWE builder; rotations stay at raw zero. The gripper
    sits at normalized zero.
    """
    q01 = action_q01.astype(np.float32)
    q99 = action_q99.astype(np.float32)
    span = (q99 - q01) + 1e-6

    def denorm(v_norm: float, i: int) -> float:
        return float((v_norm + 1.0) * 0.5 * span[i] + q01[i])

    ref_raw = np.zeros(raw_action_dim, dtype=np.float32)
    for i in range(3):
        ref_raw[i] = denorm(float(direction[i]) * float(step_scale), i)
    ref_raw[3:6] = 0.0
    ref_raw[6] = denorm(0.0, 6)
    return np.broadcast_to(ref_raw[None, :], (action_horizon, raw_action_dim)).astype(np.float32).copy()


class DiscreteCardinalActionWrapper(gym.Wrapper):
    """Turns a continuous 7-D delta-EE action space into selectable coarse actions.

    Each discrete action fires one ``replan_steps``-length pi0 chunk decoded
    from its row of the FRS candidate bank (see the module docstring). Only
    the candidate-bank mode is supported: ``frs_candidate_bank`` must be True,
    with ``override_gripper=False``, ``frs_noise_sigma=0``,
    ``interleave_after_steer=False`` and ``steer_chunks=None``. Those four
    parameters stay in the signature so the checks are explicit. The pi0 defer
    action can be removed; the remaining actions are always indexed
    contiguously. ``small_step_ratio`` and ``rotation_step_scale`` are
    range-checked but do not change the cardinal layout.
    """

    def __init__(
        self,
        env: gym.Env,
        step_scale: float = 1.0,
        coarse_action_space: str = COARSE_ACTION_SPACE_CARDINAL,
        small_step_ratio: float = 0.5,
        rotation_step_scale: Optional[float] = None,
        override_gripper: bool = True,
        include_pi0_action: bool = True,
        pi0_wrapper=None,
        replan_steps: int = 10,
        flow_steps: int = 10,
        interleave_after_steer: bool = False,
        steer_chunks: Optional[int] = None,
        # FRS App. C.3 / Eq. 1: 0-mean Gaussian noise added to the FRS-recovered
        # noise before re-denoising. The candidate bank requires 0.0 so the
        # noise scored by Q is exactly the noise executed by pi0.
        frs_noise_sigma: float = 0.0,
        # Noise-space Q mode. The wrapper computes exactly one reverse-flow noise
        # trajectory per coarse action, exposes the aligned bank in the
        # observation, and later executes the selected cached row.
        frs_candidate_bank: bool = False,
        # FRS flow-solver for the FORWARD integration ONLY (policy-side latent->action
        # decode, i.e. pi0.infer). "euler" (default, byte-identical) or "heun" (2nd-order
        # predictor-corrector). The REVERSE (action->latent candidate generation via
        # reverse_flow) ALWAYS stays euler -- heun+latent_shrink=0.6 on the forward is
        # calibrated to reproduce euler10, which assumes an euler reverse.
        frs_solver: str = "euler",
        # Multiplicative shrink applied to the executed noise latent z just before
        # the forward decode: z <- latent_shrink * z (shrinks magnitude, keeps
        # direction). 1.0 (default) is an exact no-op. NOTE: this scales the WHOLE
        # latent vector, including the action-padding dims beyond the 7 LIBERO
        # action dims. Shrinking only the real-action dims is a possible future
        # refinement.
        latent_shrink: float = 1.0,
    ):
        super().__init__(env)
        self.step_scale = float(step_scale)
        self.coarse_action_space = str(coarse_action_space).lower()
        self.small_step_ratio = float(small_step_ratio)
        if not 0.0 < self.small_step_ratio < 1.0:
            raise ValueError(
                f"small_step_ratio must be strictly between 0 and 1, got {small_step_ratio}"
            )
        self.rotation_step_scale = (
            self.step_scale if rotation_step_scale is None else float(rotation_step_scale)
        )
        if self.rotation_step_scale <= 0.0:
            raise ValueError(
                f"rotation_step_scale must be positive, got {rotation_step_scale}"
            )
        self.include_pi0_action = bool(include_pi0_action)
        self.override_gripper = bool(override_gripper)
        self.pi0_action_idx: Optional[int] = 0 if self.include_pi0_action else None
        first_steer_idx = int(self.include_pi0_action)
        self.gripper_toggle_idx: Optional[int] = (
            first_steer_idx + len(_SIGNED_AXIS_ORDER) if self.override_gripper else None
        )
        self._steer_action_specs = _build_steer_action_specs(
            self.coarse_action_space,
            self.small_step_ratio,
            include_pi0_action=self.include_pi0_action,
            override_gripper=self.override_gripper,
        )
        num_actions = num_discrete_actions_for(
            self.coarse_action_space,
            self.small_step_ratio,
            include_pi0_action=self.include_pi0_action,
            override_gripper=self.override_gripper,
        )
        self.action_space = gym.spaces.Discrete(num_actions)
        action_names = {}
        if self.pi0_action_idx is not None:
            action_names[self.pi0_action_idx] = "defer_pi0"
        if self.gripper_toggle_idx is not None:
            action_names[self.gripper_toggle_idx] = "toggle_gripper"
        action_names.update({idx: spec.name for idx, spec in self._steer_action_specs.items()})
        self.action_names = tuple(action_names[idx] for idx in range(num_actions))

        self._pi0 = pi0_wrapper
        self._replan_steps = int(replan_steps)
        self._flow_steps = int(flow_steps)
        self._frs_noise_sigma = float(frs_noise_sigma)
        self._last_obs = None
        self._frs_candidate_bank_enabled = bool(frs_candidate_bank)
        self._cached_frs_candidate_bank: Optional[np.ndarray] = None
        # Flow-solver + executed-latent shrink knobs (default-off / identity).
        self._frs_solver = str(frs_solver)
        self._latent_shrink = float(latent_shrink)

        if not self._frs_candidate_bank_enabled:
            raise ValueError(
                "DiscreteCardinalActionWrapper requires frs_candidate_bank=true: "
                "only the FRS candidate-bank mode is supported."
            )
        if self._pi0 is None:
            raise ValueError("frs_candidate_bank requires pi0_wrapper.")
        if self.override_gripper:
            raise ValueError(
                "frs_candidate_bank requires override_gripper=false: the gripper "
                "toggle has no corresponding pi0 noise trajectory for Q(s, z)."
            )
        if self._frs_noise_sigma != 0.0:
            raise ValueError(
                "frs_candidate_bank requires frs_noise_sigma=0 so the noise "
                "scored by Q is exactly the noise executed by pi0."
            )
        if bool(interleave_after_steer):
            raise ValueError(
                "frs_candidate_bank requires interleave_after_steer=false: "
                "Q(s, z) must value only the cached noise trajectory."
            )
        if steer_chunks is not None:
            raise ValueError(
                "frs_candidate_bank requires steer_chunks=None: an unmodeled "
                "pi0 tail would make z an incomplete action description."
            )

        # When enabled, buffer per-inner-env-step frames from the underlying
        # LIBERO env's camera images and emit them in info["chunk_frames"] so
        # the eval worker can produce a real-time video with all cameras. Each
        # captured frame is a dict {image_key: HxWx3 uint8}, mirroring the
        # DSRL eval path. Off by default to avoid bloating info dicts during
        # training.
        self.capture_chunk_frames = False
        # Camera keys to grab from the underlying obs. Front + wrist match
        # DSRL's eval video layout.
        self._frame_image_keys = ("observation/image", "observation/wrist_image")

        # Cache action_horizon and quantiles for FRS reference construction.
        horizon = getattr(self._pi0, "action_horizon", None)
        if horizon is None:
            raise ValueError(
                "pi0_wrapper is missing action_horizon; needed to size FRS reference chunk."
            )
        self._action_horizon = int(horizon)
        self._q01, self._q99 = _extract_libero_action_quantiles(self._pi0.policy)

        # pi0's latent noise is (action_horizon, latent_dim) with latent_dim the
        # model's (padded) action dim, 32 for pi0.5-LIBERO.
        latent_dim = getattr(self._pi0.policy, "action_dim", None)
        if latent_dim is None:
            raise ValueError(
                "pi0 policy is missing action_dim; cannot declare the FRS "
                "candidate-bank observation space."
            )
        self._z_latent_dim = int(latent_dim)
        new_spaces = dict(self.observation_space.spaces)
        new_spaces[FRS_CANDIDATE_BANK_KEY] = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(num_actions, self._action_horizon, self._z_latent_dim),
            dtype=np.float16,
        )
        self.observation_space = gym.spaces.Dict(new_spaces)

    @property
    def language_instruction(self):
        return self.env.language_instruction

    @language_instruction.setter
    def language_instruction(self, value):
        self.env.language_instruction = value

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        return self._augment_with_frs_candidate_bank(obs), info

    def _reference_chunk_for_spec(self, spec: _SteerActionSpec) -> np.ndarray:
        """Build the raw reference chunk associated with one steer action."""
        direction = np.zeros(3, dtype=np.float32)
        direction[spec.axis] = float(spec.sign)
        return _make_reference_chunk(
            direction=direction,
            action_horizon=self._action_horizon,
            step_scale=self.step_scale,
            action_q01=self._q01,
            action_q99=self._q99,
        )

    @staticmethod
    def _batch_pi0_observation(obs: dict, batch_size: int) -> dict:
        """Broadcast numeric observation leaves while leaving the prompt scalar."""
        batched = {}
        for key, value in obs.items():
            if isinstance(value, np.ndarray) and value.ndim > 0:
                batched[key] = np.repeat(value[None, ...], batch_size, axis=0)
            else:
                batched[key] = value
        return batched

    def build_frs_candidate_bank_for_obs(self, obs: dict) -> np.ndarray:
        """Build the candidate bank for an arbitrary pi0-formatted observation.

        Exposed for offline use (the warmstart-demo loader replays recorded demo
        observations through this to recover the bank that was never stored in
        the demo file). Online stepping goes through
        ``_build_frs_candidate_bank``, which is this function applied to
        ``self._last_obs``.
        """
        return self._build_frs_candidate_bank(obs=obs)

    def _build_frs_candidate_bank(self, obs: Optional[dict] = None) -> np.ndarray:
        """Return one full noise trajectory per discrete coarse action.

        ``obs`` defaults to the wrapper's cached ``_last_obs`` (the online path).
        """
        if not self._frs_candidate_bank_enabled:
            raise RuntimeError("FRS candidate-bank mode is disabled.")
        source_obs = self._last_obs if obs is None else obs
        if source_obs is None:
            raise RuntimeError("Cannot build FRS candidates before reset().")

        steer_items = sorted(self._steer_action_specs.items())
        if not steer_items:
            raise RuntimeError("FRS candidate-bank mode requires at least one steer action.")

        references = np.stack(
            [self._reference_chunk_for_spec(spec) for _, spec in steer_items],
            axis=0,
        )
        batched_obs = self._batch_pi0_observation(
            copy.deepcopy(source_obs),
            len(steer_items),
        )
        steer_noise = self._pi0.reverse_flow(
            batched_obs,
            references,
            num_steps=self._flow_steps,
            # REVERSE (action->latent candidate gen) always stays euler; frs_solver
            # controls only the forward (policy latent->action) decode.
        )
        steer_noise = np.asarray(steer_noise, dtype=np.float32)
        expected_steer_shape = (
            len(steer_items),
            self._action_horizon,
            self._z_latent_dim,
        )
        if steer_noise.shape != expected_steer_shape:
            raise ValueError(
                "Batched reverse_flow returned an unexpected shape: "
                f"expected {expected_steer_shape}, got {steer_noise.shape}."
            )

        bank = np.empty(
            (self.action_space.n, self._action_horizon, self._z_latent_dim),
            dtype=np.float32,
        )
        filled = np.zeros(self.action_space.n, dtype=bool)
        for row, (idx, _) in enumerate(steer_items):
            bank[idx] = steer_noise[row]
            filled[idx] = True

        if self.pi0_action_idx is not None:
            bank[self.pi0_action_idx] = np.random.randn(
                self._action_horizon,
                self._z_latent_dim,
            ).astype(np.float32)
            filled[self.pi0_action_idx] = True

        if not bool(filled.all()):
            missing = np.flatnonzero(~filled).tolist()
            raise RuntimeError(
                "Every coarse action must have a noise candidate; missing action "
                f"indices {missing}."
            )

        # The observation and execution paths share this quantized array. Casting
        # the selected row back to float32 for JAX preserves the exact represented
        # candidate that the PyTorch critic scored.
        return bank.astype(np.float16)

    def _augment_with_frs_candidate_bank(self, obs: dict) -> dict:
        if not self._frs_candidate_bank_enabled:
            return obs
        self._cached_frs_candidate_bank = self._build_frs_candidate_bank()
        augmented = dict(obs)
        augmented[FRS_CANDIDATE_BANK_KEY] = self._cached_frs_candidate_bank.copy()
        return augmented

    @property
    def last_obs(self):
        return self._last_obs

    def action_visualization_metadata(
        self,
        action_idx: Optional[int],
        executed_action: Optional[np.ndarray] = None,
    ) -> dict:
        """Describe one executed substep for frame-level eval-video annotations."""
        idx = -1 if action_idx is None else int(action_idx)
        is_pi0 = action_idx is None or (
            self.pi0_action_idx is not None and idx == self.pi0_action_idx
        )
        if is_pi0:
            metadata = {
                "action_index": idx,
                "action_name": "pi0 default",
                "kind": "defer",
                "source": "pi0",
                "vector_world": None,
            }
            if executed_action is None:
                return metadata
            action = np.asarray(executed_action, dtype=np.float32).reshape(-1)
            if action.size < 3 or not np.isfinite(action[:3]).all():
                return metadata
            xyz = action[:3]
            norm = float(np.linalg.norm(xyz))
            if norm > 1e-6:
                metadata["kind"] = "translation"
                metadata["vector_world"] = (xyz / norm).astype(np.float32)
            return metadata

        spec = self._steer_action_specs.get(idx)
        if spec is not None:
            vector = np.zeros(3, dtype=np.float32)
            vector[spec.axis] = float(spec.sign)
            return {
                "action_index": idx,
                "action_name": spec.name,
                "kind": "translation",
                "vector_world": vector,
            }

        if self.gripper_toggle_idx is not None and idx == self.gripper_toggle_idx:
            kind = "gripper"
            action_name = "toggle_gripper"
        else:
            kind = "other"
            action_name = (
                self.action_names[idx]
                if 0 <= idx < len(self.action_names)
                else f"action_{idx}"
            )
        return {
            "action_index": idx,
            "action_name": action_name,
            "kind": kind,
            "vector_world": None,
        }

    def _shrink_latent(self, z: np.ndarray) -> np.ndarray:
        """Multiply the executed noise latent by ``latent_shrink`` (shrinks
        magnitude, keeps direction) just before the forward decode. Default 1.0
        is an exact no-op (byte-identical), so the default path returns ``z``
        untouched. NOTE: this scales the WHOLE latent vector, including the
        action-padding dims; shrinking only the real action dims is a future
        option."""
        if self._latent_shrink == 1.0:
            return z
        return (self._latent_shrink * z).astype(z.dtype)

    def _denoise_candidate_noise(self, candidate: np.ndarray) -> np.ndarray:
        """Denoise one explicit ``(action_horizon, latent_dim)`` noise vector."""
        candidate = np.asarray(candidate, dtype=np.float32)
        expected = (self._action_horizon, self._z_latent_dim)
        if candidate.shape != expected:
            raise ValueError(
                f"Candidate noise must have shape {expected}, got {candidate.shape}."
            )
        candidate = self._shrink_latent(candidate)
        result = self._pi0.infer(
            copy.deepcopy(self._last_obs),
            noise=candidate[None, ...],
            solver=self._frs_solver,
        )
        chunk = np.asarray(result["actions"], dtype=np.float32)
        if chunk.ndim == 3 and chunk.shape[0] == 1:
            chunk = chunk[0]
        # override_gripper is always False here, so pi0 keeps the gripper channel.
        return chunk

    def _sample_cached_candidate_chunk(self, idx: int) -> np.ndarray:
        """Denoise the exact candidate row published with the current obs."""
        if self._cached_frs_candidate_bank is None:
            raise RuntimeError(
                "No cached FRS candidate bank is available; call reset() before step()."
            )
        return self._denoise_candidate_noise(self._cached_frs_candidate_bank[idx])

    def _nearest_candidate_idx(self, noise: np.ndarray) -> Optional[int]:
        """Attribute an executed noise vector to the candidate row it came from.

        Particle tilting and explicit-noise evaluation execute a vector that is
        near -- but not equal to -- one of the published centers, so there is no
        index to report. For visualization we recover the intent by nearest
        center in L2, which is exact for an untilted center and correct for a
        tilted barycenter as long as the perturbation is smaller than the spacing
        between directions (the reason particle_sigma is kept well under the
        critic's training ball).

        Returns None when no bank is cached, in which case callers fall back to
        the "pi0 default" label.
        """
        bank = self._cached_frs_candidate_bank
        if bank is None:
            return None
        bank = np.asarray(bank, dtype=np.float32)
        flat = bank.reshape(bank.shape[0], -1)
        target = np.asarray(noise, dtype=np.float32).reshape(-1)
        if flat.shape[1] != target.shape[0]:
            return None
        return int(np.argmin(np.linalg.norm(flat - target[None, :], axis=1)))

    def _as_explicit_noise(self, action) -> Optional[np.ndarray]:
        """Return ``action`` as an explicit noise vector, or None if it's an index.

        Only ever fires in candidate-bank mode. A scalar (or size-1 array) is a
        discrete index; anything whose trailing shape matches
        ``(action_horizon, latent_dim)`` is a continuous noise-space action (the
        particle actor's tilted noise, or a vector emitted with
        ``emit_noise_vector=True``). Anything else raises rather than being coerced,
        since silently reinterpreting a wrong-shaped vector as an index would
        execute an unrelated steer.
        """
        if not self._frs_candidate_bank_enabled:
            return None
        if hasattr(action, "detach"):
            action = action.detach().cpu().numpy()
        if np.isscalar(action):
            return None
        arr = np.asarray(action)
        if arr.ndim == 0 or arr.size == 1:
            return None
        expected = (self._action_horizon, self._z_latent_dim)
        # Accept (H, D) and a leading batch/env axis of 1, i.e. (1, H, D).
        squeezed = arr.reshape(expected) if arr.shape == (1, *expected) else arr
        if squeezed.shape != expected:
            raise ValueError(
                f"Action must be a discrete index or a noise vector of shape "
                f"{expected} (optionally with a leading 1); got shape {arr.shape}."
            )
        return np.asarray(squeezed, dtype=np.float32)

    def _resolve_first_chunk(self, idx: int) -> Tuple[np.ndarray, bool]:
        """Pick the chunk for a discrete action index.

        Returns (chunk, used_pi0). ``used_pi0`` is True only for the
        selectable defer-to-pi0 row.
        """
        if not self.action_space.contains(idx):
            raise ValueError(
                f"Discrete action {idx} is outside {self.action_space} "
                f"for coarse_action_space={self.coarse_action_space!r}, "
                f"include_pi0_action={self.include_pi0_action}, "
                f"override_gripper={self.override_gripper}"
            )
        used_pi0 = (
            self.pi0_action_idx is not None and idx == self.pi0_action_idx
        )
        return self._sample_cached_candidate_chunk(idx), used_pi0

    def _execute_chunk(
        self,
        chunk: np.ndarray,
        chunk_frames: Optional[list],
        visualization_action_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, float, bool, bool, dict, int]:
        """Execute a single action chunk in mujoco for up to replan_steps.

        Returns (last_obs, last_reward, done, truncated, last_info, steps).
        Reward is the *last* substep's reward only (matches DSRL semantics: a
        chunk is one outer decision with {-1, 0} reward, not a sum over
        substeps). Early-exits on done/truncated. Appends per-step frames to
        ``chunk_frames`` if capture is enabled, with action and end-effector
        metadata aligned to every captured frame.
        """
        exec_len = min(self._replan_steps, len(chunk))
        last_reward = 0.0
        done = False
        truncated = False
        info: dict = {}
        last_obs = self._last_obs
        steps_executed = 0
        for i in range(exec_len):
            obs, reward, done, truncated, step_info = self.env.step(chunk[i].astype(np.float32))
            last_reward = float(reward)
            last_obs = obs
            info = dict(step_info) if step_info is not None else {}
            steps_executed = i + 1
            if chunk_frames is not None and isinstance(obs, dict):
                # Grab every configured camera; store as a dict per env-step so
                # downstream eval code can stack front + wrist side by side.
                frame_bundle = {}
                for k in self._frame_image_keys:
                    if k in obs and isinstance(obs[k], np.ndarray):
                        frame_bundle[k] = obs[k].copy()
                if frame_bundle:
                    metadata = self.action_visualization_metadata(
                        visualization_action_idx,
                        executed_action=chunk[i],
                    )
                    state = obs.get("observation/state")
                    if state is not None:
                        state = np.asarray(state, dtype=np.float32).reshape(-1)
                        if state.size >= 3:
                            metadata["eef_world"] = state[:3].copy()
                    from anchorq.utils.steering_visualization import (
                        STEERING_METADATA_KEY,
                    )

                    frame_bundle[STEERING_METADATA_KEY] = metadata
                    chunk_frames.append(frame_bundle)
            if done or truncated:
                break
        return last_obs, last_reward, done, truncated, info, steps_executed

    def step(self, action):
        # Continuous noise-space action (particle / explicit-noise actors): the agent
        # hands us a full (action_horizon, latent_dim) vector to denoise directly
        # instead of an index into the candidate bank. Detected by shape, so the
        # discrete path is untouched.
        explicit_noise = self._as_explicit_noise(action)

        if explicit_noise is not None:
            idx = None
            # Attribute the executed vector back to the nearest candidate row so
            # eval videos can label it. Without this every vector action reports
            # as "pi0 default" (action_visualization_metadata treats idx=None as
            # the defer branch), which makes the overlays useless for the
            # candidate-Q / particle-tilt arms.
            viz_idx = self._nearest_candidate_idx(explicit_noise)
            chunk = self._denoise_candidate_noise(explicit_noise)
            used_pi0 = viz_idx is not None and viz_idx == self.pi0_action_idx
        else:
            idx = int(action.item()) if hasattr(action, "item") else int(action)
            viz_idx = idx
            chunk, used_pi0 = self._resolve_first_chunk(idx)

        chunk_frames: list[np.ndarray] = [] if self.capture_chunk_frames else None

        last_obs, last_reward, done, truncated, info, steps_executed = self._execute_chunk(
            chunk,
            chunk_frames,
            visualization_action_idx=viz_idx,
        )
        self._last_obs = last_obs

        info["discrete_action"] = idx
        if explicit_noise is not None:
            # No bank index was used; record the vector actually denoised so the
            # critic can be trained on the exact executed z.
            info["executed_noise"] = explicit_noise
            # Nearest candidate row, for eval-video labels and for post-hoc
            # "which direction did the policy pick" analysis. Not an action index:
            # the executed vector is generally off-center.
            info["nearest_candidate_idx"] = viz_idx
            if viz_idx is not None:
                bank = self._cached_frs_candidate_bank
                if bank is not None:
                    info["candidate_offset"] = float(
                        np.linalg.norm(
                            explicit_noise.reshape(-1)
                            - np.asarray(bank[viz_idx], dtype=np.float32).reshape(-1)
                        )
                    )
        info["chunk_len_executed"] = steps_executed
        info["pi0_action_used"] = used_pi0
        if chunk_frames is not None:
            info["chunk_frames"] = chunk_frames

        last_obs = self._augment_with_frs_candidate_bank(last_obs)

        return last_obs, last_reward, done, truncated, info


def _find_discrete_wrappers(env: gym.Env) -> list["DiscreteCardinalActionWrapper"]:
    """Find discrete wrappers through regular and vectorized wrapper trees."""
    found: list[DiscreteCardinalActionWrapper] = []
    seen: set[int] = set()

    def _visit(cur) -> None:
        if cur is None or id(cur) in seen or len(seen) >= 100:
            return
        seen.add(id(cur))
        if isinstance(cur, DiscreteCardinalActionWrapper):
            found.append(cur)
            return

        inner = getattr(cur, "env", None)
        if inner is not None and inner is not cur:
            _visit(inner)

        sub_envs = getattr(cur, "envs", None)
        if sub_envs is not None:
            for sub_env in sub_envs:
                _visit(sub_env)

    _visit(env)
    return found


def _find_discrete_wrapper(env: gym.Env) -> Optional["DiscreteCardinalActionWrapper"]:
    """Return the first discrete wrapper in a regular or vectorized wrapper tree."""
    wrappers = _find_discrete_wrappers(env)
    return wrappers[0] if wrappers else None


def find_frs_candidate_bank_wrapper(env):
    """Find either the serial or parent-side vector candidate controller."""
    seen: set[int] = set()

    def _visit(cur):
        if cur is None or id(cur) in seen or len(seen) >= 100:
            return None
        seen.add(id(cur))
        if (
            getattr(cur, "_frs_candidate_bank_enabled", False)
            and callable(getattr(cur, "build_frs_candidate_bank_for_obs", None))
        ):
            return cur
        inner = getattr(cur, "env", None)
        if inner is not None and inner is not cur:
            found = _visit(inner)
            if found is not None:
                return found
        sub_envs = getattr(cur, "envs", None)
        if sub_envs is not None:
            for sub_env in sub_envs:
                found = _visit(sub_env)
                if found is not None:
                    return found
        return None

    return _visit(env)
