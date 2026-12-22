# Modified by the AnchorQ authors (2026) from Physical-Intelligence/openpi (Apache-2.0),
# via nakamotoo/openpi and jesbu1/dsrl_openpi@b0e3cfb: added Policy.reverse_flow and a
# `solver` argument for Policy.infer. See third_party/openpi/NOTICE.
from collections.abc import Sequence
import logging
import pathlib
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        # `solver` is a static Python string that selects an integration branch
        # (euler vs heun) inside the traced function, so it must be a static jit
        # arg -- a str is not a valid JAX type and would fail if traced. `num_steps`
        # stays dynamic (it is an int/array used only in arithmetic and the loop
        # bound). Default path (solver="euler") is unchanged.
        self._sample_actions = nnx_utils.module_jit(model.sample_actions, static_argnames="solver")
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._rng = rng or jax.random.key(0)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self.action_dim = model.action_dim
        self.action_horizon = model.action_horizon
        self._get_prefix_rep = nnx_utils.module_jit(model.get_prefix_rep)
        self._flow_reverse = nnx_utils.module_jit(model.flow_reverse, static_argnames="solver")

    @override
    def infer(self, obs: dict, noise: jnp.ndarray | None = None, solver: str = "euler") -> dict:  # type: ignore[misc]
        # `solver` selects the flow-integration scheme for the forward decode:
        # "euler" (default, backward-compatible) or "heun" (2nd-order). It is a
        # static Python string passed through to the jitted `sample_actions`.
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        # Make a batch and convert to jax.Array.
        if inputs["state"].ndim > 1:
            batch_size = inputs["state"].shape[0]
            def _add_batch_dim(x):
                return jnp.broadcast_to(
                    x[jnp.newaxis, ...],
                    (batch_size,) + x.shape
                )
                
            inputs = jax.tree.map(lambda x: jnp.asarray(x), inputs)
            for key in inputs:
                if key not in ["image", "state"]:
                    inputs[key] = jax.tree.map(lambda x: _add_batch_dim(x), inputs[key])
        else:
            batch_size = 1
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        # self._rng, sample_rng = jax.random.split(self._rng)
        if noise is None:
            self._rng, sample_rng = jax.random.split(self._rng)
            noise = jax.random.normal(sample_rng, (batch_size, self.action_horizon, self.action_dim))
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(
                _model.Observation.from_dict(inputs), noise=noise, solver=solver, **self._sample_kwargs
            ),
        }

        # Unbatch and convert to np.ndarray.
        if batch_size == 1:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
    
        return self._output_transform(outputs)
    
    def reverse_flow(self, obs: dict, actions: np.ndarray, num_steps: int = 10, solver: str = "euler") -> np.ndarray:
        """Run flow reversal on a reference action chunk to recover its noise.

        The reference actions go through the same input transform pipeline as
        ``infer`` (Normalize + PadStatesAndActions), so callers pass raw action-space
        chunks (e.g. 7-dim delta-EE for LIBERO) and normalization is handled here.

        Args:
            obs: observation dict (same format as ``infer``).
            actions: reference action chunk of shape (action_horizon, raw_action_dim) or
                (B, action_horizon, raw_action_dim), in the same raw units the base
                policy's ``infer`` outputs.
            num_steps: number of integration steps (default 10, as in FRS App. C.5).
            solver: integration scheme, "euler" (default, backward-compatible) or
                "heun" (2nd-order predictor-corrector). Static string passed through
                to the jitted `flow_reverse`.

        Returns:
            The recovered noise ``a_hat_0`` in the model's padded latent action space,
            shape (action_horizon, action_dim) or (B, action_horizon, action_dim).
        """
        # Route the reference actions through the same transform chain as `infer` by
        # inserting them into the input dict. LiberoInputs preserves "actions" when
        # present, Normalize applies action norm stats, and PadStatesAndActions pads to
        # the model's action_dim.
        inputs = dict(obs)
        a = np.asarray(actions)
        inputs["actions"] = a
        inputs = self._input_transform(inputs)

        if inputs["state"].ndim > 1:
            batch_size = inputs["state"].shape[0]
            def _add_batch_dim(x):
                return jnp.broadcast_to(x[jnp.newaxis, ...], (batch_size,) + x.shape)
            inputs = jax.tree.map(lambda x: jnp.asarray(x), inputs)
            for key in inputs:
                if key not in ["image", "state", "actions"]:
                    inputs[key] = jax.tree.map(lambda x: _add_batch_dim(x), inputs[key])
        else:
            batch_size = 1
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)

        a_padded = inputs.pop("actions")
        assert a_padded.shape[-1] == self.action_dim, (
            f"After transforms, actions last-dim {a_padded.shape[-1]} != model action_dim {self.action_dim}"
        )
        noise = self._flow_reverse(
            _model.Observation.from_dict(inputs), actions=a_padded, num_steps=num_steps, solver=solver
        )
        noise = np.asarray(noise)
        if batch_size == 1:
            noise = noise[0]
        return noise

    @override
    def get_prefix_rep(self, obs: dict):
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        inputs = jax.tree.map(lambda x: jnp.asarray(x), inputs)
        # add batch dim and broadcast for keys that are not "images" and "state"
        if inputs["state"].ndim > 1:
            batch_size = inputs["state"].shape[0]
            def _add_batch_dim(x):
                return jnp.broadcast_to(
                    x[jnp.newaxis, ...],
                    (batch_size,) + x.shape
                )
            for key in inputs:
                if key not in ["image", "state"]:
                    inputs[key] = jax.tree.map(lambda x: _add_batch_dim(x), inputs[key])
        else:
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        return self._get_prefix_rep(_model.Observation.from_dict(inputs))

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results