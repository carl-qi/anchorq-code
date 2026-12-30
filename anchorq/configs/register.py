"""Register structured config schemas with Hydra's ConfigStore (used by ``scripts/train_dsrl.py``)."""

from hydra.core.config_store import ConfigStore
from anchorq.configs.configs import PolicyConfig, ValueFunctionConfig


def register_configs():
    """Register the policy / value-function schemas with Hydra's ConfigStore.

    ``policy/mlp_frs_e32.yaml`` and ``value_function/mlp.yaml`` list ``mlp_schema`` first in
    their defaults, so the composed ``policy`` / ``value_function`` nodes are typed
    by these schemas (for example, ``value_function.mlp.dropout_rate=0`` gives the
    float 0.0). The schemas have their own names because Hydra deprecates matching
    a schema to a config file by a shared name.
    """
    cs = ConfigStore.instance()
    cs.store(group="policy", name="mlp_schema", node=PolicyConfig)
    cs.store(group="value_function", name="mlp_schema", node=ValueFunctionConfig)
