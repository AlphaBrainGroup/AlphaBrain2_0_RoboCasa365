"""Build a fast-branch action head from its config, DiT width and framework-assigned token types."""

from typing import Any

from torch import nn

from alphamodel.model.modules.action_model.graph_sampler import GraphedSampler
from alphamodel.model.modules.action_model.layerwise_fm_head import LayerwiseFlowMatchingHead
from alphamodel.model.modules.action_model.regression_head import ContextRegressionHead

_HEADS = {"layerwise_fm": LayerwiseFlowMatchingHead, "regression": ContextRegressionHead}


def get_action_model(action_cfg: Any, dit_hidden_dim: int, fast_token_types: list[str],
                     *, execution_horizon: int | None = None) -> nn.Module:
    """Build the configured head with a shared fast-token type table.

    Args:
        action_cfg: Action-head config subtree; head_type is "layerwise_fm" or "regression".
        dit_hidden_dim: Width of the action-side tokens.
        fast_token_types: Names indexed by FastTokens.token_type; empty disables fast-token parameters.
        execution_horizon: Optional E used to resolve WarmPrior's training warm_steps='remaining'. Legacy
            callers leave this absent; a preview configuration supplies it from the framework.

    Returns:
        The action head with the common loss / sample interface.
    """
    if action_cfg.head_type not in _HEADS:
        raise ValueError(f"action_model.head_type must be one of {sorted(_HEADS)}, got {action_cfg.head_type!r}")
    options = ({"execution_horizon": execution_horizon}
               if execution_horizon is not None and action_cfg.head_type == "layerwise_fm" else {})
    return _HEADS[action_cfg.head_type](action_cfg, dit_hidden_dim, fast_token_types, **options)
