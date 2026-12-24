"""Build enabled DiT plugins from configuration without coupling them to other module subpackages.

The factory takes plugin configs and DiT dimensions and returns registered nn.Module instances.
Condition production and plugin invocation belong to the framework and action head respectively.
"""

from typing import Any

from torch import nn

from alphamodel.model.modules.dit_plugins.condition_attention import ConditionAttentionPlugin

DIT_PLUGIN_REGISTRY: dict[str, type[nn.Module]] = {"condition_attention": ConditionAttentionPlugin}


def get_dit_plugins(plugins_cfg: Any, hidden_dim: int, num_heads: int, num_blocks: int) -> nn.ModuleList:
    """Build only enabled plugins, in configuration order.

    Args:
        plugins_cfg: Name-to-config mapping; each config declares enabled and blocks (None means all blocks).
        hidden_dim: DiT token width D_e.
        num_heads: DiT attention head count, shared by S2.
        num_blocks: DiT depth, defining valid zero-based block indices.

    Returns:
        Registered modules implementing DiTPlugin; an empty list creates no parameters or random draws.
    """
    plugins = nn.ModuleList()
    for name, cfg in plugins_cfg.items():
        if name not in DIT_PLUGIN_REGISTRY:
            raise ValueError(f"unknown DiT plugin {name!r}; expected one of {sorted(DIT_PLUGIN_REGISTRY)}")
        blocks = cfg.blocks
        if blocks is not None:
            if any(type(idx) is not int or not 0 <= idx < num_blocks for idx in blocks):
                raise ValueError(f"{name}.blocks must hold integer indices in [0, {num_blocks}), got {blocks!r}")
            if len(set(blocks)) != len(blocks):
                raise ValueError(f"{name}.blocks must not contain duplicate indices, got {blocks!r}")
        if cfg.enabled:
            plugins.append(DIT_PLUGIN_REGISTRY[name](cfg, hidden_dim, num_heads, num_blocks))
    return plugins
