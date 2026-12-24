"""Build the execution memory from framework.memory: driver, write rule, placement and auxiliary rule by name.

Input is the merged memory subtree with the DiT width and depth; output is a MemoryDriver module. Names listed as
reserved are known variants that are not implemented and raise NotImplementedError; unknown names raise ValueError.
The driver table supports the step driver.
AUX_RULES holds the memory.aux rules (aux_rules); memory.aux.name null builds none.
"""

from typing import Any

from alphamodel.model.modules.memory.aux_rules.base import AuxRule
from alphamodel.model.modules.memory.aux_rules.const_readout import ConstReadout
from alphamodel.model.modules.memory.aux_rules.order_head import OrderHead
from alphamodel.model.modules.memory.aux_rules.recall import RecallReadout, RecallRegister
from alphamodel.model.modules.memory.drivers.base import MemoryDriver
from alphamodel.model.modules.memory.drivers.step_memory import StepMemory
from alphamodel.model.modules.memory.placement import build_placement
from alphamodel.model.modules.memory.write_rules.gd import GradientDescentRule

DRIVERS = {"step": StepMemory}
WRITE_RULES = {"gd": GradientDescentRule}
RESERVED_WRITE_RULES = ("muon", "delta", "deltaproduct", "temporal")
AUX_RULES: dict[str, type[AuxRule]] = {
    "const_readout": ConstReadout,
    "order_head": OrderHead,
    "recall_register": RecallRegister,
    "recall_readout": RecallReadout,
}


def aux_name(cfg: Any) -> str | None:
    """memory.aux.name, or None when the section or the key is absent."""
    aux = cfg.get("aux") if hasattr(cfg, "get") else None
    return None if aux is None else aux.get("name")


def build_memory(cfg: Any, hidden_dim: int, num_blocks: int, execution_horizon: int | None = None) -> MemoryDriver:
    """Construct the configured driver with one shell per selected block.

    Args:
        cfg: framework.memory subtree (contract v1 section 3).
        hidden_dim: DiT width D_e.
        num_blocks: DiT depth, used when memory.blocks is null.
        execution_horizon: framework.execution_horizon, the action positions memory.write_actions 'executed' writes
            (and the write branch carries with write_branch.actions 'executed'); None takes every position inside
            the episode.

    Returns:
        The driver; parameters are created in the pre-split order (shells by block, then registers), then the
        memory.aux rule's parameters when one is named.
    """
    if cfg.driver not in DRIVERS:
        raise ValueError(f"memory.driver must be one of {tuple(DRIVERS)}, got {cfg.driver!r}")
    if cfg.write_rule in RESERVED_WRITE_RULES:
        raise NotImplementedError(f"memory.write_rule={cfg.write_rule!r} is reserved (contract v1 section 2.1)")
    if cfg.write_rule not in WRITE_RULES:
        raise ValueError(f"memory.write_rule must be one of {tuple(WRITE_RULES)}, got {cfg.write_rule!r}")
    name = aux_name(cfg)
    if name is not None and name not in AUX_RULES:
        raise ValueError(f"memory.aux.name must be null or one of {tuple(AUX_RULES)}, got {name!r}")
    placement = build_placement(cfg.placement, cfg.blocks, num_blocks)
    rule = WRITE_RULES[cfg.write_rule](cfg.ttt)
    driver = DRIVERS[cfg.driver](cfg, hidden_dim, placement, rule, execution_horizon=execution_horizon)
    if name is not None and driver.write_source == "branch":
        raise NotImplementedError(
            f"memory.aux.name={name!r} observes the registers and action reads of one pass: it needs "
            "memory.write_source 'main' (the write branch splits them over two passes)"
        )
    if name is not None:
        # Built after the driver's shells and registers, so the null slot keeps the random-number order unchanged.
        driver.aux = AUX_RULES[name](cfg.aux, cfg, hidden_dim, placement.blocks)
    return driver
