"""Auxiliary-loss slot of the execution memory (memory.aux): rules that train the fast weights besides the actions.
"""

from alphamodel.model.modules.memory.aux_rules.base import AuxRule, AuxSequence, ReadOnly
from alphamodel.model.modules.memory.aux_rules.const_readout import ConstReadout
from alphamodel.model.modules.memory.aux_rules.order_head import OrderHead
from alphamodel.model.modules.memory.aux_rules.recall import RecallReadout, RecallRegister, RecallRule
