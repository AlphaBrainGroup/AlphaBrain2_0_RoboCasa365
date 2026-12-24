"""Harness conditions: three switchable implementations behind one interface (`harness.mode`).

"steerable"  method 2: conditions written into the VLM input, action loss only
"h_token"    method 1: method 2 + K_h learnable Harness tokens, Harness segment hidden from the DiT,
             intermediate-supervision heads and a readout for the Harness
"module"     method 3: separate aggregation module after the VLM; external conditions replace its tokens
"""

from alphamodel.model.modules.harness.attention import (
    BLOCK_CONDITIONS,
    BLOCK_H_TOKENS,
    BLOCK_OBSERVATION,
    BLOCK_PADDING,
    BLOCK_TAIL,
    attention_blocks,
    block_attention_mask,
    harness_position_mask,
)
from alphamodel.model.modules.harness.heads import (
    HEAD_NAMES,
    HarnessHeads,
    HeadSpec,
    aux_head_specs,
    condition_head_specs,
)
from alphamodel.model.modules.harness.methods import (
    HarnessMethod,
    HTokenHarness,
    ModuleHarness,
    SteerableHarness,
    get_harness_method,
)
from alphamodel.model.modules.harness.module import HarnessModule
from alphamodel.model.modules.harness.prompt import draw_trace_image, render_conditions
from alphamodel.model.modules.harness.tokens import HarnessTokens, single_token_id

HARNESS_MODES = (None, "steerable", "h_token", "module")
