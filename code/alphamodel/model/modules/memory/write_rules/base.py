"""Write-rule protocol: how one control step's tokens update a fast-weight state, and how queries read it.

A rule is stateless. The TTT shell (ttt.TTTLayer) registers the parameters the rule creates and passes them back
cast to the accumulation dtype; drivers own the states. Inputs are per-head tokens already projected, normalized
and rotated by the shell, plus per-token step sizes; outputs are new states and per-head reads. Every operation is
an ordinary differentiable tensor expression, so the outer loss reaches W0 through the inner update.

New rules (muon, delta, deltaproduct, temporal are reserved names) implement this protocol, register their name in
registry.py and add fixture tests; states of other shapes describe themselves through state_spec.
"""

from typing import Protocol

import torch
from torch import nn

State = dict[str, torch.Tensor]  # name -> [B, ...] fast weights in float32 or wider


class WriteRule(Protocol):
    """Fast-weight update and read used by the TTT shell.

    Components:
        create_parameters: learnable initial state and rule-specific weights, registered by the shell under the
            returned names (checkpoint keys).
        state_spec, init_state: per-row state shapes and the W0 broadcast.
        write, read: one masked update per control step and the read of the updated state.
    """

    def create_parameters(self) -> dict[str, nn.Parameter]:
        """Return initialized parameters; called once by the shell after its own projections are initialized."""
        ...

    def state_spec(self) -> dict[str, tuple[int, ...]]:
        """Return each state tensor's shape without the batch axis, for checkpoints and telemetry."""
        ...

    def init_state(self, params: dict[str, torch.Tensor], batch_size: int) -> State:
        """Broadcast the learnable initial state to batch_size rows without detaching it.

        Args:
            params: The rule's parameters, cast by the shell to the accumulation dtype.
            batch_size: Number B of independent rows.

        Returns:
            State with tensors [B, *state_spec[name]].
        """
        ...

    def write(
        self,
        params: dict[str, torch.Tensor],
        state: State | None,
        k: torch.Tensor,
        v: torch.Tensor,
        coef: torch.Tensor,
        reset: torch.Tensor,
        pos: torch.Tensor,
        order: torch.Tensor,
    ) -> State:
        """Apply one control step's write.

        Args:
            params: The rule's parameters in the accumulation dtype.
            state: Current state [B, ...], or None for the initial state of every row (used as broadcast views,
                without materializing W0 per row).
            k: Keys [B, S, H, d].
            v: Values [B, S, H, d].
            coef: Per-token/head step sizes [B, S, H], exact zeros on masked tokens, already averaged over the
                written tokens by the shell.
            reset: Bool [B]; True rows restart from the initial state before writing.
            pos: Integer step positions [B].
            order: Integer token order within the step [B, S]; order-sensitive rules use it.

        Returns:
            New state; rows without a nonzero coefficient keep their (possibly reset) state exactly.
        """
        ...

    def read(self, params: dict[str, torch.Tensor], state: State, q: torch.Tensor) -> torch.Tensor:
        """Read the state with queries q [B, S, H, d]; returns per-head features [B, S, H, d]."""
        ...
