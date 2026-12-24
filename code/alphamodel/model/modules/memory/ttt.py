"""TTT shell of one action-expert layer: everything around the write rule (contract v1 section 2.2).

Inputs are attention-output features [B, S, D], explicit fast-weight states, write masks, resets and step
positions; outputs are gated deltas [B, S, D] and new states. The shell applies the input RMSNorm, q/k/v
projections, RoPE on q and k, the step size eta = base_lr * sigmoid(x @ lr_proj + b) / lr_divisor, the per-row
average over written tokens, the output LayerNorm, o_proj and the tanh(alpha) gate, and calls the rule to write and
then read. It does not choose blocks, build masks or keep states between calls. Projection parameters keep the
reference input-first layout rather than nn.Linear's transposed layout.

The layer uses the attention output and rotary positions.

Speed: write_read runs the module-free function write_read_step, which a driver feeds with per-step
tables (StepTables: RoPE rotation, written-token divisor, token order) computed once for all of its blocks; this
eager path computes bit for bit what the shell computed before. memory.ttt.compile=default (default off) runs the
same function through torch.compile (Inductor's fused kernels); they round differently, so results then agree with
the eager path to float32 rounding, not bit for bit. CUDA graphs (reduce-overhead) are rejected, see compile_setting.

Separate write branch (memory.write_source branch): the action pass only reads (read, read_step: the gated
f_W(q) of the state the step starts from, W0 on reset rows) and a second pass over the write-branch tokens only
writes (write, write_step: the new state, no read). Both use the formulas of write_read_step and run eager or
through the same torch.compile setting. With runtime.sequence_merge_writes,
write_steps processes the packed control steps in order in one call per block.
"""

import functools
from collections.abc import Callable
from typing import Any, NamedTuple

import torch
from torch import nn

from alphamodel.model.modules.memory.ops import (
    layer_norm,
    rms_norm,
    rope_rotate,
    rope_same_pos,
    rope_tables,
    rope_token_pos,
)
from alphamodel.model.modules.memory.write_rules.base import State, WriteRule
from alphamodel.model.modules.memory.write_rules.gd import GradientDescentRule

COMPILE_MODES = ("off", "default")
SHELL_PARAMETERS = (
    "input_norm_scale",
    "q_proj",
    "k_proj",
    "v_proj",
    "lr_proj",
    "lr_bias",
    "post_norm_scale",
    "post_norm_bias",
    "o_proj",
    "alpha",
)


def compile_setting(value: Any) -> str:
    """memory.ttt.compile as an entry of COMPILE_MODES; null or a bare YAML off (read as False) means "off"."""
    if value is None or value is False:
        return "off"
    if value == "reduce-overhead":
        raise ValueError(
            "memory.ttt.compile=reduce-overhead is not supported: its CUDA graphs reuse their output and activation "
            "buffers on every replay, while sequence training keeps every block's states and activations of all steps "
            "until backward; use default"
        )
    if isinstance(value, str) and value in COMPILE_MODES:
        return value
    raise ValueError(f"memory.ttt.compile must be one of {list(COMPILE_MODES)}, got {value!r}")


def _option(cfg: Any, name: str, default: Any = None) -> Any:
    """An optional key of a DictConfig, dict or attribute namespace."""
    return cfg.get(name, default) if hasattr(cfg, "get") else getattr(cfg, name, default)


def validate_config(cfg: Any, width: int) -> None:
    """Check the shell's part of the memory.ttt subtree against the action-expert width.

    Args:
        cfg: memory.ttt configuration.
        width: Action-expert feature width D.

    Returns:
        None; raises ValueError naming the first invalid field.
    """
    for name, value in (("width", width), ("num_heads", cfg.num_heads), ("head_dim", cfg.head_dim)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"TTT {name} must be a positive integer, got {value!r}")
    if cfg.head_dim % 2 != 0:
        raise ValueError(f"memory.ttt.head_dim must be even for RoPE, got {cfg.head_dim!r}")
    divisor = cfg.lr_divisor
    if divisor is not None and (isinstance(divisor, bool) or not isinstance(divisor, (int, float)) or divisor <= 0):
        raise ValueError(f"memory.ttt.lr_divisor must be null or a positive number, got {divisor!r}")
    compile_setting(_option(cfg, "compile"))


class StepTables(NamedTuple):
    """Per-step inputs of write_read_step that do not depend on the block (one set per control step).

    Components:
        cosine, signed_sine: RoPE tables [B, 1, 1, d] at the rows' step positions (ops.rope_tables).
        divisor: Written tokens per row, at least 1, [B, 1, 1] in the accumulation dtype.
        order: Integer token order [B, S] (order-sensitive rules read it).
    """

    cosine: torch.Tensor
    signed_sine: torch.Tensor
    divisor: torch.Tensor
    order: torch.Tensor


def step_tables(
    write_mask: torch.Tensor, pos: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype
) -> StepTables:
    """StepTables of one control step.

    Args:
        write_mask: Bool [B, S], True for tokens allowed to write.
        pos: Integer step positions [B].
        head_dim: Even per-head width d.
        theta: Base of the rotary frequencies.
        dtype: Accumulation dtype of the shells.

    Returns:
        StepTables on write_mask's device.
    """
    cosine, signed_sine = rope_tables(pos, head_dim, theta, dtype, write_mask.device)
    divisor = write_mask.sum(dim=1).clamp_min(1).to(dtype=dtype)[:, None, None]  # [B, 1, 1]
    order = torch.arange(write_mask.shape[1], device=write_mask.device).expand(write_mask.shape[0], -1)  # [B, S]
    return StepTables(cosine, signed_sine, divisor, order)


def project_tokens(
    shell: dict[str, torch.Tensor], sizes: tuple, x: torch.Tensor, cosine: torch.Tensor, signed_sine: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Input RMSNorm, q/k/v projections, RoPE on q and k, and step sizes, all in x's dtype.

    Args:
        shell: Shell parameters by SHELL_PARAMETERS name, in x's dtype.
        sizes: (num_heads, head_dim, base_lr, lr_divisor).
        x: Token features [B, S, D].
        cosine, signed_sine: RoPE tables [B, 1, 1, d].

    Returns:
        q, k, v [B, S, H, d] and eta [B, S, H].
    """
    heads, head_dim, base_lr, lr_divisor = sizes
    x = rms_norm(x, shell["input_norm_scale"])
    q = rope_rotate((x @ shell["q_proj"]).reshape(*x.shape[:2], heads, head_dim), cosine, signed_sine)
    k = rope_rotate((x @ shell["k_proj"]).reshape(*x.shape[:2], heads, head_dim), cosine, signed_sine)
    v = (x @ shell["v_proj"]).reshape(*x.shape[:2], heads, head_dim)  # [B, S, H, d]
    eta = base_lr * torch.sigmoid(x @ shell["lr_proj"] + shell["lr_bias"])
    return q, k, v, eta / lr_divisor  # eta [B, S, H]


def gated_output(shell: dict[str, torch.Tensor], z: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
    """Output LayerNorm over the concatenated heads, o_proj and the tanh(alpha) gate: [B, S, D] in output_dtype."""
    z = z.flatten(-2)  # [B, S, H*d]
    z = layer_norm(z, shell["post_norm_scale"], shell["post_norm_bias"])
    projected = z @ shell["o_proj"]  # [B, S, D]
    return (torch.tanh(shell["alpha"]) * projected).to(dtype=output_dtype)


def write_read_step(
    rule: WriteRule,
    sizes: tuple,
    shell: dict[str, torch.Tensor],
    params: dict[str, torch.Tensor],
    x: torch.Tensor,
    state: State | None,
    write_mask: torch.Tensor,
    reset: torch.Tensor,
    pos: torch.Tensor,
    tables: StepTables,
    return_read: bool,
    output_dtype: torch.dtype,
) -> tuple:
    """Body of TTTLayer.write_read in the accumulation dtype x.dtype, free of module and config lookups.

    Every argument is a tensor, a mapping of tensors, the stateless rule or a constant, so torch.compile traces it
    once for all shells of a model (memory.ttt.compile). Arguments are those of TTTLayer.write_read, with shell and
    rule parameters and the state already cast to x.dtype; sizes is (num_heads, head_dim, base_lr, lr_divisor).

    Returns:
        (gated delta [B, S, D] in output_dtype, new state), then q and z with return_read.
    """
    # Step 1: per-token/head step sizes, averaged over each row's written tokens.
    q, k, v, eta = project_tokens(shell, sizes, x, tables.cosine, tables.signed_sine)
    coef = torch.where(write_mask[..., None], eta, 0.0) / tables.divisor
    # Step 2: write once, then read the new state with every token.
    new_state = rule.write(params, state, k, v, coef, reset, pos, tables.order)
    z = rule.read(params, new_state, q)  # [B, S, H, d]
    if return_read:
        return gated_output(shell, z, output_dtype), new_state, q, z
    return gated_output(shell, z, output_dtype), new_state


def project_queries(
    shell: dict[str, torch.Tensor], sizes: tuple, x: torch.Tensor, cosine: torch.Tensor, signed_sine: torch.Tensor
) -> torch.Tensor:
    """The read half of project_tokens: input RMSNorm, q projection and RoPE, in x's dtype.

    Args:
        shell: Shell parameters by SHELL_PARAMETERS name, in x's dtype.
        sizes: (num_heads, head_dim, base_lr, lr_divisor).
        x: Token features [B, S, D].
        cosine, signed_sine: RoPE tables [B, 1, 1, d].

    Returns:
        q [B, S, H, d].
    """
    heads, head_dim, _, _ = sizes
    x = rms_norm(x, shell["input_norm_scale"])
    return rope_rotate((x @ shell["q_proj"]).reshape(*x.shape[:2], heads, head_dim), cosine, signed_sine)


def project_writes(
    shell: dict[str, torch.Tensor], sizes: tuple, x: torch.Tensor, cosine: torch.Tensor, signed_sine: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The write half of project_tokens: input RMSNorm, k/v projections, RoPE on k and step sizes, in x's dtype.

    Args:
        shell: Shell parameters by SHELL_PARAMETERS name, in x's dtype.
        sizes: (num_heads, head_dim, base_lr, lr_divisor).
        x: Token features [B, S, D].
        cosine, signed_sine: RoPE tables [B, 1, 1, d].

    Returns:
        k, v [B, S, H, d] and eta [B, S, H].
    """
    heads, head_dim, base_lr, lr_divisor = sizes
    x = rms_norm(x, shell["input_norm_scale"])
    k = rope_rotate((x @ shell["k_proj"]).reshape(*x.shape[:2], heads, head_dim), cosine, signed_sine)
    v = (x @ shell["v_proj"]).reshape(*x.shape[:2], heads, head_dim)  # [B, S, H, d]
    eta = base_lr * torch.sigmoid(x @ shell["lr_proj"] + shell["lr_bias"])
    return k, v, eta / lr_divisor  # eta [B, S, H]


def start_state(rule: WriteRule, params: dict[str, torch.Tensor], state: State | None, reset: torch.Tensor) -> State:
    """The state a step starts from, as rule writes select it: W0 on reset rows and on every row when state is None.

    Args:
        rule: Stateless write rule.
        params: The rule's parameters in the accumulation dtype.
        state: Current state [B, ...] in the accumulation dtype, or None.
        reset: Bool [B] rows that restart from W0.

    Returns:
        State tensors [B, *rule.state_spec()[name]], still connected to W0 and to state.
    """
    initial = rule.init_state(params, reset.shape[0])
    if state is None:
        return initial
    return {
        name: torch.where(reset.reshape(-1, *([1] * (weight.ndim - 1))), weight, state[name])
        for name, weight in initial.items()
    }


def read_step(
    rule: WriteRule,
    sizes: tuple,
    shell: dict[str, torch.Tensor],
    params: dict[str, torch.Tensor],
    x: torch.Tensor,
    state: State | None,
    reset: torch.Tensor,
    cosine: torch.Tensor,
    signed_sine: torch.Tensor,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Body of TTTLayer.read in the accumulation dtype x.dtype: read the state the step starts from, write nothing.

    Returns:
        Gated delta [B, S, D] in output_dtype of f_W(q), W = start_state(state, reset).
    """
    q = project_queries(shell, sizes, x, cosine, signed_sine)  # [B, S, H, d]
    z = rule.read(params, start_state(rule, params, state, reset), q)  # [B, S, H, d]
    return gated_output(shell, z, output_dtype)


def write_step(
    rule: WriteRule,
    sizes: tuple,
    shell: dict[str, torch.Tensor],
    params: dict[str, torch.Tensor],
    x: torch.Tensor,
    state: State | None,
    write_mask: torch.Tensor,
    reset: torch.Tensor,
    pos: torch.Tensor,
    tables: StepTables,
) -> State:
    """Body of TTTLayer.write in the accumulation dtype x.dtype: the write of write_read_step without its read.

    Returns:
        New state (rows without a written token keep their possibly reset state).
    """
    k, v, eta = project_writes(shell, sizes, x, tables.cosine, tables.signed_sine)
    coef = torch.where(write_mask[..., None], eta, 0.0) / tables.divisor  # [B, S, H]
    return rule.write(params, state, k, v, coef, reset, pos, tables.order)


def write_steps(
    rule: WriteRule,
    sizes: tuple,
    shell: dict[str, torch.Tensor],
    params: dict[str, torch.Tensor],
    x: torch.Tensor,
    state: State | None,
    write_mask: torch.Tensor,
    reset: torch.Tensor,
    pos: torch.Tensor,
    tables: tuple[StepTables, ...],
) -> tuple[State, ...]:
    """Body of TTTLayer.write_steps: write_step for C consecutive control steps in time order, in one call.

    x [C*R, S, D], write_mask [C*R, S], reset [C*R] and pos [C*R] hold the steps' rows step-major (row c*R + r is row r
    of step c); tables holds the C steps' own StepTables of R rows, C = len(tables). Step c writes from the state step
    c - 1 wrote (the first from state) with its slices: the arguments C calls of write_step take, so eager values are
    those calls' bit for bit (runtime.sequence_merge_writes).

    Returns:
        The C new states [R, ...] in step order.
    """
    rows = x.shape[0] // len(tables)
    states = []
    for c, step in enumerate(tables):
        part = slice(c * rows, (c + 1) * rows)
        state = write_step(rule, sizes, shell, params, x[part], state, write_mask[part], reset[part], pos[part], step)
        states.append(state)
    return tuple(states)


@functools.cache
def compiled_step(function: Callable, mode: str) -> Callable:
    """read_step, write_step or write_steps under torch.compile, with the settings of compiled_write_read_step."""
    return _compiled(function, mode)


@functools.cache
def compiled_write_read_step(mode: str) -> Callable:
    """write_read_step under torch.compile, one compiled function per mode shared by every shell.

    Static shapes; the variants a run needs (first step without a state, memory.aux reads, gradients on or off) are
    separate graphs, so the recompile limit is raised to 64. fullgraph=True turns a graph break into an error
    instead of a silent partial compile. Two settings keep the graph that checkpoint recomputation runs in backward
    the one the forward ran (otherwise checkpoint finds other saved tensors and raises CheckpointError, seen under
    two-GPU DDP): Dynamo's global-state guard includes the thread count, which on autograd's device thread can
    differ from the main thread's, so every call runs at the first call's count (and restores the caller's); and the
    graph is not split at DDP bucket boundaries (optimize_ddp, applied only to graphs first compiled inside a DDP
    forward).
    """
    return _compiled(write_read_step, mode)


def _compiled(function: Callable, mode: str) -> Callable:
    """torch.compile of function with the recompile limit, thread pinning and DDP setting of
    compiled_write_read_step."""
    config = torch._dynamo.config
    for name in ("cache_size_limit", "recompile_limit"):
        if hasattr(config, name):
            setattr(config, name, max(getattr(config, name), 64))
    compiled = torch.compile(function, mode=mode, dynamic=False, fullgraph=True)
    threads: list[int] = []

    def run(*arguments: Any) -> tuple:
        if not threads:
            threads.append(torch.get_num_threads())
        current = torch.get_num_threads()
        if current != threads[0]:
            torch.set_num_threads(threads[0])
        try:
            with torch._dynamo.config.patch(optimize_ddp=False):
                return compiled(*arguments)
        finally:
            if current != threads[0]:
                torch.set_num_threads(current)

    return run


class TTTLayer(nn.Module):
    """Learned projections, step sizes and gate around one write rule.

    Components:
        q_proj, k_proj, v_proj, o_proj: Input-first projection matrices.
        lr_proj, lr_bias: Per-token/head learned step size; alpha: per-output gate.
        rule: Stateless write rule; its parameters (for gd: W1_0, b1_0, W2_0, b2_0 and the inner LayerNorm) are
            registered on this module under the rule's names.
        input_norm_scale: RMS scale of the attention-output input.
        post_norm_scale/bias: Output LayerNorm over the concatenated heads.
        compile: memory.ttt.compile, how write_read runs write_read_step ("off": eager).
    """

    def __init__(self, ttt_cfg: Any, width: int, rule: WriteRule | None = None) -> None:
        """Construct one TTT layer from the memory.ttt configuration subtree.

        Args:
            ttt_cfg: Complete memory.ttt subtree (contract v1 section 3).
            width: Action-expert feature width D.
            rule: Write rule; None builds the gradient-descent rule from ttt_cfg.
        """
        super().__init__()
        validate_config(ttt_cfg, width)
        self.cfg = ttt_cfg
        self.rule = GradientDescentRule(ttt_cfg) if rule is None else rule
        self.num_heads = ttt_cfg.num_heads
        self.head_dim = ttt_cfg.head_dim
        self.lr_divisor = self.head_dim if ttt_cfg.lr_divisor is None else ttt_cfg.lr_divisor
        self.compile = compile_setting(_option(ttt_cfg, "compile"))
        heads, projected = self.num_heads, self.num_heads * self.head_dim
        self.q_proj = nn.Parameter(torch.empty(width, projected))
        self.k_proj = nn.Parameter(torch.empty(width, projected))
        self.v_proj = nn.Parameter(torch.empty(width, projected))
        self.o_proj = nn.Parameter(torch.empty(projected, width))
        self.lr_proj = nn.Parameter(torch.empty(width, heads))
        self.lr_bias = nn.Parameter(torch.zeros(heads))
        self.alpha = nn.Parameter(torch.full((width,), float(ttt_cfg.gate_init)))
        for parameter in (self.q_proj, self.k_proj, self.v_proj, self.o_proj, self.lr_proj):
            nn.init.normal_(parameter, std=ttt_cfg.init_std)
        # The rule initializes after the projections, preserving the pre-split random-number order.
        rule_parameters = self.rule.create_parameters()
        for name, parameter in rule_parameters.items():
            self.register_parameter(name, parameter)
        self.rule_parameter_names = tuple(rule_parameters)
        self.input_norm_scale = nn.Parameter(torch.ones(width))
        self.post_norm_scale = nn.Parameter(torch.ones(projected))
        self.post_norm_bias = nn.Parameter(torch.zeros(projected))

    def rule_params(self, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """Return the rule's parameters cast to dtype, still connected to the module parameters."""
        return {name: getattr(self, name).to(dtype=dtype) for name in self.rule_parameter_names}

    def shell_params(self, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """Return the shell's own parameters (SHELL_PARAMETERS) cast to dtype, still connected to the module."""
        return {name: getattr(self, name).to(dtype=dtype) for name in SHELL_PARAMETERS}

    @property
    def sizes(self) -> tuple:
        """(num_heads, head_dim, base_lr, lr_divisor), the constants of write_read_step."""
        return self.num_heads, self.head_dim, self.cfg.base_lr, self.lr_divisor

    def step_tables(self, write_mask: torch.Tensor, pos: torch.Tensor, dtype: torch.dtype) -> StepTables:
        """StepTables of one control step in dtype; shells built from one memory.ttt subtree can share them."""
        return step_tables(write_mask, pos, self.head_dim, self.cfg.rope_theta, dtype)

    @staticmethod
    def accumulation_dtype(dtype: torch.dtype) -> torch.dtype:
        """Fast-weight arithmetic runs in promote(float32, dtype)."""
        return torch.promote_types(torch.float32, dtype)

    def initial_state(self, batch_size: int) -> State:
        """Broadcast learnable W0 to independent batch rows without detaching its gradient.

        Args:
            batch_size: Number B of sequences.

        Returns:
            State tensors [B, *rule.state_spec()[name]] in promote(float32, parameter dtype). Writes create new
            tensors, not in-place updates.
        """
        return self.rule.init_state(self.rule_params(self.accumulation_dtype(self.q_proj.dtype)), batch_size)

    def project(self, x: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Normalize, project and rotate tokens, and compute their step sizes.

        Args:
            x: Floating token features [B, S, D] in the accumulation dtype.
            pos: Integer step positions [B].

        Returns:
            q, k, v [B, S, H, d] and eta [B, S, H], all in x's dtype.
        """
        tables = rope_tables(pos, self.head_dim, self.cfg.rope_theta, x.dtype, x.device)
        return project_tokens(self.shell_params(x.dtype), self.sizes, x, *tables)

    def write_read(
        self,
        x: torch.Tensor,
        state: State | None,
        write_mask: torch.Tensor,
        reset: torch.Tensor,
        pos: torch.Tensor,
        return_read: bool = False,
        tables: StepTables | None = None,
    ) -> tuple[torch.Tensor, State] | tuple[torch.Tensor, State, torch.Tensor, torch.Tensor]:
        """Apply one masked write, then read the updated fast weights with every token.

        Args:
            x: Floating token features [B, S, D].
            state: Fast weights from initial_state or a previous write; None starts every row from W0.
            write_mask: Bool [B, S], True for tokens allowed to write.
            reset: Bool [B], True to replace a row's previous state with W0 before writing.
            pos: Integer step positions [B], shared by every token in each row.
            return_read: Also return the rotated queries q and the per-head reads z = f_W(q) [B, S, H, d] in the
                accumulation dtype (memory.aux rules observe z - q); the delta and state are computed identically.
            tables: self.step_tables(write_mask, pos, accumulation dtype), when the caller shares them across blocks;
                None computes them here. The values are identical either way.

        Returns:
            Gated delta [B, S, D] in x.dtype and new fast weights in promote(float32, x.dtype); with return_read,
            then q and z.
        """
        output_dtype = x.dtype
        acc = self.accumulation_dtype(x.dtype)
        # Explicit accumulation precision also applies under an enclosing training autocast context.
        with torch.autocast(device_type=x.device.type, enabled=False):
            params = self.rule_params(acc)
            if state is not None:
                state = {name: value.to(dtype=acc) for name, value in state.items()}
            if tables is None:
                tables = self.step_tables(write_mask, pos, acc)
            arguments = (self.rule, self.sizes, self.shell_params(acc), params, x.to(dtype=acc), state)
            arguments += (write_mask, reset, pos, tables, return_read, output_dtype)
            if self.compile == "off":
                return write_read_step(*arguments)
            return compiled_write_read_step(self.compile)(*arguments)

    def rope(self, pos: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """RoPE tables (cosine, signed_sine) [B, 1, 1, d] at step positions pos [B], for read; shared by shells
        built from one memory.ttt subtree."""
        return rope_tables(pos, self.head_dim, self.cfg.rope_theta, dtype, pos.device)

    def read(
        self,
        x: torch.Tensor,
        state: State | None,
        reset: torch.Tensor,
        pos: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Read the fast weights a step starts from with every token, writing nothing (write_source branch).

        Args:
            x: Floating token features [B, S, D].
            state: Fast weights of the previous step; None reads W0 on every row.
            reset: Bool [B], True rows read W0 (they restart there).
            pos: Integer step positions [B], shared by every token in each row.
            rope: self.rope(pos, accumulation dtype), when the caller shares it across blocks; None computes it here.

        Returns:
            Gated delta [B, S, D] in x.dtype, with gradients into the queries, the state and W0.
        """
        output_dtype = x.dtype
        acc = self.accumulation_dtype(x.dtype)
        with torch.autocast(device_type=x.device.type, enabled=False):
            params = self.rule_params(acc)
            if state is not None:
                state = {name: value.to(dtype=acc) for name, value in state.items()}
            cosine, signed_sine = self.rope(pos, acc) if rope is None else rope
            arguments = (self.rule, self.sizes, self.shell_params(acc), params, x.to(dtype=acc), state, reset)
            arguments += (cosine, signed_sine, output_dtype)
            if self.compile == "off":
                return read_step(*arguments)
            return compiled_step(read_step, self.compile)(*arguments)

    def write(
        self,
        x: torch.Tensor,
        state: State | None,
        write_mask: torch.Tensor,
        reset: torch.Tensor,
        pos: torch.Tensor,
        tables: StepTables | None = None,
    ) -> State:
        """Apply one masked write without a read (write_source branch); arguments as in write_read.

        Returns:
            New fast weights in promote(float32, x.dtype), equal to the state write_read returns for the same inputs.
        """
        acc = self.accumulation_dtype(x.dtype)
        with torch.autocast(device_type=x.device.type, enabled=False):
            params = self.rule_params(acc)
            if state is not None:
                state = {name: value.to(dtype=acc) for name, value in state.items()}
            if tables is None:
                tables = self.step_tables(write_mask, pos, acc)
            arguments = (self.rule, self.sizes, self.shell_params(acc), params, x.to(dtype=acc), state)
            arguments += (write_mask, reset, pos, tables)
            if self.compile == "off":
                return write_step(*arguments)
            return compiled_step(write_step, self.compile)(*arguments)

    def write_steps(
        self,
        x: torch.Tensor,
        state: State | None,
        write_mask: torch.Tensor,
        reset: torch.Tensor,
        pos: torch.Tensor,
        tables: list[StepTables],
    ) -> tuple[State, ...]:
        """C consecutive masked writes without a read in one call (runtime.sequence_merge_writes).

        Args:
            x: Floating token features [C*R, S, D], step-major.
            state: Fast weights of R rows the first step starts from; None starts every row from W0.
            write_mask, reset, pos: Bool [C*R, S], bool [C*R] and integer [C*R], step-major, as for write.
            tables: The C steps' StepTables of R rows (self.step_tables of each step's slices).

        Returns:
            The C new states in promote(float32, x.dtype), step order. Eager: bit for bit the states of C write calls.
            Compiled (memory.ttt.compile): one graph for the C steps, whose fused kernels and summed parameter
            gradients may round differently from C one-step graphs (float32 rounding, not bit for bit).
        """
        if not tables or x.shape[0] % len(tables):
            raise ValueError(f"write_steps needs C >= 1 step tables dividing {x.shape[0]} rows, got {len(tables)}")
        acc = self.accumulation_dtype(x.dtype)
        with torch.autocast(device_type=x.device.type, enabled=False):
            params = self.rule_params(acc)
            if state is not None:
                state = {name: value.to(dtype=acc) for name, value in state.items()}
            arguments = (self.rule, self.sizes, self.shell_params(acc), params, x.to(dtype=acc), state)
            arguments += (write_mask, reset, pos, tuple(tables))
            if self.compile == "off":
                return write_steps(*arguments)
            return compiled_step(write_steps, self.compile)(*arguments)

    def read_query(
        self,
        state: State,
        query: torch.Tensor,
        pos: torch.Tensor,
        *,
        project: bool = False,
        subtract_query: bool = True,
    ) -> torch.Tensor:
        """Read fast weights with external queries, writing nothing (the read-only entry of memory.aux rules).

        The queries take the action tokens' read path: optional input RMSNorm and q_proj, RoPE at the given step
        positions, then the rule's read f_W. Gradients reach the queries and, through the state, every earlier write.

        Args:
            state: Fast weights [B, *state_spec], e.g. the state a step just wrote; not modified.
            query: Per-head queries [B, S_q, H, d] before rotation, or features [B, S_q, D] with project=True.
            pos: Integer RoPE positions [B, S_q] (one per query) or [B] (shared by a row).
            project: Apply the shell's input RMSNorm and q_proj to feature queries first.
            subtract_query: Return f_W(q) - q, the readout without its residual (q is the rotated query).

        Returns:
            f_W(q) - q, or f_W(q), [B, S_q, H, d] in promote(float32, parameter dtype).
        """
        acc = self.accumulation_dtype(self.q_proj.dtype)
        with torch.autocast(device_type=query.device.type, enabled=False):
            query = query.to(dtype=acc)
            if project:
                query = (self._input(query) @ self.q_proj.to(dtype=acc)).reshape(
                    *query.shape[:2], self.num_heads, self.head_dim
                )  # [B, S_q, H, d]
            if query.ndim != 4 or tuple(query.shape[2:]) != (self.num_heads, self.head_dim):
                raise ValueError(
                    f"read_query needs queries [B, S_q, {self.num_heads}, {self.head_dim}], got {tuple(query.shape)}"
                )
            rotate = rope_token_pos if pos.ndim == 2 else rope_same_pos
            q = rotate(query, pos, self.cfg.rope_theta)  # [B, S_q, H, d]
            weights = {name: value.to(dtype=acc) for name, value in state.items()}
            z = self.rule.read(self.rule_params(acc), weights, q)  # [B, S_q, H, d]
            return z - q if subtract_query else z

    def read_only(self, x: torch.Tensor, state: State, read_pos: torch.Tensor) -> torch.Tensor:
        """Read one frozen state per sequence across its task steps, without a write computation.

        No driver calls this since the demonstration driver was removed; the layer regression
        (test_pre_split_regression, ttt_layer_pre_split.json) still exercises it.

        Args:
            x: Floating features [B_s*T, S, D], ordered by sequence then task step.
            state: Fast weights with batch B_s; not modified or detached.
            read_pos: Integer step positions [B_s, T].

        Returns:
            Gated delta [B_s*T, S, D] in x.dtype, with gradients through queries and the supplied state.
        """
        output_dtype = x.dtype
        acc = self.accumulation_dtype(x.dtype)
        batch_size, task_steps = read_pos.shape
        tokens = x.shape[1]
        with torch.autocast(device_type=x.device.type, enabled=False):
            # Step 1: project queries and rotate at each task step before regrouping by sequence.
            x_acc = self._input(x.to(dtype=acc))
            q = self._project_qk(x_acc, self.q_proj, read_pos.reshape(-1))  # [B_s*T, S, H, d]
            q = q.reshape(batch_size, task_steps * tokens, self.num_heads, self.head_dim)  # [B_s, T*S, H, d]
            # Step 2: every task step reads the same state; no keys, values or step sizes are computed.
            weights = {name: weight.to(dtype=acc) for name, weight in state.items()}
            z = self.rule.read(self.rule_params(acc), weights, q)  # [B_s, T*S, H, d]
            # Step 3: restore the caller's task-step layout and gate the projected features.
            z = z.reshape(batch_size * task_steps, tokens, self.num_heads, self.head_dim)  # [B_s*T, S, H, d]
            return self._output(z, output_dtype)

    def _input(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.input_norm_scale.to(dtype=x.dtype))

    def _project_qk(self, x: torch.Tensor, projection: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        projected = (x @ projection.to(dtype=x.dtype)).reshape(
            *x.shape[:2], self.num_heads, self.head_dim
        )  # [B, S, H, d]
        return rope_same_pos(projected, pos, self.cfg.rope_theta)

    def _output(self, z: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
        return gated_output(self.shell_params(z.dtype), z, output_dtype)
