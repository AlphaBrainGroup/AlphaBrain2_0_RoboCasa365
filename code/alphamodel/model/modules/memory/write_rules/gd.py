"""Gradient-descent write rule: one analytic GD step on a per-head two-layer GELU MLP (the TTT-MLP rule).

Inputs are shell-projected keys, values, queries and step sizes; outputs are new fast weights and reads. The inner
objective is 0.5 * ||f_W(k) - v||^2 summed over d, with f_W(x) = x + LN(g(x)), g(x) = gelu_tanh(x @ W1 + b1) @ W2 + b2
and a learned per-head inner LayerNorm. Gradients are written out analytically (no autograd inside), so the outer
backward differentiates through the update. Formulas match the JAX long-memory layer (ttt_robottt.py).

The residual LayerNorm MLP uses normal initialization for W2.
"""

from typing import Any

import torch
from torch import nn

from alphamodel.model.modules.memory.ops import gelu_tanh, gelu_tanh_bwd, layer_norm
from alphamodel.model.modules.memory.write_rules.base import State


def validate_config(cfg: Any) -> None:
    """Check the rule's part of the memory.ttt subtree.

    Args:
        cfg: memory.ttt configuration with hidden and inner_stop_grad.

    Returns:
        None; raises ValueError naming the first invalid field.
    """
    if isinstance(cfg.hidden, bool) or not isinstance(cfg.hidden, int) or cfg.hidden <= 0:
        raise ValueError(f"TTT hidden must be a positive integer, got {cfg.hidden!r}")
    if not isinstance(cfg.inner_stop_grad, bool):
        raise ValueError(f"memory.ttt.inner_stop_grad must be bool, got {cfg.inner_stop_grad!r}")


def mlp_forward(W: State, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate the per-head fast MLP and retain its intermediates for analytic gradients.

    Args:
        W: W1 [B, H, d, h], b1 [B, H, h], W2 [B, H, h, d], b2 [B, H, d].
        X: Floating per-head tokens [B, S, H, d] in the same dtype as W.

    Returns:
        Z1 and GELU activations X2 [B, S, H, h], then Z2 [B, S, H, d].
    """
    Z1 = torch.einsum("bshd,bhde->bshe", X, W["W1"]) + W["b1"][:, None]  # [B, S, H, h]
    X2 = gelu_tanh(Z1)
    Z2 = torch.einsum("bshe,bhed->bshd", X2, W["W2"]) + W["b2"][:, None]  # [B, S, H, d]
    return Z1, X2, Z2


def ln_fused_l2_bwd(
    x: torch.Tensor, target: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Differentiate half squared error through affine LayerNorm on the last axis.

    Args:
        x: Floating pre-normalization predictions [..., d].
        target: Floating regression targets with the same shape and dtype as x.
        gamma: Floating normalization scale broadcastable to x.
        beta: Floating normalization bias broadcastable to x.
        eps: Stabilizer added to the population variance.

    Returns:
        Derivatives with respect to x [..., d], retaining the outer autograd graph.
    """
    centered = x - x.mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + eps)
    x_hat = centered * rstd
    y = gamma * x_hat + beta
    g = (y - target) * gamma
    dim = x.shape[-1]
    return (1.0 / dim) * (dim * g - g.sum(dim=-1, keepdim=True) - x_hat * (g * x_hat).sum(dim=-1, keepdim=True)) * rstd


def inner_grads(
    W: State, K: torch.Tensor, V: torch.Tensor, coef: torch.Tensor, ln_g: torch.Tensor, ln_b: torch.Tensor
) -> State:
    """Compute coefficient-weighted fast-MLP gradients, summing over write tokens.

    Args:
        W: Floating fast weights with the shapes documented by mlp_forward.
        K: Floating keys [B, S, H, d].
        V: Floating targets [B, S, H, d].
        coef: Floating per-token/head step sizes [B, S, H]; zero blocks the token.
        ln_g: Inner LayerNorm scale [H, d].
        ln_b: Inner LayerNorm bias [H, d].

    Returns:
        Gradients with W's keys, shapes and dtype; differentiable for the outer loss.
    """
    # Step 1: differentiate the residual reconstruction objective through the inner LayerNorm.
    Z1, X2, Z2 = mlp_forward(W, K)
    gZ2 = ln_fused_l2_bwd(Z2, V - K, ln_g, ln_b)
    gZ1 = torch.einsum("bshd,bhed->bshe", gZ2, W["W2"]) * gelu_tanh_bwd(Z1)  # [B, S, H, h]
    # Step 2: select exact zeros before reducing, including masked nonfinite residuals.
    coefficient = coef[..., None]  # [B, S, H, 1]
    gZ1c = torch.where(coefficient != 0, gZ1 * coefficient, 0.0)
    gZ2c = torch.where(coefficient != 0, gZ2 * coefficient, 0.0)
    # Step 3: sum token contributions independently for each sample and head.
    return {
        "W1": torch.einsum("bshd,bshe->bhde", K, gZ1c),
        "b1": gZ1c.sum(dim=1),
        "W2": torch.einsum("bshe,bshd->bhed", X2, gZ2c),
        "b2": gZ2c.sum(dim=1),
    }


def fast_read(W: State, Q: torch.Tensor, ln_g: torch.Tensor, ln_b: torch.Tensor) -> torch.Tensor:
    """Read fast weights with the residual LayerNorm MLP, Q + LN(g(Q)).

    Args:
        W: Floating fast weights with the shapes documented by mlp_forward.
        Q: Floating queries [B, S, H, d].
        ln_g: Inner LayerNorm scale [H, d].
        ln_b: Inner LayerNorm bias [H, d].

    Returns:
        Read features [B, S, H, d] in Q's dtype.
    """
    _, _, Z2 = mlp_forward(W, Q)
    return Q + layer_norm(Z2, ln_g, ln_b)


def _rows(mask: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Reshape a row mask [B] to broadcast against a state tensor [B, ...]."""
    return mask.reshape(-1, *([1] * (like.ndim - 1)))


class GradientDescentRule:
    """Stateless TTT-MLP gradient step; the shell owns the parameters this rule creates.

    Components:
        create_parameters: W1_0 [H, d, h], b1_0 [H, h], W2_0 [H, h, d], b2_0 [H, d] and the inner LayerNorm
            ttt_norm_scale / ttt_norm_bias [H, d].
        write: W_new = W_start - sum_i coef_i * grad l_i(W_start), W_start = W0 on reset rows.
        read: f_{W_new}(q).
    """

    name = "gd"

    def __init__(self, ttt_cfg: Any) -> None:
        """Keep the shapes and options of one memory.ttt subtree.

        Args:
            ttt_cfg: memory.ttt configuration (num_heads, head_dim, hidden, init_std, inner_stop_grad).
        """
        validate_config(ttt_cfg)
        self.num_heads, self.head_dim, self.hidden = ttt_cfg.num_heads, ttt_cfg.head_dim, ttt_cfg.hidden
        self.init_std = ttt_cfg.init_std
        self.inner_stop_grad = ttt_cfg.inner_stop_grad

    def create_parameters(self) -> dict[str, nn.Parameter]:
        heads, dim, hidden = self.num_heads, self.head_dim, self.hidden
        parameters = {
            "W1_0": nn.Parameter(torch.empty(heads, dim, hidden)),
            "b1_0": nn.Parameter(torch.zeros(heads, hidden)),
            "W2_0": nn.Parameter(torch.empty(heads, hidden, dim)),
            "b2_0": nn.Parameter(torch.zeros(heads, dim)),
        }
        nn.init.normal_(parameters["W1_0"], std=self.init_std)
        nn.init.normal_(parameters["W2_0"], std=self.init_std)
        parameters["ttt_norm_scale"] = nn.Parameter(torch.ones(heads, dim))
        parameters["ttt_norm_bias"] = nn.Parameter(torch.zeros(heads, dim))
        return parameters

    def state_spec(self) -> dict[str, tuple[int, ...]]:
        heads, dim, hidden = self.num_heads, self.head_dim, self.hidden
        return {"W1": (heads, dim, hidden), "b1": (heads, hidden), "W2": (heads, hidden, dim), "b2": (heads, dim)}

    def init_state(self, params: dict[str, torch.Tensor], batch_size: int) -> State:
        return {
            name: params[f"{name}_0"].unsqueeze(0).expand(batch_size, *shape)
            for name, shape in self.state_spec().items()
        }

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
        # Step 1: select W0 on reset rows, keeping the other rows connected to their history.
        initial = self.init_state(params, k.shape[0])
        if state is None:
            start = initial
        else:
            start = {name: torch.where(_rows(reset, weight), weight, state[name]) for name, weight in initial.items()}
        # Step 2: one gradient step; only the optional inner-gradient stop detaches the write path.
        gradients = inner_grads(start, k, v, coef, params["ttt_norm_scale"], params["ttt_norm_bias"])
        if self.inner_stop_grad:
            gradients = {name: gradient.detach() for name, gradient in gradients.items()}
        # Step 3: rows without a written token pass their state through unchanged.
        written = (coef != 0).flatten(start_dim=1).any(dim=1)  # [B]
        return {
            name: torch.where(_rows(written, weight), weight - gradients[name], weight) for name, weight in start.items()
        }

    def read(self, params: dict[str, torch.Tensor], state: State, q: torch.Tensor) -> torch.Tensor:
        return fast_read(state, q, params["ttt_norm_scale"], params["ttt_norm_bias"])
