"""Learnable Harness tokens of method 1.

The prompt ends with K_h placeholder tokens. A forward hook on the VLM input-embedding layer replaces their
embeddings with `embeddings`, so Qwen's own attention gathers the goal into these positions; their last-layer states
feed the intermediate-supervision heads. Placeholders follow starVLA QwenOFT (action placeholder tokens read from the
last layer), but every Harness token gets its own learnable embedding instead of a repeated emoji.
"""

import torch
from torch import nn

H_GROUP_NAMES = ("subtask", "spatial", "goal_image")


class HarnessTokens(nn.Module):
    """K_h learnable embeddings appended to the Qwen input.

    Components:
        embeddings: [K_h, D_vlm], shared by all samples
        group_ranges: optional [start, end) ranges in subtask, spatial, goal_image order.
    """

    def __init__(
        self,
        num_tokens: int,
        vlm_hidden_dim: int,
        placeholder: str,
        segment_marker: str,
        groups: dict[str, int] | None = None,
    ) -> None:
        super().__init__()
        self.group_ranges: dict[str, tuple[int, int]] | None = None
        if groups is not None:
            self.group_ranges = {}
            num_tokens = 0
            for name in H_GROUP_NAMES:
                if name in groups:
                    self.group_ranges[name] = (num_tokens, num_tokens + groups[name])
                    num_tokens += groups[name]
        if num_tokens < 1:
            raise ValueError(f"harness.h_token token count must be positive, got {num_tokens}")
        self.embeddings = nn.Parameter(torch.randn(num_tokens, vlm_hidden_dim) * 0.02)
        self.placeholder = placeholder
        self.segment_marker = segment_marker
        self.placeholder_id: int | None = None
        self.marker_id: int | None = None

    def placeholder_item(self) -> dict:
        """The user-turn text item holding the K_h placeholders (last item of the turn)."""
        return {"type": "text", "text": self.placeholder * self.embeddings.shape[0]}

    def attach(self, vlm: nn.Module) -> None:
        """Validate reserved strings and replace their embeddings at the VLM input boundary.

        Args:
            vlm: Qwen interface exposing `processor.tokenizer` and `model.get_input_embeddings()`.
        """
        # Step 1: resolve ids with this backbone's tokenizer; never assume ids match across Qwen families.
        tokenizer = vlm.processor.tokenizer
        self.placeholder_id = single_token_id(tokenizer, self.placeholder, "harness.placeholder")
        self.marker_id = single_token_id(tokenizer, self.segment_marker, "harness.segment_marker")
        if self.placeholder_id == self.marker_id:
            raise ValueError("harness.placeholder and harness.segment_marker must encode to distinct token ids")

        # Step 2: replace placeholder embeddings wherever the VLM embeds input ids.
        vlm.model.get_input_embeddings().register_forward_hook(self._replace_embeddings)

    def gather(self, last_hidden: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """Last-layer states of the placeholders: [B, L, D_vlm] -> [B, K_h, D_vlm]."""
        return last_hidden[input_ids == self.placeholder_id].reshape(
            input_ids.shape[0], self.embeddings.shape[0], last_hidden.shape[-1]
        )  # [B, K_h, D_vlm]

    def _replace_embeddings(self, module: nn.Module, args: tuple, output: torch.Tensor) -> torch.Tensor:
        input_ids = args[0]  # [B, L]
        mask = input_ids == self.placeholder_id
        counts = mask.sum(dim=1)  # [B]
        num_tokens = self.embeddings.shape[0]
        # Rows without placeholders (e.g. VLM co-training batches through qwen_vl_interface) stay unchanged.
        if ((counts != 0) & (counts != num_tokens)).any():
            raise ValueError(f"expected 0 or {num_tokens} Harness placeholders per row, got {counts.tolist()}")
        if not bool(mask.any()):
            return output
        replaced = output.clone()  # [B, L, D_vlm]; preserve ordinary embedding gradients.
        replacements = self.embeddings.to(device=output.device, dtype=output.dtype)
        rows = int((counts > 0).sum())
        replaced[mask] = replacements.expand(rows, -1, -1).reshape(-1, output.shape[-1])
        return replaced


def single_token_id(tokenizer, text: str, name: str) -> int:
    """Id of a reserved string that must be one token in this backbone's tokenizer; `name` labels the error."""
    encoded = tokenizer.encode(text, add_special_tokens=False)
    if len(encoded) != 1:
        raise ValueError(f"{name} {text!r} must encode to exactly one token, got {encoded}")
    return encoded[0]
