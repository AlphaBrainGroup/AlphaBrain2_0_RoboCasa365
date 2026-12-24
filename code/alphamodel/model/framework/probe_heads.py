"""Probe heads (framework.probe_heads): extra action heads trained next to a frozen backbone.

A probe head owns every module whose shape follows the action-head width or whose content follows the layer map:
    project_layers  LayerwiseProjector, its own layer map, VLM width -> head width
    state_encoder   StateEncoder (state modes B, C), state -> head width
    action_model    LayerwiseFlowMatchingHead of the head's width and depth (the other action_model keys are the
                    framework's: action dimension, horizon, noise, strict mask, camera_pe, dropout)
    frame_flag      FrameFlagEmbedding (action_model.frame_flag), added to the DiT time condition
Shared with the original head and not owned here: the camera poses of the context positions (token_poses), the
attention mask and every VLM input. The switches with width-dependent modules the probe does not copy (Harness 3D
version B, DiT plugins, memory, sensors, the graphed sampler) are refused by config_checks._validate_probe_heads.

Input: the merged framework config and the VLM's depth and width. Output: an nn.ModuleDict name -> ProbeHead, built
on the CPU generator seeded with each head's seed inside a fork, so the global random stream is left where it was.
draw_head_seed and seeded_rng give each training step's heads their own random streams. The probe forward and
evaluation that use these heads are in probe_forward.py.
"""

from contextlib import contextmanager
from dataclasses import dataclass, replace

import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.checkpoint import checkpoint

from alphamodel.model.interfaces import FastObservation, FastTokens, TaskContext
from alphamodel.model.modules.action_model import get_action_model
from alphamodel.model.modules.action_model.frame_flag import FrameFlagEmbedding
from alphamodel.model.modules.projector import LayerwiseProjector, build_layer_map
from alphamodel.model.modules.sensors import StateEncoder

# Width and depth thresholds for automatic activation recomputation.
SMALL_WIDTH, SMALL_LAYERS = 1024, 16


@dataclass(frozen=True)
class ProbeHeadSpec:
    """One entry of framework.probe_heads, after config_checks._validate_probe_heads.

    name: module key and metric name part; width: DiT width D_e; num_layers: DiT blocks; layer_map: VLM layer per
    cross-attention block (None spreads them, as context.layer_map); seed: initialization seed; recompute: recompute
    the head in backward (None in the recipe: on for heads wider than 1024 or deeper than 16).
    """

    name: str
    width: int
    num_layers: int
    layer_map: tuple[int, ...] | None
    seed: int
    recompute: bool

    @classmethod
    def from_config(cls, entry: DictConfig) -> "ProbeHeadSpec":
        width, layers = int(entry.width), int(entry.num_layers)
        recompute = entry.get("recompute")
        if recompute is None:
            recompute = width > SMALL_WIDTH or layers > SMALL_LAYERS
        layer_map = entry.get("layer_map")
        return cls(
            name=str(entry.name),
            width=width,
            num_layers=layers,
            layer_map=None if layer_map is None else tuple(int(layer) for layer in layer_map),
            seed=int(entry.seed),
            recompute=bool(recompute),
        )


class ProbeHead(nn.Module):
    """Projector, state encoder, flow-matching head and frame flag of one probe head (module docstring).

    The construction order is AlphaVLA's (head, projector, state encoder, frame flag), so a head with the original
    head's width, depth and layer map has the original's parameter names below its prefix.
    """

    def __init__(
        self,
        spec: ProbeHeadSpec,
        fw: DictConfig,
        num_vlm_layers: int,
        vlm_hidden_dim: int,
        fast_token_types: list[str],
    ) -> None:
        super().__init__()
        self.name = spec.name
        self.width = spec.width
        self.recompute = spec.recompute
        dit_cfg = fw.action_model.diffusion_model_cfg
        action_cfg = OmegaConf.merge(fw.action_model, {"diffusion_model_cfg": {"num_layers": spec.num_layers}})
        self.action_model = get_action_model(action_cfg, spec.width, fast_token_types)
        self.action_model.num_inference_timesteps = fw.num_inference_steps
        layer_map = build_layer_map(
            num_vlm_layers=num_vlm_layers,
            num_dit_layers=spec.num_layers,
            interleave_self_attention=dit_cfg.interleave_self_attention,
            layer_map=None if spec.layer_map is None else list(spec.layer_map),
        )
        outside = [layer for layer in layer_map if layer is not None and not 0 <= layer <= num_vlm_layers]
        if outside:
            raise ValueError(
                f"framework.probe_heads[{spec.name}].layer_map reads VLM layers {outside}; the VLM has hidden states "
                f"0 to {num_vlm_layers}"
            )
        self.project_layers = LayerwiseProjector(layer_map, vlm_hidden_dim, spec.width)
        self.state_encoder = (
            StateEncoder(fw.state.state_dim, spec.width, token_type=0, state_dropout=fw.state_dropout)
            if fw.state.mode in ("B", "C")
            else None
        )
        self.frame_flag = FrameFlagEmbedding(spec.width) if fw.action_model.frame_flag.enabled else None

    def read_layers(self) -> set[int]:
        """VLM hidden-state indices this head's projector reads."""
        return {layer for layer in self.project_layers.layer_map if layer is not None}

    def context(self, hidden_states: tuple, base: TaskContext) -> TaskContext:
        """The head's DiT context: `base` (the original projector's context, before any time condition) with this
        head's projected features and frame-flag time condition; mask, poses and versions stay the base's.

        Args:
            hidden_states: num_vlm_layers + 1 entries [B, L, D_vlm], None for layers no head reads.
            base: TaskContext of the same rows, batch B.
        """
        with torch.autocast("cuda", dtype=torch.bfloat16):  # as AlphaVLA._context_from_hidden
            features = self.project_layers(hidden_states)  # per block: [B, L, D_e] or None
        condition = base.time_condition
        if self.frame_flag is not None:
            if base.frame_flag is None:
                raise ValueError("action_model.frame_flag needs the context's frame flags (_with_geometry)")
            condition = self.frame_flag(base.frame_flag)  # [B, D_e]
        return replace(base, layer_features=features, time_condition=condition)

    def encode_fast(self, fast_obs: FastObservation) -> FastTokens | None:
        """State window -> one fast token [B, 1, D_e] at this head's width, or None in state mode A."""
        if self.state_encoder is None:
            return None
        return self.state_encoder(fast_obs.state, fast_obs.state_relative_time, fast_obs.state_valid)

    def flow_loss(
        self,
        hidden_states: tuple,
        base: TaskContext,
        fast_obs: FastObservation,
        actions: torch.Tensor,
        action_mask: torch.Tensor | None,
        draws: tuple[torch.Tensor, torch.Tensor],
        repeats: int,
        row_sums: list | None = None,
    ) -> torch.Tensor:
        """Flow-matching loss of this head on given noise and flow times; recomputed in backward when the spec says.

        Args:
            hidden_states, base: as in context, batch B.
            fast_obs: the rows' state windows, batch B.
            actions: [k*B, H, A] fp32 targets, the B rows repeated k = repeats times (noise repetitions).
            action_mask: [k*B, H, A] bool or None.
            draws: (noise [k*B, H, A], tau [k*B]), shared by every head.
            repeats: k.
            row_sums: optional list receiving the detached per-row squared-error sums [k*B] (evaluation; a
                recomputed call would append twice, so a call with row_sums is never recomputed).

        Returns:
            Scalar fp32 loss, the mean over the valid entries.
        """
        if self.recompute and torch.is_grad_enabled() and row_sums is None:
            return checkpoint(
                self._flow_loss,
                hidden_states,
                base,
                fast_obs,
                actions,
                action_mask,
                draws,
                repeats,
                row_sums,
                use_reentrant=False,
            )
        return self._flow_loss(hidden_states, base, fast_obs, actions, action_mask, draws, repeats, row_sums)

    def _flow_loss(self, hidden_states, base, fast_obs, actions, action_mask, draws, repeats, row_sums):
        context = self.context(hidden_states, base)
        fast_tokens = self.encode_fast(fast_obs)
        with torch.autocast("cuda", dtype=torch.float32):  # the head runs in fp32, as AlphaVLA._action_loss
            return self.action_model.loss(
                context.repeat_batch(repeats),
                actions,
                None if fast_tokens is None else fast_tokens.repeat_batch(repeats),
                action_mask,
                draws=draws,
                **({} if row_sums is None else {"row_sums": row_sums}),
            )

    @torch.no_grad()
    def sample(
        self,
        hidden_states: tuple,
        base: TaskContext,
        fast_obs: FastObservation,
        noise: torch.Tensor,
        num_steps: int,
        action_dim_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Euler sampling in num_steps steps from the given noise [B, H, A], as AlphaVLA.act; returns [B, H, A]."""
        context = self.context(hidden_states, base)
        fast_tokens = self.encode_fast(fast_obs)
        return sample_with_steps(self.action_model, context, fast_tokens, noise, num_steps, action_dim_mask)


def sample_with_steps(
    head: nn.Module,
    context: TaskContext,
    fast_tokens: FastTokens | None,
    noise: torch.Tensor,
    num_steps: int,
    action_dim_mask: torch.Tensor | None,
    plugins=(),
) -> torch.Tensor:
    """head.sample at num_steps Euler steps (restored afterwards) from noise cast to the context's dtype, the dtype
    AlphaVLA.act's own draw would have; fp32 [B, H, A]."""
    if type(num_steps) is not int or num_steps <= 0:
        raise ValueError(f"num_steps must be a positive integer, got {num_steps!r}")
    first_feature = next(f for f in context.layer_features if f is not None)
    steps = head.num_inference_timesteps
    head.num_inference_timesteps = num_steps
    try:
        with torch.autocast("cuda", dtype=torch.float32):
            actions = head.sample(
                context,
                fast_tokens,
                noise=noise.to(first_feature.device, dtype=first_feature.dtype),
                plugins=plugins,
                action_dim_mask=action_dim_mask,
            )
    finally:
        head.num_inference_timesteps = steps
    return actions.float()


def probe_specs(fw: DictConfig) -> list[ProbeHeadSpec] | None:
    """The heads of framework.probe_heads, None when the recipe leaves the key out."""
    if "probe_heads" not in fw:
        return None
    return [ProbeHeadSpec.from_config(entry) for entry in fw.probe_heads]


def build_probe_heads(
    fw: DictConfig, num_vlm_layers: int, vlm_hidden_dim: int, fast_token_types: list[str]
) -> nn.ModuleDict | None:
    """One ProbeHead per spec, in recipe order, or None without framework.probe_heads.

    Each head is built on the CPU generator seeded with its own seed, inside torch.random.fork_rng, which restores
    the global CPU stream afterwards; the CUDA generators are never seeded (construction runs on the CPU).
    """
    specs = probe_specs(fw)
    if specs is None:
        return None
    heads = nn.ModuleDict()
    for spec in specs:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(spec.seed)
            heads[spec.name] = ProbeHead(spec, fw, num_vlm_layers, vlm_hidden_dim, fast_token_types)
    return heads


HEAD_SEED_HIGH = 2**62  # draw_head_seed's exclusive upper bound


def draw_head_seed() -> int:
    """One integer from the global CPU stream: the seed of one probe step's head streams (seeded_rng).

    The global stream advances by this one draw whatever the number and size of the heads. Each process draws from
    its own global stream (the trainer seeds rank r with seed + r), so ranks get different seeds, and consecutive
    steps get different seeds as the stream moves on.
    """
    return int(torch.randint(0, HEAD_SEED_HIGH, (1,), dtype=torch.long).item())


@contextmanager
def seeded_rng(seed: int, device: torch.device):
    """Run the block on the CPU generator and, for a CUDA device, that device's generator, both seeded with `seed`;
    both global states are restored on exit, so whatever the block draws leaves the global streams where they were.

    Every probe head and the original head of one step run in their own block on the same seed: heads of one
    structure draw the same dropout masks, and no head draws numbers of the global stream that a later step uses.
    torch.utils.checkpoint records the seeded states at the head's forward and replays them in its recomputation.
    """
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        with torch.random.fork_rng(devices=[index]):
            torch.default_generator.manual_seed(seed)
            torch.cuda.default_generators[index].manual_seed(seed)
            yield
    else:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            yield
