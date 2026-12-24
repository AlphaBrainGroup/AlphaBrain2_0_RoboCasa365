# Structure follows starVLA `framework/VLM4A/QwenPI_v3.py` (MIT License, Copyright (c) StarVLA Team).
"""AlphaVLA: Qwen VLM slow branch + layer-wise flow-matching action expert, with switchable extensions.

Data flow (QwenPI_v3 lineage):
    views + instruction (+ state snapshot, + ICL demonstrations, + Harness segment, + Harness tokens)
      -> QwenVLInterface          hidden states of every VLM layer
      -> LayerwiseProjector       layer map + per-block LayerNorm / Linear -> TaskContext
      -> LayerwiseFlowMatchingHead
           DiT sequence [fast tokens | future tokens | noisy actions], cross-attention blocks read the context
    fast side: StateEncoder (state modes B, C) and SensorEncoder -> FastTokens

Differences from QwenPI_v3:
    - the DiT depth is independent of the VLM depth; the layer map names the VLM layer each cross block reads;
    - inference is split into `encode_context` (slow, cached by the runtime) and `act` (fast, every replan);
      `predict_action` chains the two for synchronous callers;
    - fast state, sensors, Harness conditions and memory are config switches, off by default;
    - step memory carries state between control steps. The optional cache reuses frozen VLM states.
    - each sequence step can include fixed slots and a teacher-forced answer.
    - camera geometry (action_model.frame_flag, action_model.camera_pe): every context built from VLM states
      carries the rows' frame flags and the pose of each context position (_with_geometry), from the samples'
      ViewGeometry (training: the processor's; inference: the request's, else action_model.frame_flag.request_frame,
      both through camera_geometry.view_geometry). The flag's learned row joins the DiT time condition
      (_with_pose_condition), the poses the DiT cross-attention (flow_matching_head/camera_pe.py);
    - runtime.sequence_step_chunk C > 1 (enable_sequence_step_chunk): sequence training with
      memory.write_source branch packs C consecutive control steps into one action-head call (_sequence_chunk,
      framework/sequence_chunk.py, StepMemory.begin_steps); C = 1 runs the step loop as before;
    - framework.probe_heads (framework/probe_heads.py, framework/probe_forward.py): extra action heads, each with
      its own projector, state encoder, DiT and frame flag, trained on one gradient-free backbone pass per window batch
      with shared noise; the original head is kept as the reference. Without the key nothing of it is built or run.
"""

import logging
import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.checkpoint import checkpoint

from alphamodel.model.framework.base_framework import BaseFramework
from alphamodel.model.framework.config_checks import validate_framework_config
from alphamodel.model.framework.probe_forward import (
    ProbeBatch,
    ProbeFlowErrors,
    encode_probe_batch,
    probe_flow_errors,
    probe_forward,
    probe_sample,
)
from alphamodel.model.framework.probe_heads import build_probe_heads
from alphamodel.model.framework.sequence_chunk import (
    check_step_chunk,
    chunk_setting,
    join_contexts,
    join_fast_tokens,
    select_context_rows,
    select_fast_rows,
)
from alphamodel.model.framework.share_tools import add_state_to_instruction, merge_framework_config
from alphamodel.model.interfaces import (
    ActionChunk,
    AuxLabels,
    FastObservation,
    FastTokens,
    HarnessLabels,
    HarnessReadout,
    SlowObservation,
    TaskContext,
    ViewGeometry,
)
from alphamodel.model.modules.action_model import GraphedSampler, get_action_model
from alphamodel.model.modules.action_model.denoise_geometry import default_prefix_steps, prefix_accel, scale_path
from alphamodel.model.modules.action_model.warm_prior import settings as warm_prior_settings
from alphamodel.model.modules.action_model.frame_flag import NUM_FRAME_FLAGS, FrameFlagEmbedding
from alphamodel.model.modules.action_tokens.supervision import FastActionSupervision
from alphamodel.model.modules.action_tokens.tokenizer import FastActionTokenizer
from alphamodel.model.modules.camera_geometry import view_geometry
from alphamodel.model.modules.context_poses import context_poses, image_ordinals
from alphamodel.model.modules.dit_plugins import get_dit_plugins
from alphamodel.model.modules.harness import (
    attention_blocks,
    block_attention_mask,
    get_harness_method,
)
from alphamodel.model.modules.harness.inputs import select_inputs
from alphamodel.model.modules.harness.methods import HTokenHarness, ModuleHarness, SteerableHarness
from alphamodel.model.modules.harness.pose_condition import PoseCondition
from alphamodel.model.modules.host_transfer import to_device
from alphamodel.model.modules.icl import render_demonstrations
from alphamodel.model.modules.memory import DEMO, EXEC, StepInfo, StepMemory, build_memory, check_step_kinds
from alphamodel.model.modules.memory.aux_rules import AuxSequence
from alphamodel.model.modules.memory.fork_table import fork_steps, load_fork_table
from alphamodel.model.modules.memory.placement import RESERVED_PLACEMENTS
from alphamodel.model.modules.memory.registry import RESERVED_WRITE_RULES
from alphamodel.model.modules.memory.telemetry import age_sums, grad_rms_ratio, memory_ages, probe_metrics
from alphamodel.model.modules.projector import LayerwiseProjector, build_layer_map
from alphamodel.model.modules.sensors import SensorEncoder, StateEncoder
from alphamodel.model.modules.subtask import RegisterTextDecoder, SubtaskTextSupervision
from alphamodel.model.modules.subtask.answer import given_texts, hide_answers, mask_given_labels, without_given_subtasks
from alphamodel.model.modules.subtask.generation_states import generate_with_states
from alphamodel.model.modules.subtask.text_supervision import PreparedSubtaskInputs
from alphamodel.model.modules.supervised_logits import (
    KnownPositions,
    SupervisedLogits,
    known_positions,
    zero_loss,
)
from alphamodel.model.modules.vlm import get_vlm_model
from alphamodel.model.modules.vlm.qwen_vl import HOST_ATTENTION_MASK, HOST_INPUT_IDS, qwen_view_items
from alphamodel.model.tools import FRAMEWORK_REGISTRY

logger = logging.getLogger(__name__)


# Flow time of demonstration passes when memory.demo_time is None: the JAX long-memory step driver feeds clean
# demonstration frames (tau = 1).
DEFAULT_DEMO_TIME = 1.0


def unimplemented_features(fw) -> list[str]:
    """Switches that are enabled in `fw` but whose code is not written yet (remove a line when its unit lands)."""
    missing = []
    if fw.action_model.head_type != "layerwise_fm":
        missing.append("regression head")
    if fw.sensors.enabled:
        missing.append("sensor encoders")
    if fw.icl.enabled and fw.icl.mode == "prompt":
        missing.append("ICL prompt demonstrations")
    if fw.memory.enabled and fw.memory.write_rule in RESERVED_WRITE_RULES:
        missing.append(f"memory.write_rule={fw.memory.write_rule}")
    if fw.memory.enabled and fw.memory.placement in RESERVED_PLACEMENTS:
        missing.append(f"memory.placement={fw.memory.placement}")
    return missing


def _select_sequence_rows(value, rows: list[int], batch_size: int):
    """Keep the given segments of a sequence batch: batch-first tensors, arrays and B-long lists, dicts recursed."""
    if isinstance(value, dict):
        return {key: _select_sequence_rows(item, rows, batch_size) for key, item in value.items()}
    if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == batch_size:
        return value[torch.tensor(rows, device=value.device, dtype=torch.long)]
    if isinstance(value, np.ndarray) and value.ndim and value.shape[0] == batch_size:
        return value[rows]
    if isinstance(value, (list, tuple)) and len(value) == batch_size:
        return [value[row] for row in rows]
    return value


def _frame(pixels: torch.Tensor) -> Image.Image:
    """Convert one uint8 [3, H, W] camera frame to an RGB image for the processor."""
    return Image.fromarray(pixels.permute(1, 2, 0).contiguous().cpu().numpy())


MISSING_VIEW_SIZE = (32, 32)  # stand-in view of a row with no real frame at a step (padding or a masked read)


def _kept_cameras(images: dict, image_valid: dict | None, image_hw: dict | None, row: int, step: int) -> list[int]:
    """Indices (in `images` order) of the cameras with a real frame of row `row` at `step` (see _row_views)."""
    kept = []
    for index, camera in enumerate(images):
        if image_valid is not None and not bool(image_valid[camera][row, step]):
            continue
        if image_hw is not None:
            height, width = (int(v) for v in image_hw[camera][row])
            if height < 1 or width < 1:
                continue
        kept.append(index)
    return kept


def _row_views(images: dict, image_valid: dict | None, image_hw: dict | None, row: int, step: int) -> list:
    """Row `row`'s real views at `step` in camera order, each cropped to its own size; one black view if none."""
    views = []
    cameras = list(images)
    for index in _kept_cameras(images, image_valid, image_hw, row, step):
        pixels = images[cameras[index]][row, step]
        if image_hw is not None:
            height, width = (int(v) for v in image_hw[cameras[index]][row])
            pixels = pixels[:, :height, :width]
        views.append(_frame(pixels))
    return views or [Image.new("RGB", MISSING_VIEW_SIZE)]


def _step_geometry(geometry: dict, kept: list[int], row: int, step: int) -> ViewGeometry:
    """Row `row`'s ViewGeometry at `step`, aligned with its _row_views (the kept cameras; a step without a real frame
    has the one black stand-in view, without an extrinsic). geometry holds host copies of the sequence batch's
    camera_geometry: poses [B, T, C, 4, 4], valid [B, T, C], flag [B, T], main [B, T] (camera index or -1)."""
    flag = int(geometry["flag"][row, step])
    if not kept:
        return ViewGeometry(poses=np.eye(4, dtype=np.float32)[None], valid=np.zeros(1, dtype=bool), main=None, flag=flag)
    main = int(geometry["main"][row, step])
    return ViewGeometry(
        poses=geometry["poses"][row, step, kept].numpy(),
        valid=geometry["valid"][row, step, kept].numpy(),
        main=kept.index(main) if main in kept else None,
        flag=flag,
    )


VLM_CACHE_SETTINGS = ("auto", "off")


def _vlm_cache_settings(fw) -> tuple[str, int]:
    """Validate framework.vlm_cache and vlm_cache_chunk; YAML 1.1 reads a bare `off` as False, taken as "off"."""
    setting = "off" if fw.vlm_cache is False else fw.vlm_cache
    if setting not in VLM_CACHE_SETTINGS:
        raise ValueError(f"framework.vlm_cache must be one of {VLM_CACHE_SETTINGS}, got {fw.vlm_cache!r}")
    chunk = fw.vlm_cache_chunk
    if type(chunk) is not int or chunk <= 0:
        raise ValueError(f"framework.vlm_cache_chunk must be a positive integer, got {chunk!r}")
    return setting, chunk


def _slow_rows(slow_obs: SlowObservation, rows: tuple[int, ...]) -> SlowObservation:
    """The rows `rows` of a step's SlowObservation (runtime.sequence_skip_padding's cache), every per-row field."""

    def picked(values):
        return None if values is None else [values[row] for row in rows]

    return replace(
        slow_obs,
        images=picked(slow_obs.images),
        instructions=picked(slow_obs.instructions),
        state=None if slow_obs.state is None else slow_obs.state[list(rows)],
        harness=picked(slow_obs.harness),
        icl_demos=picked(slow_obs.icl_demos),
        geometry=picked(slow_obs.geometry),
        video_metadata=picked(slow_obs.video_metadata),
        sparse_history=picked(slow_obs.sparse_history),
    )


def _answer_rows(answer, rows: tuple[int, ...]):
    """The rows `rows` of a step's _StepAnswer."""
    index = list(rows)
    return replace(
        answer,
        texts=[answer.texts[row] for row in rows],
        given=answer.given[index],
        deltas=[answer.deltas[row] for row in rows],
        hidden=None if answer.hidden is None else answer.hidden[index],
    )


def _concat_inputs(parts: list):
    """Join processor outputs of control steps with one padded length along dim 0.

    Every tensor of a Qwen processor output is batch-first or image-first in sample order (input_ids, attention_mask,
    mm_token_type_ids [B, L]; pixel_values [patches, F]; image_grid_thw [images, 3]), so concatenating the steps in
    call order keeps image features aligned with their placeholder tokens. Non-tensor entries must agree.
    """
    if len(parts) == 1:
        return parts[0]
    merged = {}
    for key in parts[0].keys():
        values = [part[key] for part in parts]
        if all(isinstance(value, torch.Tensor) for value in values):
            merged[key] = torch.cat(values, dim=0)
        elif all(value == values[0] for value in values[1:]):
            merged[key] = values[0]
        else:
            raise ValueError(f"framework.vlm_cache cannot batch the processor output {key!r} across control steps")
    return type(parts[0])(merged)


@dataclass(frozen=True)
class _CachedStep:
    """Slow-branch result of one control step, sliced from a batched no-grad VLM call (framework.vlm_cache).

    Components:
        slow_obs: The step's SlowObservation; its time and versions go into the context.
        mode: "hidden" (projector trains: features are the VLM states it reads) or "projected" (projector frozen).
        features: "hidden": {VLM layer: [N, L, D_vlm]} of the mapped layers; "projected": per DiT block
            [N, L, D_e] or None (self-attention blocks), as TaskContext.layer_features of the call.
        attention_mask: [N, L] of the call: the processor's padding mask ("hidden") or the context mask
            ("projected", after context.mask_padding).
        rows: (start, stop) of the step's B rows in the call's N rows.
        text: Harness v1 with autoregressive subtasks: the step's no-grad answer token sums
            (SubtaskTextSupervision.token_sums) from the same call's logits; None otherwise and on steps that were
            not encoded (all rows padding).
        prefix: the call's prompt width L_p when its rows carry answers, where hidden answers start; else None.
        image_index: action_model.camera_pe: [N, L] image_ordinals of the call's input ids, cut like the features;
            None otherwise.
        kept: runtime.sequence_skip_padding: the step's valid rows (indices into its B rows) the call encoded, in
            order, with slow_obs reduced to them; () for a step without one (its slices are a neighbour's, read by
            nobody but a fully padded packed call); None (every other run) when all B rows were encoded.
    """

    slow_obs: SlowObservation
    mode: str
    features: dict | list
    attention_mask: torch.Tensor
    rows: tuple[int, int]
    text: torch.Tensor | None = None
    prefix: int | None = None
    image_index: torch.Tensor | None = None
    kept: tuple[int, ...] | None = None


@dataclass(frozen=True)
class _StepAnswer:
    """Harness v1 targets of one control step of a sequence batch, from the Harness processor's entries.

    Components:
        texts: B subtask strings (the step's annotated segment) or None (no annotation, padding row).
        given: bool [B] on the model device; False everywhere when harness.inputs leaves out subtask.
        deltas: B version-B harness_delta [2, 10] or None (null embedding).
        hidden: bool [B] on the model device, rows whose answer the DiT does not read; None without the flags.
    """

    texts: list
    given: torch.Tensor
    deltas: list
    hidden: torch.Tensor | None = None


@dataclass
class _HostTargets:
    """Host copies of one window batch's text targets, filled while the forward packs them on the host.

    The interface builds the prompt on the host (build_inputs(to_device=False)), the answer and FAST segments are
    appended there, and the packed tensors go to the device in one pinned copy; the losses read emptiness and
    selections from these copies instead of the device.

    Components:
        given: bool [B] host copy of subtask_given (None without text targets).
        text, fast: KnownPositions of the text and FAST labels (None when that supervision is off).
    """

    given: torch.Tensor | None = None
    text: KnownPositions | None = None
    fast: KnownPositions | None = None


@dataclass
class AlphaVLADefaultConfig:
    """Documented defaults of every AlphaVLA option; the YAML `framework` section overrides them."""

    name: str = "AlphaVLA"
    num_inference_steps: int = 10
    execution_horizon: int = 8
    state_dropout: float = 0.0

    # Task-text template; "{instruction}" is replaced by the instruction (with the state snapshot already appended).
    prompt_template: str = "{instruction}"

    # Frozen-VLM cache of sequence training. "auto": when no VLM parameter trains
    # (trainer.freeze_vlm or train_only=memory, no LoRA) and no Harness tokens, modules or block attention change the
    # VLM computation (prompt-only Harness v1 steps cache, their answers included),
    # forward_sequence encodes the control steps of a batch in batched no-grad VLM calls before the step loop; the
    # steps and their backward recomputation read the cached states of the mapped VLM layers, or the projected
    # context when the projector is frozen too. Otherwise, and with "off", every step runs the VLM as before.
    vlm_cache: str = "auto"
    # Positive number of samples per batched VLM cache call.
    vlm_cache_chunk: int = 64

    # === Slow branch: Qwen VLM ===
    qwenvl: dict = field(
        default_factory=lambda: {
            "family": "qwen3_vl",  # "qwen3_vl" | "qwen3_5"
            "base_vlm": "Qwen/Qwen3-VL-4B-Instruct",  # local path or hub id
            "attn_implementation": "sdpa",  # "sdpa" | "flash_attention_2" | "eager"
            "gradient_checkpointing": False,  # bool: recompute VLM activations during backward
            "use_fast_image_processor": False,  # bool: explicitly request the fast image processor
            "bidirectional_blocks": [],  # subset of observation / conditions / h_tokens with within-block attention
            "cuda_graph": {  # inference-only language/vision capture; input packing stays eager
                "enabled": False,  # bool: replay the decoder for eval-mode, batch-one causal inference
                "vision": True,  # bool: also capture the vision tower when cuda_graph.enabled is True
                "sequence_buckets": [256, 384, 512, 768, 1024],  # strictly increasing padded lengths, in tokens
            },
        }
    )

    # === Context handed from the VLM to the DiT ===
    context: dict = field(
        default_factory=lambda: {
            "dit_hidden_dim": 1024,  # DiT width D_e; every mapped VLM layer is projected to it
            # VLM layer (1 = first) read by each cross-attention block; None = evenly spaced, ending at the last
            "layer_map": None,
            # Hide padding from the DiT.
            "mask_padding": True,
        }
    )

    # === Fast branch: action head ===
    action_model: dict = field(
        default_factory=lambda: {
            "head_type": "layerwise_fm",  # "layerwise_fm" | "regression" (decision 12 comparison)
            "action_dim": 7,
            "action_horizon": 16,  # H, the single source of the chunk length
            "repeated_diffusion_steps": 4,  # noise draws per example in one training step
            "num_inference_timesteps": 4,
            "add_pos_embed": True,
            "max_seq_len": 1024,
            "num_target_vision_tokens": 32,  # learnable "future" tokens of the starVLA head
            "noise_beta_alpha": 1.5,
            "noise_beta_beta": 1.0,
            "noise_s": 0.999,
            # flow time from u ~ Beta(noise_beta_alpha, noise_beta_beta): "gr00t" tau = (s - u) / s (starVLA and
            # GR00T code, tau in [1 - 1/s, 1]); "robottt" tau = s * (1 - u) (RoboTTT eq. 5, pi0, the JAX suite;
            # tau in [0, s]). Both options use the same draw u.
            "noise_tau": "gr00t",
            # bool (GR00T N1.7 strict_action_padding_mask): the action dimensions a sample does not have
            # (False across the whole chunk in action_mask) are zeroed in the noisy input and the predicted velocity
            # in training, and in the sampled actions at every Euler step, so their noise never reaches the action
            # encoder. Sampling then needs each row's action_dim_mask. False keeps the earlier computation bitwise.
            "strict_dim_mask": False,
            # WarmPrior-Preview: a configurable warm prefix K, the rest cold. Paper default E=K=T/2.
            # Only an explicit per-request preview warms sampling; no model-global cache.
            "warm_prior": {"mode": "off", "sigma": 1.0, "warm_steps": "remaining"},
            "num_timestep_buckets": 1000,
            # Frame flag (modules/action_model/frame_flag.py): which frame a sample's actions are in, 0 a
            # camera frame, 1 a base frame with a valid camera extrinsic, 2 a base frame without (camera_geometry.py);
            # a zero-initialized learned row per value added to the DiT time condition. Off: no parameter, unchanged.
            "frame_flag": {
                "enabled": False,  # bool
                # "camera" | "base": the action frame of an inference request that names none (camera_pe reads it
                # too); simulator benchmarks deliver no extrinsics, so "base" gives flag 2 there
                "request_frame": "base",
            },
            # Camera extrinsic position encoding (CaPE of Qwen-RobotManip in GTA's form,
            # flow_matching_head/camera_pe.py): the DiT cross-attention transforms the keys and values of every context
            # position by the inverse extrinsic of its camera relative to the action frame. No parameters; off, or every
            # pose the identity, computes exactly what it did before.
            "camera_pe": {
                "enabled": False,  # bool
                "dims": 32,  # rotated channels per attention head: a multiple of 4, at most attention_head_dim
                # "off" | "random": tests and smoke runs only, every camera a random rigid pose fixed by the sample
                # identity and valid (flag 1).
                "synthetic_poses": "off",
            },
            "dit_plugins": {
                "condition_attention": {
                    "enabled": False,  # bool: add an independent gated condition-attention residual
                    "blocks": None,  # zero-based DiT block indices; None selects every block
                },
            },
            "cuda_graph": {
                "enabled": False,  # bool: capture the inference sampling loop on first use of each bucket
                "context_buckets": [256, 384, 512, 768, 1024, 1536, 2048],  # ascending context lengths, in tokens
            },
            "diffusion_model_cfg": {
                "num_layers": 16,  # DiT depth, independent of the VLM depth
                "attention_head_dim": 64,
                # True (default): odd blocks self-attend, so registers, state and action tokens see each
                # other (RoboTTT: actions see the registers); False: every block cross-attends (reference config)
                "interleave_self_attention": True,
                "dropout": 0.2,
                "final_dropout": True,
                "norm_type": "ada_norm",
                "positional_embeddings": None,
            },
        }
    )

    # === Proprioceptive state path (decision 1 candidates) ===
    state: dict = field(default_factory=lambda: {"mode": "A", "state_dim": 7})

    # === High-frequency sensors: stream name -> spec ===
    sensors: dict = field(default_factory=lambda: {"enabled": False, "streams": {}})

    # === Harness conditions ===
    harness: dict = field(
        default_factory=lambda: {
            "mode": None,  # None | "steerable" (method 2) | "h_token" (method 1) | "module" (method 3)
            "inputs": None,  # None | list[str]: allowed external conditions; None keeps all, [] accepts none
            "dit_route": "context",  # "context" | "plugin": H/module tokens use main context or S2 attention
            "main_view": 0,  # index of the fixed third-person camera in `image`; the trace is drawn on it
            "image_size": 224,  # longest side (pixels) of the goal image and the trace image
            "point_2d_format": "legacy",  # "legacy" | "qwen3vl": plain text or integer point_2d JSON coordinates
            # "lines": absent conditions write nothing | "fixed" (Harness v1, harness/slots.py): 3D pose, 2D
            # point and subgoal image slots are always written, null when absent; needs mode "steerable"
            "slot_format": "lines",
            # fixed slots without a value: "write" them as null | "omit" their lines; with nothing given the
            # segment and its marker are left out, so the prompt equals the one without Harness
            "null_slots": "write",
            # 3D slot per frame: "write" position and roll / pitch / yaw | "omit" the position only; the
            # recipe sets it in data_engine_adapter.harness, the AlphaBrain adapter copies it here (harness/slots.py)
            "goal_pose_orientation": {"camera": "write", "base": "write"},
            # orientation of a full 3D pose: "rpy" roll / pitch / yaw degrees | "rot6d" the rotation matrix's
            # first two columns; copied from data_engine_adapter.harness like goal_pose_orientation (harness/slots.py)
            "goal_pose_rotation": "rpy",
            "metadata_fields": [],  # optional episode metadata lines before the fixed spatial slots
            "slot_arms": [None],  # fixed slots per arm when a package names none: [None] or names such as left, right
            "pose_frame": "base",  # fixed 3D pose slot frame: "base" (robot base) | "camera" (main camera, current step)
            "slot_value_format": "tuple",  # fixed slot values: "tuple" (plain) | "json" (Qwen-style point_2d / pose_3d)
            # 3D target route: "text" (version A, the 3D pose slot) | "adaln" (version B, harness/pose_condition.py:
            # the pose relative to the current end effector, MLP into the DiT time modulation; no 3D slot)
            "pose_route": "text",
            "pose_condition": {"position_scale": 10.0},  # version B: positions in meters times this before the MLP
            "h_token": {
                "num_tokens": 16,  # K_h learned H tokens when groups is None; otherwise unused
                "groups": None,  # optional group -> positive count; fixed subtask / spatial / goal_image order
                "group_mask": False,  # bool: block cross-group H attention in VLM full-attention layers
                "mask_conditions_from_dit": True,  # bool: hide condition text and template tail from DiT
            },
            # Atomic added tokens in both Qwen tokenizers, reserved here rather than ordinary task text.
            "placeholder": "<|fim_pad|>",  # H placeholder; not a chat delimiter or a vision placeholder
            "segment_marker": "<|repo_name|>",  # Harness segment start; distinct from the H placeholder
            "heads": ["point_3d", "subtask", "goal_image"],  # intermediate supervision
            "head_hidden_dim": 256,  # hidden width of each pooled head's MLP
            "trace_points": 8,  # N in the [N, 2] trace target; must match data-side resampling
            "subtask_dim": 768,  # frozen sentence feature width; match the caller's offline encoder
            "goal_image_dim": 1024,  # frozen image feature width; match the caller's offline encoder
            "head_loss_weights": {},  # head name -> weight, default 1.0
            "head_given_weight": 1.0,  # float in [0, 1]: condition-loss multiplier for valid given samples
            "aux_heads": {},  # name -> {shape: [...], loss: l1|mse|cosine|ce, weight: float}
            "module": {
                "condition_groups": None,  # None | list[str]: numeric groups; None follows heads, text appends subtask
                "tokens_per_condition": 4,  # G learned queries per condition group; K_h = G * number of groups
                "num_layers": 2,  # cross-attention / self-attention / feed-forward aggregation blocks
                "num_heads": 8,  # attention heads of the aggregation layers; the module width is the DiT width
                "read_layers": [-1],  # VLM layers: 1 = first, -1 = last; concatenate projected layer sequences
                "alignment_weight": 1.0,  # latent token cosine-loss weight; explicit replacement requires zero
                "replace_space": "latent",  # "latent": replace predicted tokens; "explicit": encode detached head values
                "pred_mix_prob": 0.0,  # float [0, 1]: explicit training probability of predictions on valid ungiven rows
                "group_mask": False,  # bool: restrict aggregation self-attention to queries in the same condition group
            },
        }
    )

    # === Subtask supervision ===
    subtask_supervision: dict = field(
        default_factory=lambda: {
            "mode": "embedding",  # "embedding" | "autoregressive" (Qwen, no H) | "register_text" (H -> frozen LM)
            "autoregressive": {
                "max_label_tokens": 32,  # positive int: maximum supervised subtask text tokens, excluding the suffix
                "loss_weight": 1.0,  # number >= 0: multiplier of mean valid-token cross entropy
                "max_new_tokens": 32,  # positive int: default decode_subtask generation limit, in tokens
                # "harness": a given subtask is written as "Subtask:" in the Harness segment | "answer": it is
                # teacher-forced in the answer segment and the Harness segment omits it (π0.5 replacement)
                "given_placement": "harness",
                "given_ce": True,  # bool: cross entropy also on rows whose subtask was given
                # bool: the DiT context covers the answer through its end token; False reads the prefix only
                "dit_reads_answer": False,
                # bool: inference reads the VLM states out of the subtask generation (subtask/generation_states.py)
                # instead of a second prompt + answer pass; False keeps the two passes
                "reuse_generation_states": False,
            },
            "register_text": {
                "decoder_path": None,  # required local HF decoder directory in register_text mode; machine override
                "loss_weight": 0.1,  # finite number >= 0: mean valid-token CE multiplier (DualCoT-VLA)
                "max_label_tokens": 32,  # positive int: maximum text tokens, excluding the appended EOS
                "max_new_tokens": 32,  # positive int: default decode_subtask generation limit, in tokens
            },
        }
    )

    # === Training-only discrete action supervision ===
    fast: dict = field(
        default_factory=lambda: {
            "enabled": False,  # bool: append FAST action targets after the prompt/subtask; DiT never reads them
            "supervise": True,  # bool: False keeps the expanded vocabulary without FAST targets or loss
            "tokenizer_path": "physical-intelligence/fast",  # FAST+ processor; machine override to a local directory
            "vocab_size": 2048,  # positive int: processor vocabulary, validated before training
            "max_tokens": 256,  # positive int: drop longer FAST chunks; excludes marker and closing token
            "min_prefix_steps": 1,  # positive int: shortest valid time prefix to encode; excluded from resume signatures
            "loss_weight": 1.0,  # finite number >= 0: multiplier of FAST token/end cross entropy
            "ce_reduction": "chunk",  # "chunk": mean of row means | "token": mean of all target tokens
        }
    )
    knowledge_insulation: dict = field(
        default_factory=lambda: {
            "enabled": False,  # bool: detach VLM states before the projector; requires FAST supervision
            "release_after_steps": None,  # None: never release | nonnegative int: resume flow gradients at this step
        }
    )

    # Optional fork-step weighting of the sequence loss.
    fork_weight: dict = field(
        default_factory=lambda: {
            "weight": 1.0,  # finite number > 0: factor of the fork step's error
            "fork_table": None,  # fork table json path when weight != 1
            "scene_key": "scene",  # batch extras key holding each row's scene
        }
    )

    # Reserved prompt rendering for demonstrations.
    icl: dict = field(
        default_factory=lambda: {
            "enabled": False,  # bool: enable demonstration conditioning
            "mode": "prompt",  # "prompt": reserved Qwen prompt rendering
            "max_demos": 1,  # demonstrations per sequence
            "max_frames_per_demo": 64,  # maximum uniformly selected frames per demonstration
            "frames_per_write": 8,  # read only by the removed ttt mode; still validated to divide max_frames_per_demo
            "demo_context_grad": True,  # bool, read only by the removed ttt mode
        }
    )

    # Execution memory.
    memory: dict = field(
        default_factory=lambda: {
            "enabled": False,  # bool: enable TTT inside action-expert attention residuals
            "driver": "step",  # "step": write/read every control step, sequence training (the only driver)
            "write_rule": "gd",  # "gd": one analytic gradient step; reserved: muon, delta, deltaproduct, temporal
            "placement": "action_expert",  # "action_expert": inside DiT blocks; reserved: interface
            "blocks": None,  # zero-based DiT block indices; None selects all blocks
            "num_registers": 16,  # learned register tokens before the actions in every control step
            "freeze_after_demo": False,  # bool: execution steps only read, demonstration steps write
            "write_state": True,  # bool: valid state tokens (state modes B, C) write whenever the registers do
            # "executed": only the first execution_horizon action tokens (inside the episode) write;
            # "all": every action token writes, as in legacy settings (runs saved without the key load as "all").
            # Applies to write_source "main" only.
            "write_actions": "executed",
            # Where the writes come from (TTT in VLA arXiv 2610.32094 section 3.2.2). "branch": a
            # separate write pass of the action expert over [state token, registers] at the clean-data flow time
            # writes the fast weights, the action passes only read the previous step's (their tokens see the noisy
            # future actions, so they must not write). "main": the action pass writes its registers, state and action
            # tokens and reads its own write, as in legacy settings (runs saved without the key load as "main").
            "write_source": "branch",
            # write_source "branch" only. actions: "none" (default), the branch is [state token, registers];
            # "executed" adds the first execution_horizon clean actions (training: the targets; inference: the chunk
            # the robot executes), only those inside the episode.
            "write_branch": {"actions": "none"},
            # "last": commit only the final denoising round | "every": commit every round (write_source "main" only)
            "denoise_commit": "last",
            "recompute": "step",  # "none" | "step": recompute each control step in backward | "sqrt": every ceil(sqrt T)
            # flow time tau in [0, 1] of demonstration passes, where 1 is clean data; None: 1.0 (JAX long memory)
            "demo_time": None,
            # bool: truncated backpropagation across segments (RoboTTT): forward_sequence takes the detached
            # end state of the same slot's previous segment as memory_state and returns its own end state; the
            # trainer pairs it with data_engine read.sequence.carry, which keeps rows on their episode slots
            "carry": False,
            # with carry: "run", a slot's state continues into the same microbatch index of the next update;
            # "update", the windows of one update chain on the same slots and every update starts at W0
            # (data_engine read.sequence.update_reset; gradient_accumulation_steps windows per update)
            "carry_scope": "run",
            "ttt": {
                "num_heads": 16,  # independent fast-weight heads per DiT block
                "head_dim": 64,  # query/key/value width per head, even (RoPE pairs feature halves)
                "hidden": 256,  # inner MLP hidden width per head
                "rope_theta": 10000.0,  # base of rotary frequencies
                "gate_init": 0.001,  # initial per-channel tanh gate argument
                "base_lr": 0.1,  # multiplier of the learned inner-loop step size
                "lr_divisor": 64,  # inner step-size divisor; None uses head_dim
                "init_std": 0.02,  # standard deviation of normal parameter initialization
                "inner_stop_grad": False,  # bool: stop gradients through the inner update only
                # "off" | "default": torch.compile of each block's write/read (Inductor); "off"
                # runs eager and bitwise as before, "default" rounds differently
                "compile": "off",
            },
            "telemetry": {
                "every_steps": 500,  # positive int: sequence forwards between memory statistics in `metrics`
                "probe_batches": 2,  # positive int: fixed batches the trainer passes to memory_probe
            },
            # Auxiliary memory loss: a rule from memory/registry.AUX_RULES observes
            # every block of every sequence-training step and adds weight * aux_loss to total_loss; rule-specific
            # keys sit next to name and weight. None: no rule, the model computes exactly what it did before.
            "aux": {
                "name": None,  # None | registered rule name: const_readout (example); recall rules are added by name
                "weight": 0.1,  # finite number >= 0, the factor of aux_loss in total_loss
            },
        }
    )


@FRAMEWORK_REGISTRY.register("AlphaVLA")
class AlphaVLA(BaseFramework):
    """Qwen VLM + layer-wise flow-matching expert with two-rate inference.

    Components:
        qwen_vl_interface: QwenVLInterface, slow branch (attribute name expected by the starVLA / AlphaBrain trainers)
        project_layers: LayerwiseProjector, layer map + projection to the DiT width
        action_model: LayerwiseFlowMatchingHead (or the regression comparison head)
        dit_plugins: independently switched DiT attention plugins; empty ModuleList when all are disabled
        state_encoder: StateEncoder, state modes B and C only
        sensor_encoders: one SensorEncoder per stream, only when sensors are enabled
        harness: selected HarnessMethod for prompts, context, supervision and external replacement, or None
        subtask_supervision: parameter-free Qwen text supervision/decoding, or None for the embedding baseline
        subtask_decoder: trainable H projection and frozen small LM, only in register_text mode
        memory: execution-memory driver from build_memory (StepMemory) with its fast weights, or None
        graphed_sampler: optional inference-only CUDA graphs, owned separately from registered model parameters
    """

    def __init__(self, config) -> None:
        super().__init__()
        self.config = merge_framework_config(AlphaVLADefaultConfig, config)
        fw = self.config.framework
        validate_framework_config(fw)
        trainer = self.config.get("trainer", {})
        self.train_only_vlm = trainer.get("train_only") == "vlm"
        if trainer.get("train_only") == "probe" and "probe_heads" not in fw:
            raise ValueError("trainer.train_only=probe needs framework.probe_heads")
        # train_only probe: FAST tokens stay in the prompt, their cross entropy is discarded (probe_forward.py)
        if (
            fw.fast.enabled
            and fw.fast.supervise
            and (trainer.get("freeze_vlm", False) or trainer.get("train_only") not in (None, "vlm", "probe"))
        ):
            raise ValueError(
                "FAST supervision requires a trainable VLM; set framework.fast.supervise: false for this stage"
            )
        text_cfg = fw.subtask_supervision
        if self.train_only_vlm and not (
            (fw.fast.enabled and fw.fast.supervise and fw.fast.loss_weight > 0)
            or (text_cfg.mode in ("autoregressive", "register_text") and text_cfg[text_cfg.mode].loss_weight > 0)
        ):
            raise ValueError("trainer.train_only=vlm requires FAST or autoregressive/register_text subtask CE enabled")
        if self.train_only_vlm and fw.harness.mode == "module" and text_cfg.mode == "register_text":
            raise ValueError(
                "trainer.train_only=vlm keeps the Harness module frozen, and with harness.mode 'module' the "
                "register_text decoder reads the subtask through it untrained; use harness.mode 'h_token'"
            )
        if self.train_only_vlm and "probe_heads" in fw:
            raise ValueError("framework.probe_heads trains action heads; trainer.train_only=vlm trains none of them")
        if "probe_heads" in fw and trainer.get("train_only") != "probe":
            # The probe forward returns the probe losses only: without the freeze, the backbone and the original head
            # would sit in the optimizer untrained. V2's probe_config checks the same; this covers direct builds.
            raise ValueError(
                f"framework.probe_heads needs trainer.train_only=probe, got {trainer.get('train_only')!r}; leave "
                "framework.probe_heads out to train or evaluate a single head"
            )
        missing = unimplemented_features(fw)
        if missing:  # fail before loading the 4B VLM
            raise NotImplementedError(f"enabled but not implemented: {missing}")
        self.action_horizon = fw.action_model.action_horizon
        self.execution_horizon = fw.execution_horizon
        self.repeated_diffusion_steps = fw.action_model.repeated_diffusion_steps
        self.fork_weight = float(fw.fork_weight.weight)
        self.fork_scene_key = str(fw.fork_weight.scene_key)
        self.fork_table = load_fork_table(str(fw.fork_weight.fork_table)) if self.fork_weight != 1.0 else None
        self.state_mode = fw.state.mode
        self.harness_mode = fw.harness.mode
        self.harness_cfg = fw.harness
        self.icl_cfg = fw.icl
        self.prompt_template = fw.prompt_template
        self.mask_padding = fw.context.mask_padding
        self.bidirectional_blocks = tuple(fw.qwenvl.bidirectional_blocks)
        self.frame_flag_on = bool(fw.action_model.frame_flag.enabled)
        self.camera_pe_on = bool(fw.action_model.camera_pe.enabled)
        self.request_frame = fw.action_model.frame_flag.request_frame
        self.vlm_cache, self.vlm_cache_chunk = _vlm_cache_settings(fw)
        # (VLM parameter count, LoRA present, trainable VLM tensors, projector trains) of the last unwrapped check
        self._vlm_parameter_flags = None

        # Validate and build plugins before loading the VLM; disabled plugins consume no RNG or parameter keys.
        dit_cfg = fw.action_model.diffusion_model_cfg
        dit_hidden_dim = fw.context.dit_hidden_dim
        self.dit_plugins = get_dit_plugins(
            fw.action_model.dit_plugins,
            dit_hidden_dim,
            dit_hidden_dim // dit_cfg.attention_head_dim,
            dit_cfg.num_layers,
        )

        # Step 1: slow branch
        self.qwen_vl_interface = get_vlm_model(fw.qwenvl)
        self.fast_tokenizer, self.fast_supervision = None, None
        if fw.fast.enabled:
            if fw.fast.supervise:  # only FAST supervision encodes actions
                self.fast_tokenizer = FastActionTokenizer(fw.fast.tokenizer_path, fw.fast.vocab_size)
            # Resize before Harness installs its input-embedding hook; resizing preserves the RNG stream.
            self.qwen_vl_interface.enable_fast_tokens(fw.fast.vocab_size)
        vlm_hidden_dim = self.qwen_vl_interface.hidden_size

        # Step 2: action head (its depth does not follow the VLM)
        # Reserve index 0 for state even when only sensors are enabled; streams keep config order.
        self.fast_token_types = ["state"] if self.state_mode in ("B", "C") or fw.sensors.enabled else []
        if fw.sensors.enabled:
            self.fast_token_types.extend(fw.sensors.streams)
        warm_prior = warm_prior_settings(fw.action_model.get("warm_prior"))
        warm_head_options = {"execution_horizon": fw.execution_horizon} if warm_prior["mode"] != "off" else {}
        self.action_model = get_action_model(fw.action_model, dit_hidden_dim, self.fast_token_types, **warm_head_options)
        self.action_model.num_inference_timesteps = fw.num_inference_steps
        graph_cfg = fw.action_model.cuda_graph
        self.graphed_sampler = (
            GraphedSampler(self.action_model, list(graph_cfg.context_buckets)) if graph_cfg.enabled else None
        )

        # Step 3: which VLM layer each DiT block reads, projected to the DiT width
        layer_map = build_layer_map(
            num_vlm_layers=self.qwen_vl_interface.num_layers,
            num_dit_layers=dit_cfg.num_layers,
            interleave_self_attention=dit_cfg.interleave_self_attention,
            layer_map=fw.context.layer_map,
        )
        self.project_layers = LayerwiseProjector(layer_map, vlm_hidden_dim, dit_hidden_dim)

        # Step 4: fast-side encoders
        self.state_encoder = (
            StateEncoder(fw.state.state_dim, dit_hidden_dim, token_type=0, state_dropout=fw.state_dropout)
            if self.state_mode in ("B", "C")
            else None
        )
        self.sensor_encoders = None
        if fw.sensors.enabled:
            self.sensor_encoders = nn.ModuleDict(
                {
                    name: SensorEncoder(spec, dit_hidden_dim, token_type=token_type)
                    for token_type, (name, spec) in enumerate(fw.sensors.streams.items(), start=1)
                }
            )

        # Step 5: method three needs the frozen LM width before constructing its text-value encoder.
        module_subtask_text = fw.harness.mode == "module" and fw.subtask_supervision.mode == "register_text"
        if module_subtask_text:
            self.subtask_decoder = RegisterTextDecoder(fw.subtask_supervision.register_text, dit_hidden_dim)
            self.harness = get_harness_method(fw.harness, self.qwen_vl_interface, dit_hidden_dim, self.subtask_decoder)
        else:
            self.harness = get_harness_method(fw.harness, self.qwen_vl_interface, dit_hidden_dim)
        # Packed training calls (runtime.vlm_text_packing) scatter back only the VLM states read here.
        self.qwen_vl_interface.packed_hidden_layers = self._packed_hidden_layers()

        # Step 6: text supervision uses Qwen directly or a frozen decoder fed by the subtask H group.
        self.subtask_supervision = (
            SubtaskTextSupervision(
                fw.subtask_supervision.autoregressive,
                self.qwen_vl_interface.processor,
                getattr(self.qwen_vl_interface, "chat_template_kwargs", None),
            )
            if fw.subtask_supervision.mode == "autoregressive"
            else None
        )
        if not module_subtask_text:
            self.subtask_decoder = (
                RegisterTextDecoder(fw.subtask_supervision.register_text, vlm_hidden_dim)
                if fw.subtask_supervision.mode == "register_text"
                else None
            )

        # Step 7: optional execution memory; disabled construction consumes no random numbers.
        self.memory_cfg = fw.memory
        self.memory = (
            build_memory(fw.memory, dit_hidden_dim, dit_cfg.num_layers, execution_horizon=fw.execution_horizon)
            if fw.memory.enabled
            else None
        )

        # Step 8: Harness 3D version B, built last so no earlier parameter or random draw moves.
        self.pose_condition = (
            PoseCondition(dit_hidden_dim, fw.harness.pose_condition.position_scale)
            if fw.harness.mode is not None and fw.harness.pose_route == "adaln"
            else None
        )
        # Step 9: frame flag, after everything else and drawing no random numbers (a zero table).
        self.frame_flag = FrameFlagEmbedding(dit_hidden_dim) if self.frame_flag_on else None
        self._memory_task_step = 0  # next step position of the current episode at inference
        self.denoise_readout = None  # inference-only accel readout (set_denoise_readout); None = off
        self._sequence_calls = 0  # training sequence forwards, for the telemetry interval
        # memory_age_probe and runtime.source_metrics: a list receiving the detached per-row squared action errors of
        # every action-head call ([k*B] per window call or per control step, noise repetitions row-major); None (as in
        # training without either) computes nothing more. _row_count_sink likewise receives the per-row valid action
        # entries [B] (before repetitions) of each forward.
        self._row_error_sink = None
        self._row_count_sink = None
        self.sequence_step_chunk = 1  # runtime.sequence_step_chunk, set by enable_sequence_step_chunk
        self.sequence_skip_padding = False  # runtime.sequence_skip_padding, likewise
        self.vlm_cache_host_targets = False  # runtime.vlm_cache_host_targets, set by enable_vlm_cache_host_targets
        self._tf32_logged = False
        self._training_step = 0
        if fw.fast.enabled and fw.fast.supervise:
            answer = self.subtask_supervision or SubtaskTextSupervision(
                fw.subtask_supervision.autoregressive,
                self.qwen_vl_interface.processor,
                getattr(self.qwen_vl_interface, "chat_template_kwargs", None),
            )
            self.fast_supervision = FastActionSupervision(fw.fast, self.fast_tokenizer, self.qwen_vl_interface, answer)
        # Sequence steps always return the same layout, including steps with no supervised tokens.
        self._sequence_text_end = 1 + (self.subtask_supervision.TOKEN_SUMS if self.subtask_supervision else 0)
        self._sequence_fast_end = self._sequence_text_end + (
            self.fast_supervision.FAST_SUMS if self.fast_supervision else 0
        )
        # Step 10: probe heads, last, each on its own seed inside a fork of the global CPU stream; None (as
        # without framework.probe_heads) registers nothing and draws nothing. _context_from_hidden hands the probe
        # forward its hidden states through _probe_hidden_sink (None otherwise).
        self._probe_hidden_sink = None
        self.probe_heads = build_probe_heads(
            fw, self.qwen_vl_interface.num_layers, vlm_hidden_dim, self.fast_token_types
        )
        if self.probe_heads is not None:
            self.qwen_vl_interface.packed_hidden_layers = self._packed_hidden_layers()

    def enable_sequence_step_chunk(self, chunk: int, skip_padding: bool = False, merge_writes: bool = False) -> None:
        """Pack `chunk` consecutive control steps into one action-head call in sequence training (runtime key
        sequence_step_chunk, not signed); 1 restores one step per call. Raises when the model cannot (check_step_chunk:
        memory off, write_source main, memory.aux, recompute sqrt, DiT plugins or dropout, FAST supervision, train_only
        vlm). Evaluation-mode forwards (memory_probe) and inference keep one step per call. skip_padding (runtime key
        sequence_skip_padding, chunk > 1 only) leaves the padded (row, step) cells out of the packed head call; every
        group, a last one of one step too, then runs _sequence_chunk. merge_writes (runtime key sequence_merge_writes,
        chunk > 1 only) runs each block's writes of a packed call as one TTTLayer.write_steps call
        (StepMemory.merge_writes)."""
        chunk = chunk_setting(chunk)
        if chunk > 1:
            check_step_chunk(self, chunk)
        if type(skip_padding) is not bool or (skip_padding and chunk == 1):
            raise ValueError(
                f"runtime.sequence_skip_padding must be a boolean, true only with runtime.sequence_step_chunk > 1, "
                f"got {skip_padding!r} with {chunk}"
            )
        if type(merge_writes) is not bool or (merge_writes and chunk == 1):
            raise ValueError(
                f"runtime.sequence_merge_writes must be a boolean, true only with runtime.sequence_step_chunk > 1, "
                f"got {merge_writes!r} with {chunk}"
            )
        self.sequence_step_chunk, self.sequence_skip_padding = chunk, skip_padding
        if self.memory is not None:
            self.memory.merge_writes = merge_writes

    def enable_vlm_cache_host_targets(self) -> None:
        """Build the frozen-VLM cache's answer labels, their supervised positions and the M-RoPE positions on the host
        (runtime key vlm_cache_host_targets, not signed), as the window path does.

        The steps' valid, execution and given flags come to the host in one copy per window; each step's labels are
        masked there with the same rules, the call projects and slices its answer logits at host-known positions
        (known_positions, SupervisedLogits.known_rows) and the token sums select by integer index
        (SubtaskTextSupervision.token_sums with positions). Every value is bit for bit that of the device path; only
        the host reads back nothing from the device.
        Raises when the model has no frozen-VLM cache (framework.vlm_cache off) or its interface cannot build host
        inputs (builds_host_inputs).
        """
        if self.vlm_cache == "off":
            raise ValueError("runtime.vlm_cache_host_targets needs the frozen-VLM cache (framework.vlm_cache auto)")
        if not getattr(self.qwen_vl_interface, "builds_host_inputs", False):
            raise ValueError("runtime.vlm_cache_host_targets needs a VLM interface that builds host inputs")
        self.vlm_cache_host_targets = True

    @staticmethod
    def _cache_host_flags(steps: list[tuple], text: bool) -> torch.Tensor:
        """bool [T, 3, B] (without answers [T, 2, B]) on the host: each step's valid, execution (kind EXEC) and given
        flags, in one device read (runtime.vlm_cache_host_targets)."""
        rows = [(step[4].valid, step[4].kind == EXEC, *((step[5].given,) if text else ())) for step in steps]
        return torch.stack([torch.stack(row) for row in rows]).cpu()

    def set_training_step(self, step: int) -> None:
        """Set completed optimizer updates before forward; resume restores the trainer's counter."""
        if type(step) is not int or step < 0:
            raise ValueError(f"training step must be a nonnegative integer, got {step!r}")
        self._training_step = step

    def _insulate_knowledge(self) -> bool:
        cfg = self.config.framework.knowledge_insulation
        return (
            cfg.enabled
            and not self.train_only_vlm
            and (cfg.release_after_steps is None or self._training_step < cfg.release_after_steps)
        )

    @property
    def harness_inputs(self) -> tuple[str, ...] | None:
        """Return allowed external condition names, or None for all conditions, without exposing mutable config."""
        inputs = self.harness_cfg.inputs
        return None if inputs is None else tuple(inputs)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def forward(
        self, examples: list[dict] | dict, *, qwen_inputs=None,
        qwen_subtask: PreparedSubtaskInputs | None = None,
    ) -> dict[str, torch.Tensor]:
        """Training forward: one joint pass, no inference cache.

        Slow input order: views, task text with state snapshot, ICL demonstrations, Harness segment, H tokens.
        A dict batch is a sequence batch and goes to forward_sequence, so DDP and FSDP wrappers that only
        intercept forward also cover step-memory training.

        Args:
            examples: a sequence batch (see _forward_sequence), or B dicts with
                image: list[PIL.Image], one per view, slow observation at t0 - Δ
                lang: str, task instruction
                action: np.ndarray [T, A], normalized; the last H steps are the target chunk
                action_mask: np.ndarray [H, A] bool (optional); False on padded dimensions
                state_snapshot: np.ndarray [S] at t0 - Δ (optional; written into the prompt in state modes A, B)
                state, state_relative_time: np.ndarray [W, S] and [W] ending at t0 (state modes B, C)
                state_valid: np.ndarray [W] bool, True for observed state, False for padding (required in B, C)
                harness: HarnessConditions after data-side dropout (Harness modes); harness_labels: per-head
                    labels (methods 1 and 3; method 3 replaces groups selected by given)
                aux_labels: name -> target array, integer CE index or None (required when aux_heads is nonempty)
                subtask_text: str or None; subtask_given: bool (required in autoregressive and register_text modes)
                subtask_hidden: bool (optional, processor subtask_hide_prob): the DiT does not read the row's answer
            qwen_inputs: preprocessed Qwen tensors on the model device for window training.
            qwen_subtask: labels and prefix boundary when qwen_inputs includes teacher-forced answers.

        Returns:
            `action_loss`, `total_loss`, `harness_<head>_loss` (methods 1 and 3), and
            `harness_alignment_loss` (method 3, latent only), and configured `harness_aux_<name>_loss`,
            all scalar tensors, plus `action_valid_count` before noise repetitions,
            plus detached `harness_<head>_err_given` / `err_absent` diagnostics for nonempty groups.
            Text modes add `subtask_text_loss` and detached `subtask_text_ce_given` / `ce_absent`
            and `subtask_text_acc_given` / `acc_absent` for groups with supervised tokens; with subtask_hidden
            flags also `harness_subtask_hidden_rate`, the share of annotated rows whose answer was hidden.
            FAST adds `fast_loss` and row/token counts and accuracy. VLM-only training returns just the text/FAST
            losses, their metrics, and `action_valid_count` counting rows with active text/FAST targets.
        """
        if qwen_inputs is not None and (
            isinstance(examples, dict) or self.probe_heads is not None or self.harness is not None
            or self.fast_supervision is not None
        ):
            raise ValueError("Preprocessed Qwen inputs require window training without FAST or Harness")
        if qwen_subtask is not None:
            if qwen_inputs is None or self.subtask_supervision is None:
                raise ValueError("Prepared subtask inputs require autoregressive supervision and Qwen inputs")
            answer = self.config.framework.subtask_supervision.autoregressive
            if answer.given_placement != "answer" or answer.dit_reads_answer:
                raise ValueError("Prepared subtask inputs require an answer segment outside the action context")
        elif qwen_inputs is not None and self.subtask_supervision is not None:
            raise ValueError("Worker Qwen inputs require the prepared subtask labels")
        if self.probe_heads is not None:
            return probe_forward(self, examples)  # framework/probe_forward.py
        if isinstance(examples, dict):
            return self.forward_sequence(examples)
        if isinstance(self.memory, StepMemory) and not self.train_only_vlm:
            raise ValueError("memory.driver='step' trains on sequence batches: pass a dict batch (forward_sequence)")
        if self.fork_table is not None:
            raise ValueError("framework.fork_weight weighs sequence batches only: pass a dict batch (forward_sequence)")

        # Step 1: collect labels and text targets without consuming model RNG.
        slow_obs = self._slow_observation(examples)
        if self._geometry_on() and (slow_obs.geometry is None or any(row is None for row in slow_obs.geometry)):
            raise ValueError(
                "action_model.frame_flag / camera_pe training needs every example's camera_geometry "
                "(AlphaVLAProcessor camera_geometry); only inference requests fall back to the request frame"
            )
        host_inputs = qwen_subtask is not None or getattr(self.qwen_vl_interface, "builds_host_inputs", False)
        host = _HostTargets() if host_inputs else None
        labels, aux_labels, texts, given = self._collect_training_targets(examples, host)
        hidden = self._hidden_answers([ex.get("subtask_hidden") for ex in examples])  # None without the flags

        # Step 2: encode the prefix; autoregressive supervision appends an answer segment.
        fast_labels = None
        if qwen_subtask is not None:
            context, logits, text_labels = self._encode_training(
                slow_obs, texts, labels, given, host, hidden,
                qwen_inputs=qwen_inputs, qwen_subtask=qwen_subtask,
            )
        elif qwen_inputs is not None:
            context = self._context_from_hidden(slow_obs, qwen_inputs, self._vlm_hidden(qwen_inputs))
            logits = text_labels = None
        elif self.fast_supervision is not None:
            context, logits, text_labels, fast_labels, fast_prefix_count = self._encode_fast_supervised(
                slow_obs, labels, texts, given, examples, host, hidden_rows=hidden
            )
        else:
            context, logits, text_labels = self._encode_supervised(slow_obs, labels, texts, given, host, hidden)

        # Step 3: supervise original text predictions, before the action-loss noise draws.
        text_losses = self._text_losses(context, texts, given, logits, text_labels, host)
        if hidden is not None:
            text_losses.update(self._hidden_rate(examples))
        if fast_labels is not None:
            known = {} if host is None else {"positions": host.fast}
            text_losses.update(self.fast_supervision.loss(logits, fast_labels, fast_prefix_count, **known))
        if self.train_only_vlm:
            if self.subtask_decoder is not None:
                supervised = torch.tensor([text is not None for text in texts], device=self.device)
                supervised &= self.config.framework.subtask_supervision.register_text.loss_weight > 0
            else:
                supervised = text_labels.ne(-100).any(1)
                if self.subtask_supervision is not None:
                    supervised &= self.config.framework.subtask_supervision.autoregressive.loss_weight > 0
            if fast_labels is not None and self.config.framework.fast.loss_weight > 0:
                supervised = supervised | fast_labels.ne(-100).any(1)
            # Keep the committed trainer's count contract without running the flow head or using action validity
            # to discard an otherwise labeled text row. Counts weight microbatches; CE reduction is within a batch.
            losses = {"action_valid_count": supervised.sum(), **text_losses}
            total = sum(value for name, value in losses.items() if name.endswith("_loss"))
            if not total.requires_grad:
                states = logits if logits is not None else self.harness.subtask_prefix(context)
                total = total + zero_loss(states)
            losses["total_loss"] = total
            return losses

        # Step 4: encode the latest fast-side observation once.
        fast_tokens = self._encode_fast(self._fast_observation(examples))
        context = self._with_pose_condition(context, [ex.get("harness_delta") for ex in examples])

        # Step 5: repeat the batch for independent flow-matching noise draws.
        action_loss, action_valid_count = self._action_loss(examples, context, fast_tokens)

        # Step 6: supervise Harness predictions before replacement, preserving loss insertion order.
        losses = {"action_loss": action_loss, "action_valid_count": action_valid_count}
        if self.harness is not None:
            losses.update(self.harness.losses(context, labels, aux_labels))
        losses.update(text_losses)

        # Step 7: sum in the original order for the trainer.
        losses["total_loss"] = sum(value for name, value in losses.items() if name.endswith("_loss"))
        return losses

    def _collect_training_targets(
        self, examples: list[dict], host: _HostTargets | None = None
    ) -> tuple[HarnessLabels | None, AuxLabels | None, list[str | None] | None, torch.Tensor | None]:
        """Collect numeric, auxiliary and text targets only on their existing supervision paths.

        host receives the host copy of the given flags.
        """
        texts, given = None, None
        if self.subtask_supervision is not None or self.subtask_decoder is not None:
            texts = [ex["subtask_text"] for ex in examples]
            given_values = [ex["subtask_given"] for ex in examples]
            if self.harness_cfg.inputs is not None and "subtask" not in self.harness_cfg.inputs:
                given_values = [False] * len(examples)
            if any(type(value) is not bool for value in given_values):
                raise ValueError(f"subtask_given must be bool for every sample, got {given_values!r}")
            given_host = torch.tensor(given_values, dtype=torch.bool)  # [B]
            given = to_device(given_host, self.device)
            if host is not None:
                host.given = given_host
            if self.subtask_decoder is not None:
                self.harness.validate_text_targets(texts, given_values)
        labels, aux_labels = None, None
        if self.harness is not None and not self.train_only_vlm:
            labels = self.harness.collate_labels(examples, self.device)
            aux_labels = self.harness.collate_aux_labels(examples, self.device)
        return labels, aux_labels, texts, given

    def _hidden_answers(self, flags: list) -> torch.Tensor | None:
        """bool [B] on the device of the rows whose answer the DiT must not read (processor subtask_hide_prob), None
        when no row carries the flag (every path then runs as before); a None flag (padding step) is False."""
        if all(flag is None for flag in flags):
            return None
        flags = [False if flag is None else flag for flag in flags]
        if any(type(flag) is not bool for flag in flags):
            raise ValueError(f"subtask_hidden must be bool for every sample, got {flags!r}")
        answer_cfg = self.config.framework.subtask_supervision.autoregressive
        reads = self.subtask_supervision is not None and answer_cfg.dit_reads_answer and self.mask_padding
        if any(flags) and not (reads and answer_cfg.given_placement == "answer"):
            raise ValueError(
                "subtask_hidden hides the answer from the DiT: it needs subtask_supervision 'autoregressive' with "
                "given_placement 'answer', dit_reads_answer true and context.mask_padding true"
            )
        return to_device(torch.tensor(flags, dtype=torch.bool), self.device)  # [B]

    def _hidden_rate(self, entries: list) -> dict[str, torch.Tensor]:
        """harness_subtask_hidden_rate: share of the annotated rows (window examples or sequence step entries) whose
        answer was hidden from the DiT, 0 without annotated rows; a detached diagnostic, not a loss."""
        annotated = [entry for entry in entries if entry is not None and entry.get("subtask_text") is not None]
        share = sum(entry.get("subtask_hidden") is True for entry in annotated) / len(annotated) if annotated else 0.0
        return {"harness_subtask_hidden_rate": torch.tensor(share, dtype=torch.float32, device=self.device)}

    def _encode_supervised(
        self,
        slow_obs: SlowObservation,
        labels: HarnessLabels | None,
        texts: list[str | None] | None,
        given: torch.Tensor | None,
        host: _HostTargets | None = None,
        hidden_rows: torch.Tensor | None = None,
    ) -> tuple[TaskContext | None, torch.Tensor | None, torch.Tensor | None]:
        """Encode one differentiable prefix and retain answer logits only for autoregressive supervision."""
        if self.subtask_supervision is not None:
            return self._encode_training(slow_obs, texts, labels, given, host, hidden_rows)
        if self.harness is None:
            return self._encode(slow_obs), None, None
        return self._encode(slow_obs, labels, texts, given), None, None

    def _text_losses(
        self,
        context: TaskContext | None,
        texts: list[str | None] | None,
        given: torch.Tensor | None,
        logits: SupervisedLogits | torch.Tensor | None,
        text_labels: torch.Tensor | None,
        host: _HostTargets | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute text supervision from original prediction states or the appended answer logits."""
        if self.subtask_decoder is not None:
            prefix = self.harness.subtask_prefix(context)  # [B, G, D_vlm or D_e]
            return self.subtask_decoder.loss(prefix, texts, given)
        if self.subtask_supervision is not None:
            if host is not None and host.text is not None:
                return self.subtask_supervision.loss(logits, text_labels, given, host.text, host.given)
            return self.subtask_supervision.loss(logits, text_labels, given)
        return {}

    def _action_loss(
        self, examples: list[dict], context: TaskContext, fast_tokens: FastTokens | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step flow-matching loss over fp32 targets and noise repetitions (memory off: step memory trains
        on sequence batches only).

        The returned count matches the loss normalization: the valid action entries of the entry mean. It is
        counted on the host, where the trainer reads it back for free.
        """
        # Step 1: keep normalized targets fp32 and preserve optional padded-action visibility.
        actions = self._to_tensor([ex["action"] for ex in examples])[:, -self.action_horizon :]  # [B, H, A]
        action_mask = None
        if "action_mask" in examples[0]:
            host_mask = torch.as_tensor(np.stack([ex["action_mask"] for ex in examples]), dtype=torch.float32).bool()
            action_mask = to_device(host_mask, self.device)  # [B, H, A]
            action_valid_count = host_mask.sum()
        else:
            action_valid_count = torch.tensor(actions.numel(), dtype=torch.long)
        k = self.repeated_diffusion_steps
        rows = {}  # runtime.source_metrics only (sinks the trainer sets): detached per-row sums, no random draw
        if self._row_count_sink is not None:
            full = torch.full((len(examples),), actions[0].numel(), dtype=torch.long)
            self._row_count_sink.append(host_mask.sum(dim=(1, 2)) if action_mask is not None else full)  # [B], host
        if self._row_error_sink is not None:
            rows["row_sums"] = self._row_error_sink

        # Step 2: repeat the batch for independent noise draws.
        with torch.autocast("cuda", dtype=torch.float32):  # the head runs in fp32, as in starVLA
            action_loss = self.action_model.loss(
                context.repeat_batch(k),
                actions.repeat(k, 1, 1),
                None if fast_tokens is None else fast_tokens.repeat_batch(k),
                None if action_mask is None else action_mask.repeat(k, 1, 1),
                plugins=self.dit_plugins,
                **rows,
            )
        return action_loss, action_valid_count

    def _demo_timestep(self) -> int:
        """Convert the demonstration flow time (memory.demo_time, or 1.0 when None) to the head's bucket."""
        demo_time = self.config.framework.memory.demo_time
        if demo_time is None:
            demo_time = DEFAULT_DEMO_TIME
        return int(demo_time * self.action_model.num_timestep_buckets)

    # ------------------------------------------------------------------
    # Training with step memory: sequence batches
    # ------------------------------------------------------------------

    def forward_sequence(self, batch: dict, memory_state: dict | None = None) -> dict[str, torch.Tensor]:
        """Public sequence-training entry, see _forward_sequence; wrapped models call forward(batch) instead.

        memory_state (memory.carry) may come as this argument or as the batch key "memory_state"; a wrapped
        model only sees the batch, so the trainer uses the key.
        """
        if getattr(self.action_model, "warm_prior_mode", "off") != "off":
            raise NotImplementedError("WarmPrior-Preview currently supports window training, not sequence batches")
        if self.probe_heads is not None:
            raise ValueError("framework.probe_heads trains on window batches; sequence batches are not supported")
        if self.train_only_vlm and self.memory is not None:
            raise ValueError("trainer.train_only=vlm sequence training requires memory.enabled=False")
        if self.fast_supervision is not None or self.train_only_vlm:
            cache_mode, _ = self._vlm_cache_decision()
            if cache_mode is not None:
                raise ValueError(
                    "FAST or trainer.train_only=vlm sequence training requires a trainable Qwen; "
                    "frozen-VLM caching must be inactive"
                )
        if memory_state is not None:
            if "memory_state" in batch:
                raise ValueError("pass memory_state either as the argument or as the batch key, not both")
            batch = {**batch, "memory_state": memory_state}
        return self._forward_sequence(batch)

    def _forward_sequence(self, batch: dict) -> dict[str, torch.Tensor]:
        """Run B episode segments of T control steps in time order, carrying step-memory states (contract v1 §5).

        At step t, rows with t == 0 or reset start from W0; the slow branch encodes every row, demonstration steps
        included (their registers carry the vision-language context); execution rows draw their own flow time and
        noise; demonstration rows run clean at memory.demo_time and enter no loss; the step's writes are committed.
        Gradients pass through the states into earlier writes. With gradients enabled, memory.recompute selects
        none, step (checkpoint every step) or sqrt (checkpoint segments of ceil(sqrt T) checkpointed steps).
        Each noise repetition is an independent memory row. With a frozen VLM and framework.vlm_cache=auto the
        slow branch of all steps runs first in batched no-grad calls (_cache_slow_branch); the step loop and its
        recomputation then read the cached states instead of running the VLM, with the same per-step inputs.

        With memory.enabled=False (the no-memory control) every step is the plain single-step forward: the same
        encodings, flow times, noise draws, clean demonstration rows and loss, without registers, memory reads,
        writes or resets; memory.recompute still applies. The loss then equals single-step training on the valid
        execution steps, merged by their action_valid_count.

        Args:
            batch: Sequence batch (sequence data contract, version A):
                images: {camera: uint8 [B, T, 3, H, W]}, cameras in view order;
                image_valid (optional): {camera: bool [B, T]}, False where a row has no real frame of the camera;
                image_hw (optional): {camera: int64 [B, 2]}, each row's frame size before bottom/right zero padding;
                instruction: B lists of T strings;
                state: optional float32 [B, T, D_s] normalized, with state_valid bool [B, T]; required in state
                    modes B and C; the prompt snapshot in modes A and B, a one-sample fast window in B and C;
                actions: float32 [B, T, H, A] normalized; action_mask: bool [B, T, H, A];
                kind: int64 [B, T], 0 exec or 1 demo; pos: int64 [B, T] step positions;
                valid: bool [B, T], False on padded steps; reset: bool [B, T], True at segment starts;
                extras: passed through by the data side, unused here;
                memory_state (optional, memory.carry only): the detached end state {str(block): {name: [k*B, ...]}}
                    of each row's previous segment (version B, slot carry). Rows then start from it instead of W0,
                    reset[:, 0] is taken as given (False continues the episode), and a reset row at any step
                    still restarts from W0, so W0 only gets gradients through reset rows. Without it every row
                    starts at W0 and reset[:, 0] is forced True, as in version A.
                harness (Harness v1; required with harness.mode 'steerable' or autoregressive subtasks): B
                    lists of T entries {subtask_text, subtask_given, harness[, harness_delta][, subtask_hidden]}, None
                    on padding steps, from AlphaVLAHarnessProcessor.prepare_sequence. Step t of a row is then the
                    window sample of its frame: its Harness package in the prompt (fixed slots), its subtask
                    teacher-forced in the answer (_encode_training), the DiT reading through the answer with
                    dit_reads_answer unless the step is hidden, version B's harness_delta in the time condition.
                    Memory reads the same per-step context as before.

        Returns:
            action_loss: mean squared velocity error over the valid action entries of valid execution steps and
                all noise repetitions (with framework.fork_weight, each row's fork step counts weight times in the
                sum, not in the count); total_loss: sum of the *_loss terms; action_valid_count: long scalar count of
                those entries before repetitions; metrics (training telemetry steps only): detached statistics.
                With a memory.aux rule also aux_loss (unweighted; total_loss adds memory.aux.weight * aux_loss)
                and the rule's aux/* statistics in metrics. With memory.carry also memory_state, the committed state
                after the last step (padded steps keep a row's state), still attached to the graph: the trainer pops
                and detaches it, like metrics, before the loss terms.
                With harness entries and autoregressive subtasks also subtask_text_loss (loss_weight times the mean
                cross entropy over every supervised answer token of every step and row; given rows carry none with
                given_ce False) and its given / absent CE and accuracy diagnostics, as the window path names them.
                With harness entries also detached slot shares of the batch's real steps (_harness_rates):
                harness_goal_image_rate, harness_pose_3d_rate, harness_point_2d_rate, harness_subtask_given_rate,
                and harness_subtask_hidden_rate when the entries carry subtask_hidden.
                FAST adds fast_loss and its row/token/dropped counts and accuracy, reduced over all valid execution
                chunks or tokens of the batch. With train_only=vlm, no action_loss or action-head call is made;
                action_valid_count counts (row, step) pairs with positive-weight text or FAST targets instead.
        """
        batch = dict(batch)
        carried = batch.pop("memory_state", None)
        harness_rows = batch.pop("harness", None)
        if carried is not None and not (self.memory is not None and self.memory_cfg.carry):
            raise ValueError("memory_state in a sequence batch needs memory.enabled=True and memory.carry=True")
        answers = self._sequence_harness(harness_rows)
        text = self.subtask_supervision is not None
        steps, kind, valid, action_mask = self._sequence_inputs(
            batch, carried=carried is not None, harness=harness_rows if answers else None
        )
        if self.memory is not None:  # once for all steps; the steps' begin_step then checks shapes and dtypes only
            check_step_kinds(kind, "kind")
        fork_weights = self._fork_weights(batch, kind, valid, carried is not None)  # [B, T] or None
        batch_size, k = kind.shape[0], self.repeated_diffusion_steps
        cache_mode, _ = self._vlm_cache_decision()
        if cache_mode is not None:
            # Frozen VLM (framework.vlm_cache): batched no-grad encoding now; steps and recomputation read slices.
            steps = self._cache_slow_branch(steps, cache_mode)
        record = (
            self.memory is not None
            and self.training
            and self._sequence_calls % self.memory_cfg.telemetry.every_steps == 0
        )
        if self.training:
            self._sequence_calls += 1
            self._log_tf32()
        recompute = self.memory_cfg.recompute if torch.is_grad_enabled() else "none"
        aux = self.memory is not None and self.memory.aux is not None

        # Step 1: every row starts its segment at W0, or at its carried state; the steps thread the memory state in
        # time order. Order with a carried state: reset, load it (checks blocks, shapes and rows), begin_aux_sequence.
        final = None
        if self.memory is None:
            # Counts are detached diagnostics outside the fixed loss vector, like memory telemetry. Read their
            # sum before backward; checkpoint recomputation may append diagnostics again but cannot change it.
            target_counts = [] if self.train_only_vlm else None
            error, _ = self._run_sequence(steps, recompute, target_counts, weights=fork_weights)
        else:
            self.memory.reset(k * batch_size)
            if carried is not None:
                self.memory.load_memory_state(carried)
                rows = {value.shape[0] for state in carried.values() for value in state.values()}
                if rows != {k * batch_size}:
                    raise ValueError(f"memory_state must hold {k * batch_size} rows (k * B), got {sorted(rows)}")
            self.memory.set_telemetry(record)
            if aux:  # the memory.aux rule observes this forward (and its recomputation in backward)
                self.memory.begin_aux_sequence(self._aux_sequence(batch, k, record, carried=carried is not None))
            statistics = [] if record else None
            try:
                error, final = self._run_sequence(steps, recompute, statistics, carried, weights=fork_weights)
            finally:
                self.memory.set_telemetry(False)

        # Step 2: entry mean over the valid execution steps; the count weights this batch in the trainer.
        answer_sums = error[1 : self._sequence_text_end]
        fast_sums = error[self._sequence_text_end : self._sequence_fast_end]
        error = error[0]
        supervised = valid & (kind == EXEC)  # [B, T]
        if self.train_only_vlm:
            count = torch.stack([item["action_valid_count"] for item in target_counts]).sum()
            losses = {"action_valid_count": count}
        else:
            count = (action_mask & supervised[..., None, None]).sum()
            losses = {"action_loss": error / (k * count).clamp_min(1), "action_valid_count": count}
            if self._row_count_sink is not None:  # runtime.source_metrics: the same entries per row, [B]
                self._row_count_sink.append((action_mask & supervised[..., None, None]).sum(dim=(1, 2, 3)))
        if text:  # one token mean over the whole batch, as loss() over one window batch
            losses.update(self.subtask_supervision.loss_from_sums(answer_sums))
        if self.fast_supervision is not None:
            losses.update(self.fast_supervision.loss_from_sums(fast_sums))
        if answers:  # which slots the batch really carried, for metrics.jsonl (not losses)
            losses.update(self._harness_rates(harness_rows))
        losses["total_loss"] = sum(value for name, value in losses.items() if name.endswith("_loss"))
        if self.train_only_vlm and not losses["total_loss"].requires_grad:
            losses["total_loss"] = losses["total_loss"] + error  # zero connected to every step's Qwen output
        aux_metrics = {}
        if aux:
            # Step 3: total_loss += weight * aux_loss; aux_loss itself is reported unweighted.
            aux_loss, aux_metrics = self.memory.collect_aux()
            if aux_loss is None:
                aux_loss = losses["action_loss"].new_zeros(())
            losses["total_loss"] = losses["total_loss"] + float(self.memory_cfg.aux.weight) * aux_loss
            losses["aux_loss"] = aux_loss
        if record:
            losses["metrics"] = {**self._sequence_metrics(statistics), **aux_metrics}
            if fork_weights is not None:  # (row, step) pairs weighted in this batch
                losses["metrics"]["fork_weight/steps"] = (fork_weights != 1.0).sum().float()
        if self.memory is not None and self.memory_cfg.carry:
            losses["memory_state"] = final
        return losses

    def _aux_sequence(self, batch: dict, k: int, record: bool, carried: bool = False) -> AuxSequence:
        """The [k*B, T] step table the memory.aux rule sees: rows tiled as StepInfo.repeat, reset[:, 0] True unless
        the rows carry a state (then reset as given)."""
        device = self.device
        reset = torch.as_tensor(batch["reset"], device=device).clone()
        if not carried:
            reset[:, 0] = True
        return AuxSequence(
            kind=torch.as_tensor(batch["kind"], device=device).long().repeat(k, 1),
            pos=torch.as_tensor(batch["pos"], device=device).long().repeat(k, 1),
            valid=torch.as_tensor(batch["valid"], device=device).repeat(k, 1),
            reset=reset.repeat(k, 1),
            record=record,
            training=self.training,
            extras=batch.get("extras") or None,
        )

    def _fork_weights(self, batch: dict, kind: torch.Tensor, valid: torch.Tensor, carried: bool) -> torch.Tensor | None:
        """Action-loss factors [B, T] of framework.fork_weight, or None at weight 1.

        A row's fork step (memory/fork_table.fork_steps, shared with the order head) gets the weight when it is an
        execution step, every other step 1. Rows without demonstration steps (JAX weighs no demonstration-free
        sample), without a scene in the fork table, or whose fork step falls outside the sequence keep 1 everywhere.
        """
        if self.fork_table is None:
            return None
        if carried:
            raise ValueError("framework.fork_weight needs whole episodes per row, not memory.carry segments")
        extras = batch.get("extras") or {}
        if self.fork_scene_key not in extras:
            raise ValueError(
                f"framework.fork_weight needs batch extras {self.fork_scene_key!r} per row "
                f"(read.sequence.extras of the recipe), got {sorted(extras)}"
            )
        scenes = list(extras[self.fork_scene_key])
        batch_size, steps = kind.shape
        if len(scenes) != batch_size:
            raise ValueError(f"extras {self.fork_scene_key!r} hold {len(scenes)} rows, the batch {batch_size}")
        index, leading = fork_steps(kind, valid, scenes, self.fork_table, "framework.fork_weight")
        rows = torch.nonzero((index >= 0) & (leading > 0)).flatten()
        steps_at = index[rows]
        execution = (kind == EXEC).cpu()[rows, steps_at]
        weights = torch.ones(batch_size, steps, dtype=torch.float32)
        weights[rows[execution], steps_at[execution]] = self.fork_weight
        return weights.to(kind.device)

    def _check_plain_sequence(self) -> None:
        """Memory-off sequence training takes the step-memory recipe: no ICL, no Harness, embedding text mode."""
        if self.icl_cfg.enabled:
            raise ValueError("sequence batches require icl.enabled=False")
        if self.harness_cfg.mode is not None:
            raise ValueError(f"sequence batches require harness.mode=None, got {self.harness_cfg.mode!r}")
        if self.subtask_supervision is not None or self.subtask_decoder is not None:
            raise ValueError("sequence batches require subtask_supervision.mode='embedding'")

    def _sequence_harness(self, rows) -> bool:
        """Whether a sequence batch takes the Harness v1 route: it carries per-step harness entries.

        Without entries a memory-off model keeps the plain checks, and a model with Harness or text supervision is
        refused instead of training without them. With entries: no ICL, Harness None or 'steerable' (prompt only),
        subtask_supervision 'embedding' or 'autoregressive'.
        """
        if rows is None:
            if self.memory is None:
                self._check_plain_sequence()
            elif self.harness is not None or self.subtask_supervision is not None or self.subtask_decoder is not None:
                raise ValueError(
                    "this model has Harness or subtask supervision: its sequence batches need the per-step harness "
                    "entries of AlphaVLAHarnessProcessor (preprocessing version alphavla-harness-v1)"
                )
            return False
        if self.icl_cfg.enabled:
            raise ValueError("sequence batches require icl.enabled=False")
        if self.harness_cfg.mode not in (None, "steerable") or self.subtask_decoder is not None:
            raise ValueError(
                "Harness sequence batches need harness.mode None or 'steerable' and subtask_supervision "
                f"'embedding' or 'autoregressive', got {self.harness_cfg.mode!r}, "
                f"{self.config.framework.subtask_supervision.mode!r}"
            )
        return True

    def _run_sequence(
        self,
        steps: list[tuple],
        recompute: str,
        statistics: list | None,
        state: dict | None = None,
        weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict | None]:
        """Sum the steps' squared errors from state (None: W0 on every row), recomputing steps or sqrt-sized segments
        in backward when selected; also return the final memory_state() (None without memory). weights [B, T]
        (framework.fork_weight) scale each row's error per step; None leaves every step at 1. The flow-time draws
        of all steps are made first (_sequence_flow_draws) and passed to each step, so recomputation reuses them."""
        rows = [None] * len(steps) if weights is None else list(weights.unbind(dim=1))  # per step: [B] or None
        flow = self._sequence_flow_draws(steps)  # [T, k*B] or None
        draws = [None] * len(steps) if flow is None else list(flow.unbind(dim=0))  # per step: [k*B] or None
        chunk = self.sequence_step_chunk if self.training else 1  # runtime.sequence_step_chunk: training only
        if chunk > 1:
            if recompute == "sqrt":
                raise NotImplementedError("runtime.sequence_step_chunk > 1 needs memory.recompute none or step")
            return self._sequence_chunks(state, steps, recompute == "step", statistics, rows, draws, chunk)
        if recompute == "sqrt":
            size = math.ceil(math.sqrt(len(steps)))
            total = None
            for start in range(0, len(steps), size):
                error, state = checkpoint(
                    self._sequence_segment,
                    state,
                    steps[start : start + size],
                    True,
                    statistics,
                    rows[start : start + size],
                    draws[start : start + size],
                    use_reentrant=False,
                )
                total = error if total is None else total + error
            return total, state
        return self._sequence_segment(state, steps, recompute == "step", statistics, rows, draws)

    def _sequence_flow_draws(self, steps: list[tuple]) -> torch.Tensor | None:
        """Beta draws u [T, k*B] of every control step's flow times on the model device, or None to draw per step.

        Drawn per step, sequence_step_error samples u on the CPU generator and copies it to the GPU: one host
        synchronization per step, and again per recomputed step. Here the same T draws of k*B rows are made in step
        order and copied once. On a GPU this leaves every random stream as it was: the CPU generator serves only these
        draws (step noise and dropout use the device generator, the aux rules a private one), and a recomputed step
        redrew the same u from the CPU state checkpoint restored. On a CPU model noise and dropout share the CPU
        generator, so drawing ahead would reorder its stream: None keeps the per-step draws. VLM-only steps
        (trainer.train_only=vlm) return before the action head and draw nothing: None.
        """
        if self.train_only_vlm or not steps or steps[0][2].device.type == "cpu":
            return None
        return self._draw_sequence_flow(steps)

    def _draw_sequence_flow(self, steps: list[tuple]) -> torch.Tensor:
        """u [T, k*B] in the steps' action device and dtype: per step one CPU draw of k*B rows, in step order."""
        actions = steps[0][2]  # [B, H, A], each step's rows tiled k times in sequence_step_error
        rows = self.repeated_diffusion_steps * actions.shape[0]
        draws = torch.stack([self.action_model.draw_flow_u(rows) for _ in steps])  # [T, k*B] on the CPU
        return draws.to(actions.device, dtype=actions.dtype)

    def _sequence_segment(
        self,
        state: dict | None,
        steps: list[tuple],
        checkpoint_steps: bool,
        statistics: list | None,
        weights: list | None = None,
        draws: list | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """Run consecutive steps from an explicit state; returns their summed error and the final state. draws holds
        each step's flow-time draws [k*B] (or None entries) from _sequence_flow_draws."""
        total = None
        for t, step in enumerate(steps):
            weight = None if weights is None else weights[t]
            flow_u = None if draws is None else draws[t]
            if checkpoint_steps:
                # flow_u by keyword: checkpoint saves its positional tensors for backward, and inside a sqrt segment
                # that save is the segment checkpoint's, whose unpacking would recompute the whole segment.
                error, state = checkpoint(
                    self._sequence_step, state, step, statistics, weight, flow_u=flow_u, use_reentrant=False
                )
            else:
                error, state = self._sequence_step(state, step, statistics, weight, flow_u)
            total = error if total is None else total + error
        return total, state

    def _sequence_step(
        self,
        state: dict | None,
        step: tuple,
        statistics: list | None,
        row_weight: torch.Tensor | None = None,
        flow_u: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """One control step as a function of (state, inputs), so backward can recompute it.

        Args:
            state: memory_state() of the previous step, or None for W0 on every row (always None without memory).
            step: (SlowObservation or _CachedStep (framework.vlm_cache), FastObservation, actions [B, H, A],
                action_mask [B, H, A], StepInfo), plus a _StepAnswer for Harness v1 sequences.
            statistics: List receiving memory telemetry or VLM-only target counts, else None.
            row_weight: Optional [B] factors of each row's squared error (framework.fork_weight).
            flow_u: Optional [k*B] flow-time draws of the step (_sequence_flow_draws); None draws them in the head.

        Returns:
            Fixed fp32 vector [error, optional TOKEN_SUMS, optional FAST_SUMS] and the committed memory_state(),
            None without memory. VLM-only steps use a differentiable zero in the error position.
        """
        slow_obs, fast_obs, actions, action_mask, info, *rest = step
        answer = rest[0] if rest else None  # _StepAnswer of Harness v1 sequences
        text = self.subtask_supervision is not None
        expected = info.valid & (info.kind == EXEC)  # [B], before noise repetitions
        k = self.repeated_diffusion_steps
        if self.memory is not None:
            self.memory.load_memory_state(state)
        sums, fast_sums = None, None
        logits, labels, fast_labels = None, None, None
        if isinstance(slow_obs, _CachedStep):
            # [B, L, D_e] per block, no VLM call; hidden answers are masked here, after the cache
            context = self._cached_context(slow_obs, None if answer is None else answer.hidden)
            sums = slow_obs.text
        elif self.fast_supervision is not None:
            context, logits, labels, fast_labels, fast_prefix_count = self._encode_step_fast(
                slow_obs, answer, actions, action_mask, expected
            )
            if text:
                labels = labels.masked_fill(~expected[:, None], -100)
                sums = self.subtask_supervision.token_sums(logits, labels, answer.given)
            fast_sums = self.fast_supervision.token_sums(logits, fast_labels, expected, fast_prefix_count)
        elif text:  # the window path's one causal pass: prompt + teacher-forced answer
            context, logits, labels = self._encode_training(
                slow_obs, answer.texts, None, answer.given, hidden_rows=answer.hidden
            )
            # Demonstrations remain context for later execution, but have no direct target loss.
            labels = labels.masked_fill(~expected[:, None], -100)
            sums = self.subtask_supervision.token_sums(logits, labels, answer.given)
        else:
            context = self._encode(slow_obs)  # [B, L, D_e] per block
        if self.train_only_vlm:
            supervised = torch.zeros_like(expected)
            if text and self.subtask_supervision.cfg.loss_weight > 0:
                supervised |= labels.ne(-100).any(1)
            if fast_labels is not None and self.fast_supervision.cfg.loss_weight > 0:
                supervised |= fast_labels.ne(-100).any(1)
            if statistics is not None:
                statistics.append({"action_valid_count": supervised.sum()})
            error = zero_loss(logits)
            return self._sequence_step_sums(error, sums, fast_sums), None
        # Version B's pose and the frame flag; unchanged without either. Rows without Harness entries read the null pose.
        deltas = answer.deltas if answer is not None else [None] * actions.shape[0]
        context = self._with_pose_condition(context, deltas)
        fast_tokens = self._encode_fast(fast_obs)
        info = info.repeat(k)
        if self.memory is not None:
            self.memory.begin_step(info, check_values=False)  # _forward_sequence checked the kinds of all steps
        try:
            with torch.autocast("cuda", dtype=torch.float32):  # the head runs in fp32, as in starVLA
                error = self.action_model.sequence_step_error(
                    context.repeat_batch(k),
                    actions.repeat(k, 1, 1),
                    action_mask.repeat(k, 1, 1),
                    info.valid & (info.kind == EXEC),
                    info.kind == DEMO,
                    self._demo_timestep(),
                    None if fast_tokens is None else fast_tokens.repeat_batch(k),
                    self.memory,
                    self.dit_plugins,
                    None if row_weight is None else row_weight.repeat(k),
                    flow_u=flow_u,
                    dim_mask=info.action_dims,
                    row_sums=self._row_error_sink,
                )
        except BaseException:
            if self.memory is not None:
                self.memory.end_step(commit=False)
            raise
        error = self._sequence_step_sums(error, sums, fast_sums)
        if self.memory is None:
            return error, None
        self.memory.end_step(commit=True)
        telemetry = self.memory.telemetry()
        if statistics is not None and telemetry:
            statistics.append(telemetry)
        return error, self.memory.memory_state()

    def _sequence_chunks(
        self,
        state: dict | None,
        steps: list[tuple],
        checkpoint_groups: bool,
        statistics: list | None,
        weights: list,
        draws: list,
        chunk: int,
    ) -> tuple[torch.Tensor, dict]:
        """_sequence_segment with runtime.sequence_step_chunk: steps in groups of `chunk` (the last may be shorter),
        one _sequence_chunk call each (a group of one step is _sequence_step), checkpointed per group under
        memory.recompute step; the groups thread memory_state() as the steps do."""
        total = None
        for start in range(0, len(steps), chunk):
            group = steps[start : start + chunk]
            group_weights, group_draws = weights[start : start + chunk], draws[start : start + chunk]
            if len(group) == 1 and not self.sequence_skip_padding:  # a last group of one step: the step itself
                if checkpoint_groups:
                    error, state = checkpoint(
                        self._sequence_step,
                        state,
                        group[0],
                        statistics,
                        group_weights[0],
                        flow_u=group_draws[0],
                        use_reentrant=False,
                    )
                else:
                    error, state = self._sequence_step(state, group[0], statistics, group_weights[0], group_draws[0])
            elif checkpoint_groups:  # the group's tensors sit inside lists, which checkpoint does not save
                error, state = checkpoint(
                    self._sequence_chunk, state, group, statistics, group_weights, group_draws, use_reentrant=False
                )
            else:
                error, state = self._sequence_chunk(state, group, statistics, group_weights, group_draws)
            total = error if total is None else total + error
        return total, state

    def _sequence_chunk(
        self, state: dict | None, group: list[tuple], statistics: list | None, weights: list, draws: list
    ) -> tuple[torch.Tensor, dict]:
        """C >= 2 consecutive control steps in one action-head call (runtime.sequence_step_chunk), as a function of
        (state, inputs) so backward can recompute the group.

        Each step builds what _sequence_step builds before the head (context from the frozen-VLM cache or the plain
        encoder, pose condition, fast tokens, StepInfo repeated k times) and draws its noise and flow times in the
        same order (sequence_step_draws); then the C steps' rows are joined step-major (C*k*B rows, contexts padded to
        the longest, join_contexts) and StepMemory.begin_steps runs them in one packed call. Returns the group's
        summed [error, optional TOKEN_SUMS] vector and the committed memory_state() after its last step.

        Args:
            state: memory_state() before the group, or None for W0 on every row.
            group: The steps' tuples (see _sequence_step).
            statistics: List receiving memory telemetry (one entry per step, as _sequence_step), or None.
            weights: Per step optional [B] row factors (framework.fork_weight).
            draws: Per step optional [k*B] flow-time draws (_sequence_flow_draws).
        """
        sink = getattr(self, "_row_error_sink", None)  # runtime.source_metrics in training; the age probe runs chunk 1
        call_rows = [] if sink is not None else None
        text = self.subtask_supervision is not None
        k = self.repeated_diffusion_steps
        self.memory.load_memory_state(state)
        parts = {name: [] for name in ("context", "fast", "info", "actions", "mask", "weight", "noise", "tau")}
        sums, spare = None, None
        for (slow_obs, fast_obs, actions, action_mask, info, *rest), weight, flow_u in zip(
            group, weights, draws, strict=True
        ):
            answer = rest[0] if rest else None  # _StepAnswer of Harness v1 sequences
            rows = slow_obs.kept if isinstance(slow_obs, _CachedStep) else None  # sequence_skip_padding's cache
            if rows is not None and answer is not None:
                answer = _answer_rows(answer, rows)
            if isinstance(slow_obs, _CachedStep):
                context = None
                if rows != ():  # a step without valid rows contributes no row to the call
                    context = self._cached_context(slow_obs, None if answer is None else answer.hidden)
                else:
                    spare = slow_obs  # a fully padded group reads one row of it
                if slow_obs.text is not None:
                    sums = slow_obs.text if sums is None else sums + slow_obs.text
            elif text:
                raise NotImplementedError(
                    "runtime.sequence_step_chunk > 1 with subtask supervision needs the frozen-VLM cache "
                    "(framework.vlm_cache auto with a frozen VLM)"
                )
            else:
                context = self._encode(slow_obs)  # [B, L, D_e] per block
            if context is not None:
                deltas = answer.deltas if answer is not None else [None] * context.attention_mask.shape[0]
                context = self._with_pose_condition(context, deltas)
                parts["context"].append(context.repeat_batch(k))  # [k*B] rows, or k*valid with the reduced cache
            fast_tokens = self._encode_fast(fast_obs)
            info = info.repeat(k)
            repeated = actions.repeat(k, 1, 1)  # [k*B, H, A]
            noise, tau = self.action_model.sequence_step_draws(repeated, flow_u)
            parts["fast"].append(None if fast_tokens is None else fast_tokens.repeat_batch(k))
            parts["info"].append(info)
            parts["actions"].append(repeated)
            parts["mask"].append(action_mask.repeat(k, 1, 1))
            parts["weight"].append(weight)
            parts["noise"].append(noise)
            parts["tau"].append(tau)
        joined = StepInfo.cat(parts["info"])  # [C*k*B] rows, step-major
        if all(weight is None for weight in parts["weight"]):
            row_weight = None
        else:
            row_weight = torch.cat([weight.repeat(k) for weight in parts["weight"]])  # [C*k*B]
        keep = None
        if self.sequence_skip_padding:  # runtime.sequence_skip_padding: only valid rows enter the head
            keep = joined.valid.nonzero().flatten()  # [N], one host read per group
            if not keep.numel():  # every row padded: one padded row keeps the head call (and FSDP's) in step
                keep = keep.new_zeros(1)

        def rows(value):
            """value [C*k*B, ...] -> the call's rows."""
            return value if keep is None or value is None else value[keep]

        reduced = isinstance(group[0][0], _CachedStep) and group[0][0].kept is not None  # cache of valid cells only
        if reduced and not parts["context"]:  # a fully padded group: one row of a neighbour for its padded row
            context = select_context_rows(self._cached_context(spare), keep.new_zeros(1))
            context = self._with_pose_condition(context, [None])
        else:
            context = join_contexts(parts["context"])  # with the reduced cache: the kept rows already, in order
        parts["context"].clear()  # the joined copy is the only one kept through the call
        fast_tokens = join_fast_tokens(parts["fast"])
        if keep is not None:
            fast_tokens = select_fast_rows(fast_tokens, keep)
            if not reduced:
                context = select_context_rows(context, keep)
        self.memory.begin_steps(parts["info"], check_values=False, keep=keep)  # kinds checked by _forward_sequence
        try:
            with torch.autocast("cuda", dtype=torch.float32):  # the head runs in fp32, as in starVLA
                error = self.action_model.sequence_step_error(
                    context,
                    rows(torch.cat(parts["actions"])),
                    rows(torch.cat(parts["mask"])),
                    rows(joined.valid & (joined.kind == EXEC)),
                    rows(joined.kind == DEMO),
                    self._demo_timestep(),
                    fast_tokens,
                    self.memory,
                    self.dit_plugins,
                    rows(row_weight),
                    dim_mask=rows(joined.action_dims),
                    draws=(rows(torch.cat(parts["noise"])), rows(torch.cat(parts["tau"]))),
                    row_sums=call_rows,
                )
        except BaseException:
            self.memory.end_step(commit=False)
            raise
        if sink is not None:  # the call's rows back to [C, k*B] in step order (left-out padded rows add 0)
            per_row = call_rows[0]  # [N] detached, the rows of the call
            if keep is not None:
                per_row = per_row.new_zeros(joined.valid.shape[0]).index_copy(0, keep, per_row)  # [C*k*B]
            sink.extend(per_row.view(len(group), -1).unbind(0))  # C entries of [k*B], as _sequence_step's
        error = self._sequence_step_sums(error, sums, None)
        self.memory.end_step(commit=True)
        if statistics is not None:
            statistics.extend(telemetry for telemetry in self.memory.chunk_telemetry() if telemetry)
        return error, self.memory.memory_state()

    def _sequence_step_sums(
        self, error: torch.Tensor, text: torch.Tensor | None, fast: torch.Tensor | None
    ) -> torch.Tensor:
        """Pack the construction-time layout, filling absent cached answer sums with fp32 zeros."""
        parts = [error.reshape(1)]
        if self.subtask_supervision is not None:
            parts.append(error.new_zeros(self.subtask_supervision.TOKEN_SUMS) if text is None else text.to(error.dtype))
        if self.fast_supervision is not None:
            parts.append(fast.to(error.dtype))
        return torch.cat(parts)  # [1 + optional TOKEN_SUMS + optional FAST_SUMS]

    def _encode_step_fast(
        self,
        slow_obs: SlowObservation,
        answer: _StepAnswer | None,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        expected: torch.Tensor,
    ) -> tuple[TaskContext | None, SupervisedLogits, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Use the list path's packing and DiT boundary for actions [B, H, A] of one control step."""
        examples = [
            {"action": actions[row], "action_mask": action_mask[row] & expected[row]} for row in range(actions.shape[0])
        ]
        texts, given, hidden = (None, None, None) if answer is None else (answer.texts, answer.given, answer.hidden)
        return self._encode_fast_supervised(slow_obs, None, texts, given, examples, hidden_rows=hidden)

    def _sequence_inputs(
        self, batch: dict, carried: bool = False, harness: list | None = None
    ) -> tuple[list[tuple], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Validate a sequence batch and split it into per-step model inputs on the model device.

        Args:
            batch: Sequence batch, see _forward_sequence.
            carried: The rows continue a carried memory state, so reset[:, 0] is kept as given instead of forced True.
            harness: The batch's per-step Harness entries (B lists of T), or None.

        Returns:
            Per step: (SlowObservation, FastObservation, actions [B, H, A], action_mask [B, H, A], StepInfo), plus a
            _StepAnswer with harness entries (the SlowObservation then carries the step's Harness packages); then
            kind [B, T], valid [B, T] and action_mask [B, T, H, A].
        """
        required = {"images", "instruction", "actions", "action_mask", "kind", "pos", "valid", "reset"}
        missing = sorted(required - set(batch))
        if missing:
            raise ValueError(f"sequence batch is missing {missing}")
        device = self.device
        kind = torch.as_tensor(batch["kind"], device=device)
        if kind.ndim != 2 or kind.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"kind must be an integer [B, T] tensor, got {tuple(kind.shape)} {kind.dtype}")
        kind = kind.long()
        batch_size, steps = kind.shape
        horizon, action_dim = self.action_horizon, self.action_model.action_dim
        pos = torch.as_tensor(batch["pos"], device=device)
        valid = torch.as_tensor(batch["valid"], device=device)
        reset = torch.as_tensor(batch["reset"], device=device).clone()
        actions = torch.as_tensor(batch["actions"], device=device, dtype=torch.float32)
        action_mask = torch.as_tensor(batch["action_mask"], device=device)
        for name, value, shape, dtypes in (
            ("pos", pos, (batch_size, steps), (torch.int32, torch.int64)),
            ("valid", valid, (batch_size, steps), (torch.bool,)),
            ("reset", reset, (batch_size, steps), (torch.bool,)),
            ("action_mask", action_mask, (batch_size, steps, horizon, action_dim), (torch.bool,)),
        ):
            if tuple(value.shape) != shape or value.dtype not in dtypes:
                raise ValueError(f"{name} must be {dtypes[0]} {list(shape)}, got {value.dtype} {list(value.shape)}")
        if tuple(actions.shape) != (batch_size, steps, horizon, action_dim):
            raise ValueError(f"actions must be [{batch_size}, {steps}, {horizon}, {action_dim}], got {actions.shape}")
        instructions = batch["instruction"]
        if len(instructions) != batch_size or any(len(row) != steps for row in instructions):
            raise ValueError(f"instruction must be {batch_size} lists of {steps} strings")
        images = batch["images"]
        if not images or any(
            frames.dtype != torch.uint8 or frames.ndim != 5 or tuple(frames.shape[:3]) != (batch_size, steps, 3)
            for frames in images.values()
        ):
            raise ValueError(f"images must map cameras to uint8 [{batch_size}, {steps}, 3, H, W]")
        # Optional mixed-source layout (DataLoader 80D sequences): image_valid {camera: bool [B, T]} drops a view a
        # row lacks at that step, image_hw {camera: int64 [B, 2]} crops each row's frame back to its own size (frames
        # are zero padded at the bottom and right to the batch's largest). Without them every camera is a real,
        # unpadded view of every row, as before.
        image_valid, image_hw = batch.get("image_valid"), batch.get("image_hw")
        if image_valid is not None and (
            set(image_valid) != set(images)
            or any(
                tuple(flags.shape) != (batch_size, steps) or flags.dtype != torch.bool for flags in image_valid.values()
            )
        ):
            raise ValueError(f"image_valid must map the image cameras to bool [{batch_size}, {steps}]")
        if image_hw is not None and (
            set(image_hw) != set(images) or any(tuple(sizes.shape) != (batch_size, 2) for sizes in image_hw.values())
        ):
            raise ValueError(f"image_hw must map the image cameras to int [{batch_size}, 2]")
        write_valid = batch.get("write_valid")  # Unreadable steps write nothing
        if write_valid is not None:
            write_valid = torch.as_tensor(write_valid, device=device)
            if tuple(write_valid.shape) != (batch_size, steps) or write_valid.dtype != torch.bool:
                raise ValueError(f"write_valid must be bool [{batch_size}, {steps}]")
        if image_valid is not None:  # read per row and step below: one host copy, not one sync per element
            image_valid = {camera: flags.cpu() for camera, flags in image_valid.items()}
        if image_hw is not None:
            image_hw = {camera: sizes.cpu() for camera, sizes in image_hw.items()}
        state, state_valid = batch.get("state"), batch.get("state_valid")
        if state is None and self.state_mode in ("B", "C"):
            raise ValueError(f"state.mode={self.state_mode!r} requires state and state_valid in sequence batches")
        if state is not None:
            state = torch.as_tensor(state, device=device, dtype=torch.float32)
            state_valid = torch.as_tensor(state_valid, device=device)
            if state.ndim != 3 or tuple(state.shape[:2]) != (batch_size, steps) or state_valid.shape != kind.shape:
                raise ValueError(f"state must be [{batch_size}, {steps}, D_s] with state_valid [{batch_size}, {steps}]")
        if harness is not None and (len(harness) != batch_size or any(len(row) != steps for row in harness)):
            raise ValueError(f"harness must be {batch_size} lists of {steps} step entries")
        geometry = self._sequence_geometry(batch.get("camera_geometry"), images, batch_size, steps)
        if not carried:
            reset[:, 0] = True  # every segment starts an episode (version A); a carried row continues its slot's

        # One entry per control step; images stay uint8 until the processor, as in single-step training.
        # The rows' action dimensions over the whole sequence, for the strict dimension mask: a step without
        # action targets (a filled read failure, a demonstration) keeps its robot's dimensions.
        row_dims = action_mask.any(dim=(1, 2)) if self.action_model.strict_dim_mask else None  # [B, A]
        per_step = []
        for t in range(steps):
            if image_valid is None and image_hw is None:
                views = [[_frame(frames[b, t]) for frames in images.values()] for b in range(batch_size)]
            else:
                views = [_row_views(images, image_valid, image_hw, b, t) for b in range(batch_size)]
            snapshot = None
            if state is not None and self.state_mode in ("A", "B"):
                snapshot = state[:, t].cpu().numpy()  # [B, D_s]
            slow_obs = SlowObservation(images=views, instructions=[row[t] for row in instructions], state=snapshot)
            if geometry is not None:  # aligned with each row's views, as _row_views keeps them
                slow_obs = replace(
                    slow_obs,
                    geometry=[
                        _step_geometry(geometry, _kept_cameras(images, image_valid, image_hw, b, t), b, t)
                        for b in range(batch_size)
                    ],
                )
            fast_obs = FastObservation()
            if self.state_encoder is not None:
                fast_obs = FastObservation(
                    state=state[:, t, None],  # [B, 1, D_s]
                    state_relative_time=state.new_zeros(batch_size, 1),
                    state_valid=state_valid[:, t, None],
                )
            info = StepInfo(
                kind=kind[:, t],
                pos=pos[:, t].long(),
                valid=valid[:, t],
                reset=reset[:, t],
                action_valid=action_mask[:, t].any(dim=-1),  # [B, H]: chunk positions inside the episode
                write=None if write_valid is None else write_valid[:, t],
                action_dims=row_dims,
            )
            if harness is None:
                per_step.append((slow_obs, fast_obs, actions[:, t], action_mask[:, t], info))
                continue
            entries = [row[t] for row in harness]
            slow_obs = replace(slow_obs, harness=[None if entry is None else entry.get("harness") for entry in entries])
            answer = self._step_answer(entries)
            per_step.append((slow_obs, fast_obs, actions[:, t], action_mask[:, t], info, answer))
        return per_step, kind, valid, action_mask

    def _sequence_geometry(self, geometry: dict | None, images: dict, batch_size: int, steps: int) -> dict | None:
        """Host copies of a sequence batch's camera_geometry (processors/alphavla.py) after checking it; None when
        both switches are off. Training batches must carry it whenever a switch is on.

        geometry: {"poses": float32 [B, T, C, 4, 4], "valid": bool [B, T, C], "flag": int64 [B, T] in 0..2,
        "main": int64 [B, T] camera index or -1}, cameras C in the order of `images`.
        """
        if not self._geometry_on():
            return None
        if geometry is None:
            raise ValueError(
                "action_model.frame_flag / camera_pe sequence training needs the batch's camera_geometry "
                "(AlphaVLAProcessor camera_geometry)"
            )
        cameras = len(images)
        shapes = {
            "poses": (batch_size, steps, cameras, 4, 4),
            "valid": (batch_size, steps, cameras),
            "flag": (batch_size, steps),
            "main": (batch_size, steps),
        }
        if set(geometry) != set(shapes) or any(tuple(geometry[k].shape) != v for k, v in shapes.items()):
            raise ValueError(f"camera_geometry must hold {shapes} (cameras in the order of images)")
        host = {key: torch.as_tensor(value).cpu() for key, value in geometry.items()}  # one host copy per batch
        flag, main = host["flag"], host["main"]
        if bool(((flag < 0) | (flag >= NUM_FRAME_FLAGS)).any()) or bool(((main < -1) | (main >= cameras)).any()):
            raise ValueError(
                f"camera_geometry flag must be in 0..{NUM_FRAME_FLAGS - 1} and main in -1..{cameras - 1}, got flags "
                f"{sorted(set(flag.flatten().tolist()))} and main {sorted(set(main.flatten().tolist()))}"
            )
        return host

    def _harness_rates(self, rows: list) -> dict[str, torch.Tensor]:
        """Detached shares of the batch's real steps (entries not None) whose package, after harness.inputs, carries
        a subgoal image, a 3D pose (a pose slot, or version B's valid harness_delta) or a 2D point; and of the
        annotated steps whose subtask was given. Every key is always present (0 without such steps), so the
        trainer's count-weighted means stay comparable across ranks; they are diagnostics, not losses."""
        entries = [entry for row in rows for entry in row if entry is not None]
        annotated = [entry for entry in entries if entry.get("subtask_text") is not None]
        counts = {"goal_image": 0, "pose_3d": 0, "point_2d": 0}
        for entry in entries:
            package = select_inputs(entry.get("harness"), self.harness_inputs)
            points = [] if package is None else package.points
            counts["goal_image"] += package is not None and package.goal_image is not None
            delta = entry.get("harness_delta")
            pose = any(point.frame in ("base", "camera") for point in points)
            counts["pose_3d"] += pose or (delta is not None and bool(np.asarray(delta)[:, 9].any()))
            counts["point_2d"] += any(point.frame == "main" for point in points)
        given = sum(bool(entry.get("subtask_given")) for entry in annotated)

        def share(count: int, total: int) -> torch.Tensor:
            return torch.tensor(count / total if total else 0.0, dtype=torch.float32, device=self.device)

        rates = {f"harness_{name}_rate": share(count, len(entries)) for name, count in counts.items()}
        rates["harness_subtask_given_rate"] = share(given, len(annotated))
        if any("subtask_hidden" in entry for entry in entries):  # every entry has it when the switch is on
            rates.update(self._hidden_rate(entries))
        return rates

    def _step_answer(self, entries: list) -> _StepAnswer:
        """One step's texts, given and hidden flags and version-B deltas, read as the window forward reads examples."""
        texts = [None if entry is None else entry.get("subtask_text") for entry in entries]
        flags = [False if entry is None else entry.get("subtask_given") for entry in entries]
        if any(type(flag) is not bool for flag in flags):
            raise ValueError(f"subtask_given must be bool for every harness entry, got {flags!r}")
        if self.harness_cfg.inputs is not None and "subtask" not in self.harness_cfg.inputs:
            flags = [False] * len(entries)
        given = torch.tensor(flags, dtype=torch.bool, device=self.device)  # [B]
        deltas = [None if entry is None else entry.get("harness_delta") for entry in entries]
        hidden = self._hidden_answers([None if entry is None else entry.get("subtask_hidden") for entry in entries])
        return _StepAnswer(texts=texts, given=given, deltas=deltas, hidden=hidden)

    # ------------------------------------------------------------------
    # Frozen-VLM cache of sequence training (framework.vlm_cache)
    # ------------------------------------------------------------------

    def vlm_cache_status(self) -> dict:
        """How framework.vlm_cache applies to the current parameters; call after the training policy froze them.

        Returns:
            {"setting": "auto" | "off", "active": bool, "cached": "hidden" | "projected" | None,
            "chunk": samples per batched VLM call, "reason": why the cache is on or off}.
        """
        mode, reason = self._vlm_cache_decision()
        return {
            "setting": self.vlm_cache,
            "active": mode is not None,
            "cached": mode,
            "chunk": self.vlm_cache_chunk,
            "reason": reason,
        }

    def _vlm_cache_decision(self) -> tuple[str | None, str]:
        """("hidden" | "projected", reason) when sequence training may cache the slow branch, else (None, reason).

        Checked on every sequence forward, so a parameter frozen or unfrozen after construction takes effect.
        Inside an FSDP (use_orig_params) forward the root unit's parameters show up as plain tensor views that
        carry the flat parameter's requires_grad; the flags then come from the last check that saw real Parameters,
        which the trainer makes before wrapping (vlm_cache_status in the build report). Without one: no cache.
        """
        if self.vlm_cache == "off":
            return None, "framework.vlm_cache=off"
        named = list(self.qwen_vl_interface.named_parameters())
        projector = list(self.project_layers.parameters())
        if all(isinstance(parameter, nn.Parameter) for parameter in [p for _, p in named] + projector):
            self._vlm_parameter_flags = (
                len(named),
                any("lora_" in name for name, _ in named),
                sum(int(parameter.requires_grad) for _, parameter in named),
                any(parameter.requires_grad for parameter in projector),
            )
        elif self._vlm_parameter_flags is None:
            return None, "VLM parameters are wrapped and were not checked before wrapping (vlm_cache_status)"
        count, lora, trainable, projector_trains = self._vlm_parameter_flags
        if not count:
            return None, "the VLM exposes no parameters, so it cannot be shown to be frozen"
        if lora:
            return None, "LoRA adapters in the VLM"
        if trainable:
            return None, f"{trainable} VLM parameter tensors train (trainer.freeze_vlm=false)"
        # Prompt-only Harness (steerable) is per-step input like the instruction, so its steps cache;
        # Harness tokens, modules and block attention change the VLM computation itself.
        prompt_only = self.harness is None or (self.harness_cfg.mode == "steerable" and self.subtask_decoder is None)
        if not prompt_only or self.bidirectional_blocks or self.harness_cfg.h_token.group_mask:
            return None, "Harness conditions or block attention change the VLM inputs"
        if self.icl_cfg.enabled:
            return None, "ICL demonstrations in the prompt"
        if projector_trains:
            return "hidden", "VLM frozen, projector trains: the mapped VLM layers are cached, projection runs per step"
        return "projected", "VLM and projector frozen: the projected context is cached"

    def _vlm_sharded(self) -> bool:
        """True when FSDP shards VLM modules, so every VLM call gathers parameters on all ranks."""
        if not getattr(self, "v2_sequence_lockstep_required", True):
            return False
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return False
        from torch.distributed.fsdp import FSDPModule

        return any(
            type(module).__name__ == "FullyShardedDataParallel" or isinstance(module, FSDPModule)
            for module in self.qwen_vl_interface.modules()
        )

    def _cache_slow_branch(self, steps: list[tuple], mode: str) -> list[tuple]:
        """Encode the steps' slow observations in batched no-grad VLM calls; put a _CachedStep in each step.

        Each step is packed by the processor exactly as the per-step path packs it (its B rows, its padded length
        L), and steps of one length join a call of at most max(1, vlm_cache_chunk // B) steps, so each row sees the
        same tokens, positions and padding. Steps whose rows are all padding (valid False) are not encoded: they
        read the slices of the nearest encoded step before them (the first encoded step when none precedes); their
        loss terms, writes and statistics are masked, and the DiT draws the same noise for any context length.
        Under FSDP every rank issues the same number of VLM calls: ranks agree before each call, dummy calls fill in.

        Harness v1 sequences: each step's prompt carries its own Harness package, and with autoregressive
        subtasks its teacher-forced answer is appended exactly as _encode_training appends it (left-padded prompt,
        right-padded answer, given rows masked out of the labels when given_ce is False). Steps join a call only when
        both the prompt + answer shape and the prompt length agree, so no step is padded further than the per-step
        path pads it; within a subtask segment (draw_identity "segment") every step has the same layout. The call
        returns the answer logits too: each step keeps its no-grad token sums (the VLM is frozen, so the cross
        entropy has no gradient either way), and the cached states cover the answer with dit_reads_answer, the prompt
        only without it.

        runtime.vlm_cache_packing: the language model runs each call on its packed real tokens
        (QwenVLInterface.cache_calls) and scatters back only the mapped layers and the last state, zero at padding.
        At real positions the cached features and answer token sums equal the padded call's up to the kernels'
        summation order; padding positions are read by nobody (the DiT's cross-attention masks them as keys, which
        needs context.mask_padding). The steps are then packed and joined on the host, and each call goes to the
        device in one pinned copy together with host copies of its mask and ids, so packing adds no device read.

        Args:
            steps: Per-step tuples from _sequence_inputs.
            mode: "hidden" or "projected", from _vlm_cache_decision.

        Returns:
            The same tuples with the SlowObservation replaced by a _CachedStep.
        """
        batch_size = len(steps[0][0].instructions)
        per_call = max(1, self.vlm_cache_chunk // batch_size)
        layers = sorted({layer for layer in self.project_layers.layer_map if layer is not None})
        text = self.subtask_supervision is not None and len(steps[0]) > 5  # Harness steps with answers
        # runtime.vlm_cache_host_targets: every step's valid, execution and given flags in one host copy [T, 2|3, B]
        flags = self._cache_host_flags(steps, text) if self.vlm_cache_host_targets else None
        kept = [None] * len(steps)  # per step: the rows encoded (None: all B)
        if self.training and self.sequence_skip_padding:  # only the valid cells (packed calls read nothing else)
            valid = flags[:, 0] if flags is not None else torch.stack([step[4].valid for step in steps]).cpu()  # [T, B]
            kept = [tuple(valid[t].nonzero().flatten().tolist()) for t in range(len(steps))]
            encoded = [t for t in range(len(steps)) if kept[t]]
            if not encoded:  # nothing valid: one step's rows stand in for the packed calls' single padded row
                encoded, kept[0] = [0], None
        elif flags is not None:
            encoded = [t for t in range(len(steps)) if bool(flags[t, 0].any())] or [0]
        else:
            encoded = [t for t, step in enumerate(steps) if bool(step[4].valid.any())] or [0]
        answer_cfg = self.config.framework.subtask_supervision.autoregressive
        packing = getattr(self.qwen_vl_interface, "cache_packing", False)  # runtime.vlm_cache_packing
        host = {"to_device": False} if packing or flags is not None else {}

        def host_rows(t, column):
            """bool [B] (or the kept rows) of step t's host flags: 0 valid, 1 execution, 2 given."""
            values = flags[t, column]
            return values if kept[t] is None else values[list(kept[t])]

        def pack(t):
            """(group key, packed inputs, labels, prompt length) of step t, as the per-step path packs it."""
            slow_obs, rows = steps[t][0], kept[t]
            if rows is not None:
                slow_obs = _slow_rows(slow_obs, rows)
            if not text:
                inputs = self.qwen_vl_interface.build_inputs(self._user_turns(slow_obs), **host)
                return tuple(inputs["input_ids"].shape[1:]), inputs, None, None
            answer = steps[t][5] if rows is None else _answer_rows(steps[t][5], rows)
            if answer_cfg.given_placement == "answer":
                slow_obs = without_given_subtasks(slow_obs)
            inputs = self.qwen_vl_interface.build_inputs(self._user_turns(slow_obs), **host)
            extended, labels, prefix = self.subtask_supervision.append_answers(inputs, answer.texts)
            if flags is not None:  # host targets: the same masks from the host flags; labels stay on the host
                if not answer_cfg.given_ce:
                    labels = mask_given_labels(labels, host_rows(t, 2))
                labels = labels.masked_fill(~(host_rows(t, 0) & host_rows(t, 1))[:, None], -100)
                return (tuple(extended["input_ids"].shape[1:]), prefix), extended, labels, prefix
            if packing:
                labels = to_device(labels, self.device)  # answer.given is on the device: mask there, no read back
            if not answer_cfg.given_ce:
                labels = mask_given_labels(labels, answer.given)
            info = steps[t][4]
            supervised = info.valid & (info.kind == EXEC)
            if rows is not None:
                supervised = supervised[list(rows)]
            labels = labels.masked_fill(~supervised[:, None], -100)
            return (tuple(extended["input_ids"].shape[1:]), prefix), extended, labels, prefix

        def call_inputs(inputs):
            """(arguments of the VLM call, its inputs on the device). With packing the host inputs move to the device
            and the arguments add their host attention_mask and input_ids [N, L], which the packing plan reads; with
            host targets alone they only move."""
            if not packing and flags is None:
                return inputs, inputs
            moved = to_device(inputs, self.device)
            if not packing:
                return moved, moved
            return {**moved, HOST_ATTENTION_MASK: inputs["attention_mask"], HOST_INPUT_IDS: inputs["input_ids"]}, moved

        def calls():
            """Yield lists of (step, packed); steps wait per padded layout until a call is full."""
            pending = {}
            for t in encoded:
                key, *packed = pack(t)
                pending.setdefault(key, []).append((t, packed))
                if len(pending[key]) == per_call:
                    yield pending.pop(key)
            yield from pending.values()

        results, dummy = {}, None
        sharded = self._vlm_sharded()
        scope = self.qwen_vl_interface.cache_calls(tuple(layers)) if packing else nullcontext()
        with torch.no_grad(), scope:
            source = calls()
            while True:
                call = next(source, None)
                if sharded:
                    # FSDP gathers every VLM unit in each call: all ranks run one more call, or all stop.
                    more = torch.tensor(int(call is not None), device=self.device)
                    torch.distributed.all_reduce(more, op=torch.distributed.ReduceOp.MAX)
                    if not more.item():
                        break
                    if call is None:
                        self._vlm_hidden(call_inputs(dummy)[0])  # result unused; keeps the collectives paired
                        continue
                elif call is None:
                    break
                if dummy is None:
                    dummy = call[0][1][0]
                joined_inputs = _concat_inputs([packed[0] for _, packed in call])
                arguments, inputs = call_inputs(joined_inputs)
                call_ids = inputs.get("input_ids")  # [N, L] of the call, for the camera_pe map
                logits, positions = None, None
                if text:  # _encode_training's call: states and the answer logits, then the prompt part if needed
                    prefix = call[0][1][2]
                    joined_labels = torch.cat([packed[1] for _, packed in call])
                    if flags is not None:  # host targets: positions known on the host, as the window path
                        positions = KnownPositions.of(joined_labels, device=self.device)
                        rope = self._host_rope_positions(joined_inputs)
                        joined_labels, rope = to_device((joined_labels, rope), self.device)
                        arguments = {**arguments, **rope}
                    with known_positions(positions):
                        hidden_states, logits = self.qwen_vl_interface.forward_supervised(arguments, joined_labels)
                    if not answer_cfg.dit_reads_answer:
                        hidden_states = tuple(state[:, :prefix] for state in hidden_states)
                        inputs = {"attention_mask": inputs["attention_mask"][:, :prefix]}
                else:
                    hidden_states = self._vlm_hidden(arguments)  # num_layers + 1 x [N, L, D_vlm], N = len(call) * B
                del arguments  # the code below reads `inputs` only (the prompt mask after an answer was cut off)
                image_index = self._image_index(call_ids, joined_inputs.get("video_grid_thw"))
                if image_index is not None:
                    image_index = image_index[:, : inputs["attention_mask"].shape[1]]
                if mode == "hidden":
                    features, mask = {layer: hidden_states[layer] for layer in layers}, inputs["attention_mask"]
                else:
                    joined = SlowObservation(images=[], instructions=[])
                    context = self._context_from_hidden(joined, inputs, hidden_states, geometry=False)
                    features, mask = context.layer_features, context.attention_mask
                start = 0
                for t, packed in call:
                    count = packed[0]["input_ids"].shape[0]  # B, or the valid rows with kept
                    rows, start = (start, start + count), start + count
                    sums = None
                    if text and positions is not None:  # host targets: the same slices and sums, no device read
                        given = steps[t][5].given if kept[t] is None else steps[t][5].given[list(kept[t])]
                        sums = self.subtask_supervision.token_sums(
                            logits.known_rows(*rows, positions),
                            joined_labels[rows[0] : rows[1]],
                            given,
                            positions=KnownPositions.of(packed[1], device=self.device),
                            given_host=host_rows(t, 2),
                        )
                    elif text:
                        step_logits = logits.rows(*rows)
                        given = steps[t][5].given if kept[t] is None else steps[t][5].given[list(kept[t])]
                        sums = self.subtask_supervision.token_sums(step_logits, packed[1], given)
                    results[t] = _CachedStep(
                        slow_obs=steps[t][0] if kept[t] is None else _slow_rows(steps[t][0], kept[t]),
                        mode=mode,
                        features=features,
                        attention_mask=mask,
                        rows=rows,
                        text=sums,
                        prefix=packed[2],
                        image_index=image_index,
                        kept=kept[t],
                    )
                del hidden_states, inputs, call, logits, call_ids, joined_inputs, positions

        cached, last = [], results[encoded[0]]
        for t, step in enumerate(steps):
            # A step that was not encoded reads its neighbour's context slice but none of its answer sums.
            if kept[t] is not None:  # runtime.sequence_skip_padding: the reduced slow_obs stays with its rows
                cached.append((results.get(t, replace(last, text=None, kept=())), *step[1:]))
                last = results.get(t, last)
                continue
            last = results.get(t, replace(last, text=None))
            cached.append((replace(last, slow_obs=step[0]), *step[1:]))
        return cached

    def _cached_context(self, cached: _CachedStep, hidden: torch.Tensor | None = None) -> TaskContext:
        """TaskContext of one control step from its cached slice; mode "hidden" projects it here, under autograd.

        hidden: bool [B] rows whose answer the DiT must not read. The cached call saw their answers (its text sums
        need them); the mask is applied to the slice here, so the cache key and the VLM call stay as they were.
        """
        start, stop = cached.rows
        mask = cached.attention_mask[start:stop]  # [B, L]
        if cached.prefix is not None:
            mask = hide_answers(mask, cached.prefix, hidden)  # [B, L]; unchanged when hidden is None
        index = None if cached.image_index is None else cached.image_index[start:stop]  # [B, L]
        if cached.mode == "hidden":
            hidden_states = {layer: value[start:stop] for layer, value in cached.features.items()}  # [B, L, D_vlm]
            context = self._context_from_hidden(cached.slow_obs, {"attention_mask": mask}, hidden_states, geometry=False)
            return self._with_geometry(context, cached.slow_obs, index)
        context = TaskContext(
            layer_features=[None if value is None else value[start:stop] for value in cached.features],
            attention_mask=mask,
        )
        slow_obs = cached.slow_obs
        context = replace(
            context,
            obs_time=slow_obs.obs_time,
            instruction_version=slow_obs.instruction_version,
            condition_version=slow_obs.condition_version,
        )
        return self._with_geometry(context, slow_obs, index)

    def _sequence_metrics(self, statistics: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """Average each per-step statistic over the steps that produced it; add the TF32 flag."""
        values = {}
        for step in statistics:
            for name, value in step.items():
                values.setdefault(name, []).append(value)
        metrics = {name: torch.stack(series).mean(dim=0) for name, series in values.items()}
        metrics["memory/allow_tf32"] = torch.tensor(float(torch.backends.cuda.matmul.allow_tf32))
        return metrics

    def _log_tf32(self) -> None:
        """Log once whether CUDA matmuls may use TF32; memory parity runs need it off."""
        if self._tf32_logged:
            return
        self._tf32_logged = True
        if torch.backends.cuda.matmul.allow_tf32:
            logger.warning(
                "sequence training with torch.backends.cuda.matmul.allow_tf32=True: matmuls (fast weights included) "
                "may run in TF32; set it False for JAX parity runs"
            )
        else:
            logger.info("sequence training: torch.backends.cuda.matmul.allow_tf32=False")

    # ------------------------------------------------------------------
    # Inference: slow refresh, fast act, synchronous wrapper
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def encode_context(self, slow_obs: SlowObservation) -> TaskContext:
        """Slow-branch refresh; the runtime caches the result and assigns `context_version`.

        Routes as predict_action does: with dit_reads_answer the context runs through the
        subtask answer (a Harness package's subtask given, the other rows generated) and, with harness.pose_route
        'adaln', reads the null pose embedding; encode_context_with_subtask takes explicit subtasks and deltas.
        Under given_placement 'answer' a package's subtask is left out of the prompt, as in training.
        """
        answer_cfg = self.config.framework.subtask_supervision.autoregressive
        if self.subtask_supervision is not None and answer_cfg.dit_reads_answer:
            given = given_texts(slow_obs, [{}] * len(slow_obs.instructions), self.harness_inputs)
            return self.encode_context_with_subtask(slow_obs, given)[0]
        return self.encode_prompt_context(slow_obs)

    def encode_prompt_context(self, slow_obs: SlowObservation) -> TaskContext:
        """Context of the prompt alone, no subtask answer generated or appended, for any subtask mode.

        It is what training gives the DiT for a row without a subtask annotation (or with its answer hidden), also
        when the DiT reads the answer (dit_reads_answer): append_answers adds no token for a None text, so the context
        is the prompt's (_encode_training, _encode_fast_supervised). Under given_placement 'answer' a package's subtask
        is left out of the prompt, as in training; with harness.pose_route 'adaln' it reads the null pose embedding.
        encode_context's route without the answer is this one.
        """
        answer_cfg = self.config.framework.subtask_supervision.autoregressive
        if answer_cfg.given_placement == "answer":
            slow_obs = without_given_subtasks(slow_obs)
        return self._with_pose_condition(self._encode(slow_obs), [None] * len(slow_obs.instructions))

    @torch.inference_mode()
    def decode_subtask(self, slow_obs: SlowObservation, max_new_tokens: int | None = None) -> list[str]:
        """Generate subtask text on demand, separately from action inference.

        Args:
            slow_obs: the same batched observation accepted by encode_context.
            max_new_tokens: positive token limit, or None to use the active text-mode configuration.

        Returns:
            One decoded string per observation, with special tokens removed.
        """
        if self.subtask_decoder is not None:
            inputs, hidden_states = self._encode_hidden(slow_obs)
            prefix = self.harness.prediction_prefix(inputs, hidden_states)  # [B, G, D_vlm or D_e]
            return self.subtask_decoder.decode(prefix, max_new_tokens)
        if self.subtask_supervision is None:
            raise ValueError(
                "decode_subtask requires subtask_supervision.mode 'autoregressive' or 'register_text', "
                f"got {self.config.framework.subtask_supervision.mode!r}"
            )
        inputs = self.qwen_vl_interface.build_inputs(self._user_turns(slow_obs))
        return self.subtask_supervision.decode(inputs, self.qwen_vl_interface, max_new_tokens)

    @torch.inference_mode()
    def harness_readout(self, context: TaskContext) -> HarnessReadout:
        """Read the intermediate goal predictions for the runtime without tracking gradients.

        Args:
            context: cached context with [B, K_h, D_h] predicted Harness tokens and its assigned version.

        Returns:
            Enabled head predictions in meters (3D), normalized image coordinates (2D), or feature space.
            With Harness heads disabled, all predictions are None and the context version is preserved.
        """
        if self.harness is None:
            return HarnessReadout(context_version=context.context_version)
        return self.harness.readout(context)

    def replace_harness_groups(
        self,
        context: TaskContext,
        features: dict[str, torch.Tensor | list[str]],
        given: dict[str, torch.Tensor] | None = None,
    ) -> TaskContext:
        """Replace method-3 condition groups in cached DiT context without running the VLM.

        Args:
            context: Method-3 context with predicted Harness tokens [B, K_h, D_h] and static group ranges.
            features: Floating [B, *target_shape] per supplied group, in the training label feature space.
                In module register_text mode, subtask must instead be a list of B strings.
            given: Bool [B] per supplied group; None replaces all rows of supplied groups. Unselected rows and
                omitted groups keep their current context values, including earlier replacements.

        Returns:
            New differentiable TaskContext; prediction tokens, masks, group metadata and versions are preserved.
        """
        if self.harness is None:
            raise ValueError(f"replace_harness_groups requires harness.mode 'module', got {self.harness_mode!r}")
        # Public entry: the same harness.inputs rule as forward, predict_action and the runtime.
        if self.harness_inputs is not None:
            disabled = sorted(set(features) - set(self.harness_inputs))
            if disabled:
                raise ValueError(
                    f"Harness conditions {disabled} are disabled by harness.inputs={list(self.harness_inputs)}"
                )
        return self.harness.replace(context, features, given)

    @torch.inference_mode()
    def act(
        self,
        context: TaskContext,
        fast_obs: FastObservation,
        committed_prefix: torch.Tensor | None = None,
        action_dim_mask: torch.Tensor | None = None,
        warm_prior_actions: torch.Tensor | None = None,
        warm_prior_mask: torch.Tensor | None = None,
    ) -> ActionChunk:
        """One action-expert call on a cached context with the newest fast observation.

        Args:
            context: the newest published context.
            fast_obs: state / sensor windows ending at the fast observation time.
            committed_prefix: [B, d, A] actions that will still execute during this call (RTC route).
            action_dim_mask: [B, A] bool, each row's action dimensions; required with action_model.strict_dim_mask.
            warm_prior_actions: [B, K, A] normalized previous preview, aligned to this executed prefix.
            warm_prior_mask: Bool of the same shape; missing rows or dimensions stay cold.
        """
        if committed_prefix is not None:
            raise NotImplementedError("Action chunk continuity (RTC): not implemented")
        fast_tokens = self._encode_fast(fast_obs)  # once per call, reused at every denoising step
        memory_step = None
        if self.memory is not None:
            batch_size = context.attention_mask.shape[0]
            positions = torch.full((batch_size,), self._memory_task_step, device=self.device, dtype=torch.long)
            memory_step = StepInfo.uniform(EXEC, positions)
        readout, path = self.denoise_readout, None
        warm_options = {}
        if getattr(self.action_model, "warm_prior_mode", "off") != "off":
            warm_options = {"warm_prior_actions": warm_prior_actions, "warm_prior_mask": warm_prior_mask}
        elif warm_prior_actions is not None or warm_prior_mask is not None:
            raise ValueError("warm_prior_actions/mask require action_model.warm_prior.mode='preview'")
        with torch.autocast("cuda", dtype=torch.float32):
            if self.graphed_sampler is None:
                actions = self.action_model.sample(
                    context,
                    fast_tokens,
                    memory=self.memory,
                    plugins=self.dit_plugins,
                    memory_step=memory_step,
                    commit_every_round=self.memory_cfg.denoise_commit == "every",
                    return_path=readout is not None,
                    action_dim_mask=action_dim_mask,
                    **warm_options,
                )  # [B, H, A]
                if readout is not None:
                    actions, path = actions  # path [B, T+1, H, A]
            else:
                actions = self.graphed_sampler(context, fast_tokens)  # [B, H, A]
        if self.memory is not None:
            self._memory_task_step += 1
        chunk = ActionChunk(
            actions=actions,
            normalized=True,
            start_time=fast_obs.obs_time,
            instruction_version=context.instruction_version,
            context_version=context.context_version,
            condition_version=context.condition_version,
        )
        if readout is None:
            return chunk
        window = path[:, :, : readout["window"]].float()  # [B, T+1, W, A]: the actions that execute
        chunk.accel = prefix_accel(scale_path(window.flatten(2), readout["scale"]), readout["prefix_steps"])
        chunk.denoise_path = window if readout["record_path"] else None
        return chunk

    def set_denoise_readout(
        self,
        enabled: bool = True,
        prefix_steps: int | None = None,
        scale=None,
        record_path: bool = False,
    ) -> None:
        """Turn the inference-only denoising-acceleration readout on or off (denoise_geometry.py).

        No parameter, no training and no change to the actions: act() keeps the Euler iterates of the executed window
        (min(execution_horizon, action_horizon) actions) and returns ActionChunk.accel, one number per row.

        Args:
            enabled: False turns it off (the default state; act() is then unchanged).
            prefix_steps: Euler steps read, in [2, num_inference_steps]; None = num_inference_steps - 1.
            scale: per-dim std [W * A] of calibration paths, used as
                std + EPS like the reference; None = ones, the model's normalized action space, before a calibration.
            record_path: Also return the iterates (ActionChunk.denoise_path), which calibration needs.
        """
        if not enabled:
            self.denoise_readout = None
            return
        if self.graphed_sampler is not None:
            raise ValueError("the denoising readout needs the eager sampler; disable action_model.cuda_graph")
        steps = self.action_model.num_inference_timesteps
        prefix_steps = default_prefix_steps(steps) if prefix_steps is None else prefix_steps
        if type(prefix_steps) is not int or not 2 <= prefix_steps <= steps:
            raise ValueError(f"prefix_steps must be an int in [2, {steps}], got {prefix_steps!r}")
        window = min(int(self.execution_horizon), int(self.action_model.action_horizon))
        width = window * int(self.action_model.action_dim)
        scale = torch.ones(width) if scale is None else torch.as_tensor(scale, dtype=torch.float32)
        scale = scale.detach().flatten().clone()  # the readout keeps its own copy
        if scale.shape != (width,) or not bool(torch.isfinite(scale).all()) or not bool((scale >= 0).all()):
            raise ValueError(f"scale must be {width} finite non-negative numbers (window {window} x action dims)")
        self.denoise_readout = {
            "prefix_steps": prefix_steps,
            "window": window,
            "scale": scale,
            "record_path": bool(record_path),
        }

    def reset_memory(self, batch_size: int) -> None:
        """Reset execution memory at the beginning of an episode, if memory is present.

        Args:
            batch_size: Number B of environments whose memory state will be reset.

        Returns:
            None; disabled memory has no state to reset.
        """
        if self.memory is not None:
            self.memory.reset(batch_size)
        self._memory_task_step = 0

    @torch.inference_mode()
    def write_memory_step(self, context: TaskContext, fast_obs: FastObservation | None = None) -> None:
        """Feed one demonstration step to step memory before the episode's execution steps.

        One DiT pass over zero actions at memory.demo_time writes the registers and is committed, as in training;
        with memory.write_source 'branch' that pass is the write branch without actions, as for training's demo rows.
        The step takes the next position, so execution steps continue the numbering (contract v1 section 6).

        Args:
            context: Context of the demonstration frame, batch B (the batch of reset_memory).
            fast_obs: Optional fast observation of the frame; None encodes no fast tokens.
        """
        if not isinstance(self.memory, StepMemory):
            raise ValueError(f"write_memory_step requires memory.driver='step', got {self.memory_cfg.driver!r}")
        batch_size = context.attention_mask.shape[0]
        fast_tokens = self._encode_fast(FastObservation() if fast_obs is None else fast_obs)
        positions = torch.full((batch_size,), self._memory_task_step, device=self.device, dtype=torch.long)
        self.memory.begin_step(StepInfo.uniform(DEMO, positions))
        try:
            with torch.autocast("cuda", dtype=torch.float32):
                self.action_model.memory_write_pass(
                    context, fast_tokens, self.memory, self._demo_timestep(), self.dit_plugins
                )
        except BaseException:
            self.memory.end_step(commit=False)
            raise
        self.memory.end_step(commit=True)
        self._memory_task_step += 1

    @contextmanager
    def memory_read_only(self):
        """Run the enclosed inference with memory on and every write mask False (the no-write control).

        Demonstration and execution steps still run, read the memory and advance the step position, but no state
        changes: after reset_memory every read sees W0. The previous setting is restored on exit.
        """
        if not isinstance(self.memory, StepMemory):
            raise ValueError("memory_read_only requires memory.enabled=True with memory.driver='step'")
        previous = self.memory.writes_enabled
        self.memory.writes_enabled = False
        try:
            yield
        finally:
            self.memory.writes_enabled = previous

    def read_memory(self, block: int, query: torch.Tensor, pos_tau: torch.Tensor, **options) -> torch.Tensor:
        """Read one block's current fast weights with external queries, writing nothing (StepMemory.read_only).

        For probes outside training: after reset_memory and some steps, reads the committed state. Shapes and
        options (project, subtract_query) as in StepMemory.read_only.
        """
        if not isinstance(self.memory, StepMemory):
            raise ValueError("read_memory requires memory.enabled=True with memory.driver='step'")
        return self.memory.read_only(block, query, pos_tau, **options)

    def memory_state(self) -> dict:
        """Export the episode memory for an inference service: driver states by block and the next step position.

        Returns:
            {"step": int, "blocks": {str(block): {name: [B, ...]}}}; tensors are not detached or copied.
        """
        if self.memory is None:
            raise ValueError("memory_state requires memory.enabled=True")
        return {"step": self._memory_task_step, "blocks": self.memory.memory_state()}

    def load_memory_state(self, state: dict) -> None:
        """Restore a memory_state() export, resuming the episode at its next step position."""
        if self.memory is None:
            raise ValueError("load_memory_state requires memory.enabled=True")
        self.memory.load_memory_state(state["blocks"])
        self._memory_task_step = int(state["step"])

    def memory_probe(self, batch: dict, seed: int = 0) -> dict[str, torch.Tensor]:
        """Memory gain and pinned-position probes on one fixed sequence batch (contract v1 section 7).

        Runs the batch three times in eval mode without gradients, with the same seeded noise: memory carried
        across steps, every step reset to W0, and every position set to 0. Only segments with at least one
        supervised execution entry take part; a segment of demonstration steps only has no loss to compare. The
        trainer keeps memory.telemetry.probe_batches fixed batches and calls this every memory.telemetry.every_steps.

        Args:
            batch: Sequence batch in the forward_sequence format.
            seed: Seed of the probe's noise and flow times; the caller's random streams are restored afterwards.

        Returns:
            memory/probe_loss_{full,reset,pos0}, memory/gain and memory/pin_pos_delta scalars on the segments
            with execution steps; {"memory/probe_skipped": 1.0} alone when no segment of the batch has one.
        """
        if not isinstance(self.memory, StepMemory):
            raise ValueError("memory_probe requires memory.enabled=True with memory.driver='step'")
        kind = torch.as_tensor(batch["kind"])
        supervised = torch.as_tensor(batch["valid"]).bool() & (kind == EXEC)  # [B, T]
        entries = torch.as_tensor(batch["action_mask"]).bool() & supervised[..., None, None]  # [B, T, H, A]
        rows = entries.flatten(start_dim=1).any(dim=1)  # [B]
        skipped = not bool(rows.any())
        if not skipped and not bool(rows.all()):
            batch = _select_sequence_rows(batch, rows.nonzero().flatten().tolist(), kind.shape[0])
        # A skipped batch still runs its three forwards, so FSDP ranks keep issuing the same collectives.
        variants = (
            batch,
            {**batch, "reset": torch.ones_like(torch.as_tensor(batch["reset"]))},
            {**batch, "pos": torch.zeros_like(torch.as_tensor(batch["pos"]))},
        )
        was_training = self.training
        self.eval()
        losses = []
        try:
            for variant in variants:
                devices = [self.device] if self.device.type == "cuda" else []
                with torch.no_grad(), torch.random.fork_rng(devices=devices):
                    torch.manual_seed(seed)
                    losses.append(self._forward_sequence(variant)["action_loss"])
        finally:
            self.train(was_training)
        if skipped:
            return {"memory/probe_skipped": torch.ones((), device=losses[0].device)}
        return probe_metrics(*losses)

    def memory_age_probe(self, windows: list[dict], seed: int = 0) -> dict[str, torch.Tensor]:
        """Memory gain by memory age on the windows of one update (the trainer's runtime.memory_age_probe_every).

        Runs the windows in order twice, in eval mode without gradients and with the same seeded noise per window:
        memory as in training, then every step reset to W0. With memory.carry_scope 'update' a window continues the
        previous window's end state of the same pass, as the trainer chains them; otherwise a window with a
        memory_state key (the state training attached, memory.carry 'run') starts its first pass from it. Each
        supervised (row, step) goes to the bucket of its memory age, the valid steps written since the row's last
        reset (memory_ages; with carry_scope 'run' a carried row starts at its pos[:, 0], which equals the steps written
        so far only when the data side counts pos from the slot's carried steps, as its carry and cap plans do); bucket
        "0" reads W0 in both passes. Every rank
        runs the same forwards whatever its batch holds, so FSDP collectives stay in step.

        Args:
            windows: Sequence batches in the forward_sequence format, in the update's order (any iterable; the
                trainer passes a generator that moves one window at a time to the device).
            seed: Seed of the first window's noise and flow times (window j uses seed + j); the caller's random
                streams are restored afterwards.

        Returns:
            memory/age_sums/<bucket>/{full,reset,entries,steps} float32 sums (age_sums; errors averaged over noise
            repetitions) of the buckets with supervised steps; the trainer adds them over ranks and turns them
            into memory/gain_by_age/<bucket> (age_metrics).
        """
        if not isinstance(self.memory, StepMemory):
            raise ValueError("memory_age_probe requires memory.enabled=True with memory.driver='step'")
        if self.train_only_vlm:
            raise ValueError("memory_age_probe needs the action head; trainer.train_only=vlm steps never call it")
        chained = bool(self.memory_cfg.carry) and self.memory_cfg.get("carry_scope", "run") == "update"
        k = self.repeated_diffusion_steps
        devices = [self.device] if self.device.type == "cuda" else []
        was_training = self.training
        self.eval()
        totals = {}
        try:
            state, end_age = None, None
            for index, window in enumerate(windows):
                window = dict(window)
                given = window.pop("memory_state", None)
                reset = torch.as_tensor(window["reset"], device=self.device).bool()
                valid = torch.as_tensor(window["valid"], device=self.device).bool()
                pos = torch.as_tensor(window["pos"], device=self.device).long()
                continuing = valid[:, 0] & ~reset[:, 0]  # [B]
                start = given if not chained else (state if index > 0 and bool(continuing.any()) else None)
                if start is None:
                    applied, first_age = reset.clone(), torch.zeros_like(pos[:, 0])
                    applied[:, 0] = True  # no state: every row starts at W0, as _sequence_inputs forces it
                else:
                    applied = reset
                    first_age = end_age if chained else pos[:, 0]
                    first_age = torch.where(continuing, first_age, torch.zeros_like(first_age))
                ages, end_age = memory_ages(applied, valid, first_age)  # [B, T], [B]
                errors = []
                for variant in ("full", "reset"):
                    batch = dict(window)
                    if variant == "reset":
                        batch["reset"] = torch.ones_like(torch.as_tensor(window["reset"]))
                    elif start is not None:
                        batch["memory_state"] = start
                    rows = []
                    self._row_error_sink = rows
                    try:
                        with torch.no_grad(), torch.random.fork_rng(devices=devices):
                            torch.manual_seed(seed + index)
                            outputs = self._forward_sequence(batch)
                    finally:
                        self._row_error_sink = None
                    if variant == "full":
                        state = outputs.get("memory_state")
                    steps = torch.stack(rows, dim=1).float()  # [k*B, T]
                    errors.append(steps.reshape(k, -1, steps.shape[1]).sum(dim=0) / k)  # [B, T]
                kind = torch.as_tensor(window["kind"], device=self.device)
                mask = torch.as_tensor(window["action_mask"], device=self.device).bool()
                entries = (mask & (valid & (kind == EXEC))[..., None, None]).sum(dim=(2, 3))  # [B, T]
                for name, value in age_sums(errors[0], errors[1], entries, ages).items():
                    totals[name] = totals[name] + value if name in totals else value
        finally:
            self._row_error_sink = None
            self.train(was_training)
        return totals

    def memory_grad_telemetry(self) -> dict[str, torch.Tensor]:
        """Gradient RMS of each memory block over the action expert's; call after backward, before zero_grad."""
        if self.memory is None:
            return {}
        return grad_rms_ratio(self.memory.layers, self.action_model)

    # ------------------------------------------------------------------
    # Probe heads (framework.probe_heads): evaluation on fixed draws; training goes through forward
    # ------------------------------------------------------------------

    def _probe_read_layers(self) -> set[int]:
        """Hidden-state indices read by the probe heads' projectors and the original projector."""
        count = self.qwen_vl_interface.num_layers + 1
        layers = {range(count)[layer] for layer in self.project_layers.layer_map if layer is not None}
        for head in self.probe_heads.values():
            layers |= head.read_layers()
        return layers

    def probe_encode(self, examples: list[dict]) -> ProbeBatch:
        """One gradient-free backbone pass over B window examples for probe_flow_errors and probe_sample."""
        self._require_probe_heads()
        return encode_probe_batch(self, examples)

    def probe_flow_errors(
        self, batch: list[dict] | ProbeBatch, noise: torch.Tensor, tau: torch.Tensor
    ) -> ProbeFlowErrors:
        """Per-row flow-matching errors of every probe head and the original head ("reference") on fixed noise
        [B, H, A] and flow times [B]; eval mode, no gradients (framework/probe_forward.py)."""
        self._require_probe_heads()
        return probe_flow_errors(self, batch, noise, tau)

    def probe_sample(
        self, batch: list[dict] | ProbeBatch, noise: torch.Tensor, num_steps: int = 10
    ) -> dict[str, torch.Tensor]:
        """Action chunks [B, H, A] of every probe head and the original head ("reference"), num_steps Euler steps
        from one fixed initial noise [B, H, A]; eval mode, no gradients (framework/probe_forward.py)."""
        self._require_probe_heads()
        return probe_sample(self, batch, noise, num_steps)

    def _require_probe_heads(self) -> None:
        if self.probe_heads is None:
            raise ValueError("this model has no framework.probe_heads")

    def predict_action(
        self,
        examples: list[dict],
        do_sample: bool = False,
        use_ddim: bool = True,
        num_ddim_steps: int | None = None,
    ) -> dict:
        """Synchronous path for evaluation and in-training eval: `encode_context` then `act` on the same sample.

        Args:
            examples: Samples in the `forward` format; training-only keys such as `action` are ignored. With
                action_model.frame_flag or camera_pe an example may carry camera_geometry (a ViewGeometry), or
                action_frame ("camera" | "base"), camera_extrinsics (one E_j [4, 4] or None per view, x_cam = E_j
                x_action in meters, camera j in forward/left/up axes, not optical; modules/camera_geometry.py) and
                main_view (index of the main camera); without them it is a request in
                action_model.frame_flag.request_frame without extrinsics (camera_geometry.view_geometry).
            do_sample, use_ddim, num_ddim_steps: Legacy request arguments. They do not
                change the result: the flow-matching head always takes `action_model.num_inference_timesteps`
                Euler steps from its configured source (Gaussian noise unless WarmPrior is enabled).

        Returns:
            `normalized_actions`: np.ndarray [B, H, A].
        """
        slow_obs = self._slow_observation(examples)
        warm_options = self._warm_prior_inputs(examples)
        if self.config.framework.subtask_supervision.autoregressive.dit_reads_answer:
            # Harness v1: given rows prefill the answer, the others generate it; the DiT reads both.
            given = given_texts(slow_obs, examples, self.harness_inputs)
            deltas = [ex.get("harness_delta") for ex in examples]
            context, subtasks = self.encode_context_with_subtask(slow_obs, given, pose_deltas=deltas)
            chunk = self.act(context, self._fast_observation(examples), action_dim_mask=self._action_dims(examples),
                             **warm_options)
            return {
                "normalized_actions": chunk.actions.float().cpu().numpy(),
                "subtask_text": subtasks,
                **self._readout_fields(chunk),
            }
        if self.harness is None:
            context = self.encode_context(slow_obs)
        else:
            with torch.inference_mode():
                labels, texts, given = self.harness.inference_targets(examples, slow_obs.harness, self.device)
                if self.config.framework.subtask_supervision.autoregressive.given_placement == "answer":
                    slow_obs = without_given_subtasks(slow_obs)  # as _encode_training: not shown above
                context = self._encode(slow_obs, labels, texts, given)
                context = self._with_pose_condition(context, [ex.get("harness_delta") for ex in examples])
        chunk = self.act(context, self._fast_observation(examples), action_dim_mask=self._action_dims(examples),
                         **warm_options)
        return {"normalized_actions": chunk.actions.float().cpu().numpy(), **self._readout_fields(chunk)}

    def _warm_prior_inputs(self, examples: list[dict]) -> dict:
        """Pack explicit per-environment previews without retaining cross-request state.

        Host finite/shape checks happen before device transfer; absent rows have
        all-False masks, so one batch may contain both warm and cold episodes.
        """
        if getattr(self.action_model, "warm_prior_mode", "off") == "off":
            return {}
        total, dims = self.action_model.action_horizon, self.action_model.action_dim
        rows = []
        for example in examples:
            value, mask = example.get("warm_prior_actions"), example.get("warm_prior_mask")
            if value is None:
                if mask is not None:
                    raise ValueError("warm_prior_mask requires warm_prior_actions")
                rows.append((np.zeros((0, dims), dtype=np.float32), np.zeros((0, dims), dtype=bool)))
                continue
            value = np.asarray(value, dtype=np.float32)
            if (value.ndim != 2 or value.shape[1] != dims or not 0 <= value.shape[0] <= total
                    or not np.isfinite(value).all()):
                raise ValueError(f"warm_prior_actions must be finite normalized [K, {dims}], 0<=K<={total}")
            if mask is None:
                mask = np.ones(value.shape, dtype=bool)
            else:
                mask = np.asarray(mask)
                if mask.dtype != bool or mask.shape != value.shape:
                    raise ValueError("warm_prior_mask must be bool and match warm_prior_actions")
            dim_mask = example.get("action_dim_mask")
            if dim_mask is None and "action_mask" in example:
                target_mask = np.asarray(example["action_mask"])
                if target_mask.ndim != 2 or target_mask.shape[1] != dims or target_mask.dtype != bool:
                    raise ValueError(f"action_mask must be bool [T, {dims}]")
                dim_mask = target_mask.any(axis=0)
            if dim_mask is not None:
                dim_mask = np.asarray(dim_mask)
                if dim_mask.dtype != bool or dim_mask.shape != (dims,):
                    raise ValueError(f"action_dim_mask must be bool [{dims}]")
                mask = mask & dim_mask[None, :]
            rows.append((value, mask))
        count = max((len(value) for value, _ in rows), default=0)
        if not count:
            return {}
        means = np.zeros((len(examples), count, dims), dtype=np.float32)
        masks = np.zeros_like(means, dtype=bool)
        for row, (value, mask) in enumerate(rows):
            means[row, :len(value)], masks[row, :len(value)] = value, mask
        return {"warm_prior_actions": to_device(torch.from_numpy(means), self.device),
                "warm_prior_mask": to_device(torch.from_numpy(masks), self.device)}

    def _action_dims(self, examples: list[dict]) -> torch.Tensor | None:
        """[B, A] bool action dimensions of the examples for action_model.strict_dim_mask, else None.

        Each example gives action_dim_mask [A] (its embodiment's dimensions) or an action_mask [H, A], whose
        dimensions valid anywhere in the chunk count, as in training; without either the sampler refuses.
        """
        if not self.action_model.strict_dim_mask:
            return None
        rows = []
        for example in examples:
            if "action_dim_mask" in example:
                rows.append(np.asarray(example["action_dim_mask"], dtype=bool))
            elif "action_mask" in example:
                rows.append(np.asarray(example["action_mask"], dtype=bool).any(axis=0))
            else:
                return None
        return torch.as_tensor(np.stack(rows), device=self.device)

    @staticmethod
    def _readout_fields(chunk: ActionChunk) -> dict:
        """predict_action's accel entry when the denoising readout is on."""
        return {} if chunk.accel is None else {"accel": chunk.accel.float().cpu().numpy()}

    # ------------------------------------------------------------------
    # Slow branch
    # ------------------------------------------------------------------

    def _encode(
        self,
        slow_obs: SlowObservation,
        labels: HarnessLabels | None = None,
        subtask_texts: list[str | None] | None = None,
        subtask_given: torch.Tensor | None = None,
    ) -> TaskContext:
        """Prompt -> Qwen hidden states -> layer-mapped, projected TaskContext."""
        inputs, hidden_states = self._encode_hidden(slow_obs)
        return self._context_from_hidden(slow_obs, inputs, hidden_states, labels, subtask_texts, subtask_given)

    def _encode_hidden(self, slow_obs: SlowObservation) -> tuple[dict, tuple[torch.Tensor, ...]]:
        """Encode the slow observation once, shared by action context and prediction-only text readout."""
        # Step 1: user turns (views, task text with state snapshot, ICL demonstrations, Harness segment, H tokens)
        inputs = self.qwen_vl_interface.build_inputs(self._user_turns(slow_obs))
        return inputs, self._vlm_hidden(inputs)

    def _vlm_hidden(self, inputs: dict) -> tuple[torch.Tensor, ...]:
        """Run the VLM on packed inputs [B, L] (one observation batch, or control steps joined by the VLM cache).

        Returns:
            num_layers + 1 hidden states [B, L, D_vlm].
        """
        # Step 2: override full-attention layers for block bidirectionality or H group isolation.
        attention_override = None
        group_mask = self.harness_cfg.h_token.group_mask
        if self.bidirectional_blocks or group_mask:
            blocks = attention_blocks(
                inputs["input_ids"],
                inputs["attention_mask"],
                self.harness.marker_id if self.harness is not None else -1,  # token ids are nonnegative
                self.harness.placeholder_id if self.harness is not None else -1,
                self.qwen_vl_interface.turn_end_id,
                group_ranges=self.harness.tokens.group_ranges if group_mask else None,
            )  # [B, L]
            attention_override = block_attention_mask(blocks, self.bidirectional_blocks, group_mask)  # [B, L, L]

        # Step 3: hidden states of every VLM layer, projected per DiT block.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.qwen_vl_interface(inputs, attention_override)  # num_layers + 1 x [B, L, D_vlm]

    def _training_inputs(self, slow_obs: SlowObservation, host: _HostTargets | None) -> dict:
        """Processor inputs on the device, or on the host when the window forward packs its targets there."""
        turns = self._user_turns(slow_obs)
        if host is None:
            return self.qwen_vl_interface.build_inputs(turns)
        return self.qwen_vl_interface.build_inputs(turns, to_device=False)

    def _host_rope_positions(self, extended: dict) -> dict:
        """M-RoPE positions of the final host-packed inputs, {} for an interface that does not build them."""
        build = getattr(self.qwen_vl_interface, "host_rope_positions", None)
        return {} if build is None else build(extended)

    def _host_packing_mask(self, extended: dict) -> dict:
        """The host attention mask [B, L] for an interface that packs, so packing plans without a device
        read back, and the host input_ids [B, L] for its visual-token mask; {} when packing is off, which
        leaves the call unchanged."""
        if not getattr(self.qwen_vl_interface, "text_packing", False):
            return {}
        host = {HOST_ATTENTION_MASK: extended["attention_mask"]}
        if extended.get("input_ids") is not None:
            host[HOST_INPUT_IDS] = extended["input_ids"]
        return host

    def _packed_hidden_layers(self) -> tuple[int, ...] | None:
        """Hidden-state indices (0 = embedding output, j = VLM layer j) that the training path reads.

        The layer map's layers (projector), those of every probe head's projector, the last state (Harness H tokens,
        register-text prefix) and, for the Harness module, its read layers. Every other consumer of the tuple only
        slices, detaches or masks all states. None, unpack every state, for a Harness method whose reads are not
        listed here.
        """
        count = self.qwen_vl_interface.num_layers + 1  # hidden states per call
        layers = {range(count)[layer] for layer in self.project_layers.layer_map if layer is not None}
        layers.add(count - 1)
        if getattr(self, "probe_heads", None) is not None:  # probe heads: the union of their layer maps
            layers |= self._probe_read_layers()
        if type(self.harness) is ModuleHarness:
            layers |= {range(count)[layer] for layer in self.harness.aggregator.read_layers}
        elif self.harness is not None and type(self.harness) not in (HTokenHarness, SteerableHarness):
            return None
        return tuple(sorted(layers))

    def _encode_training(
        self,
        slow_obs: SlowObservation,
        texts: list[str | None],
        harness_labels: HarnessLabels | None = None,
        given: torch.Tensor | None = None,
        host: _HostTargets | None = None,
        hidden_rows: torch.Tensor | None = None,
        *,
        qwen_inputs=None,
        qwen_subtask: PreparedSubtaskInputs | None = None,
    ) -> tuple[TaskContext | None, SupervisedLogits, torch.Tensor]:
        """Use one causal Qwen pass for both text supervision and the action context (prefix, or through the
        answer with dit_reads_answer). With host the answer is packed on the host and copied once.
        hidden_rows (bool [B] or None): rows whose answer the DiT context leaves out (_hidden_answers)."""
        answer_cfg = self.config.framework.subtask_supervision.autoregressive
        if answer_cfg.given_placement == "answer":  # a given subtask is teacher-forced in the answer, not shown above
            slow_obs = without_given_subtasks(slow_obs)
        # Step 1: retain the original prompt boundary for the action context.
        if qwen_subtask is None:
            inputs = self._training_inputs(slow_obs, host)
            extended, labels, prefix_length = self.subtask_supervision.append_answers(inputs, texts)
            packed_host = extended
        else:
            extended = qwen_inputs
            labels, prefix_length = qwen_subtask.labels, qwen_subtask.prefix_length
            packed_host = qwen_subtask.host_inputs
            inputs = {
                "input_ids": extended["input_ids"][:, :prefix_length],
                "attention_mask": extended["attention_mask"][:, :prefix_length],
                "video_grid_thw": extended.get("video_grid_thw"),
            }
        if not answer_cfg.given_ce and given is not None:
            labels = mask_given_labels(labels, given if host is None else host.given)
        positions, rope, packing = None, {}, {}
        if host is not None:
            host.text = positions = KnownPositions.of(labels, device=self.device)
            rope, packing = self._host_rope_positions(packed_host), self._host_packing_mask(packed_host)
            inputs, extended, labels, rope = to_device((inputs, extended, labels, rope), self.device)
        # host M-RoPE positions and the host mask for packing
        supervised = {**extended, **rope, **packing} if rope or packing else extended

        # Step 2: the preceding position predicts the first answer token; the final position is unused.
        with known_positions(positions):
            hidden_states, logits = self.qwen_vl_interface.forward_supervised(supervised, labels)
        if self.train_only_vlm:
            return None, logits, labels

        if answer_cfg.dit_reads_answer:  # [B, L_p + L_a, D_vlm]; right-padded answers stay masked
            if hidden_rows is not None:  # hidden rows read their prompt only, as rows without an annotation do
                mask = hide_answers(extended["attention_mask"], prefix_length, hidden_rows)  # [B, L_p + L_a]
                extended = {**extended, "attention_mask": mask}
            return self._context_from_hidden(slow_obs, extended, hidden_states, harness_labels), logits, labels
        # Step 3: remove all answer states before either projection or Harness aggregation.
        hidden_states = tuple(state[:, :prefix_length] for state in hidden_states)  # [B, L_p, D_vlm]
        context = self._context_from_hidden(slow_obs, inputs, hidden_states, harness_labels)
        return context, logits, labels

    def _encode_fast_supervised(
        self,
        slow_obs: SlowObservation,
        labels: HarnessLabels | None,
        texts: list[str | None] | None,
        given: torch.Tensor | None,
        examples: list[dict],
        host: _HostTargets | None = None,
        hidden_rows: torch.Tensor | None = None,
    ) -> tuple[TaskContext | None, SupervisedLogits, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One causal teacher-forcing pass; retain only the old per-row prompt/answer boundary for DiT.

        With host the answer and FAST segments are packed on the host, where append_actions reads its
        lengths and rows for free, and every packed tensor goes to the device in one pinned copy.
        hidden_rows (bool [B] or None): rows whose answer the DiT context leaves out (_hidden_answers).
        """
        answer_cfg = self.config.framework.subtask_supervision.autoregressive
        if self.subtask_supervision is not None and answer_cfg.given_placement == "answer":
            slow_obs = without_given_subtasks(slow_obs)
        inputs = self._training_inputs(slow_obs, host)
        if self.subtask_supervision is not None:
            answer_inputs, text_labels, _ = self.subtask_supervision.append_answers(inputs, texts)
            if not answer_cfg.given_ce and given is not None:
                text_labels = mask_given_labels(text_labels, given if host is None else host.given)
        else:
            answer_inputs = inputs
            text_labels = inputs["input_ids"].new_full((len(examples), 0), -100)
        extended, text_labels, fast_labels, prefix_count = self.fast_supervision.append_actions(
            inputs, answer_inputs, text_labels, examples, self.action_horizon
        )
        union, rope, packing = None, {}, {}
        if host is not None:
            if self.subtask_supervision is not None:
                host.text = KnownPositions.of(text_labels, device=self.device)
            host.fast = KnownPositions.of(fast_labels, device=self.device)
            union = KnownPositions.of(text_labels, fast_labels, device=self.device)
            rope, packing = self._host_rope_positions(extended), self._host_packing_mask(extended)
            inputs, answer_inputs, extended, text_labels, fast_labels, prefix_count, rope = to_device(
                (inputs, answer_inputs, extended, text_labels, fast_labels, prefix_count, rope), self.device
            )
        # host M-RoPE positions and the host mask for packing
        supervised = {**extended, **rope, **packing} if rope or packing else extended
        with known_positions(union):
            hidden, logits = self.qwen_vl_interface.forward_supervised(supervised, text_labels, fast_labels)
        if self.train_only_vlm and self.subtask_decoder is None:
            return None, logits, text_labels, fast_labels, prefix_count

        # Existing noncausal prompt options keep their own prefix pass. No answer/FAST position enters that pass,
        # including padding queries when the legacy context.mask_padding switch exposes them to the DiT.
        if self.bidirectional_blocks or self.harness_cfg.h_token.group_mask or not self.mask_padding:
            context = self._encode(slow_obs, labels, texts, given)
        else:
            reads_answer = self.subtask_supervision is not None and answer_cfg.dit_reads_answer
            context_inputs = answer_inputs if reads_answer else inputs
            if reads_answer and hidden_rows is not None:
                # Hidden rows read their prompt only: their answer positions become padding, as in a row without an
                # annotation, and are zeroed below with the other padding beyond the prompt.
                mask = hide_answers(context_inputs["attention_mask"], inputs["input_ids"].shape[1], hidden_rows)
                context_inputs = {**context_inputs, "attention_mask": mask}  # [B, L_p + L_a]
            width = context_inputs["input_ids"].shape[1]
            hidden = tuple(state[:, :width] for state in hidden)
            if width > inputs["input_ids"].shape[1]:
                # Short answers now have FAST at positions where they used to have right padding. Mask those
                # states before projection as well: even the unused context values must not carry action targets.
                positions = torch.arange(width, device=hidden[-1].device)  # the last state is always unpacked
                padding = (positions[None] >= inputs["input_ids"].shape[1]) & ~context_inputs["attention_mask"].bool()
                hidden = tuple(state.masked_fill(padding[..., None], 0) for state in hidden)
            context = self._context_from_hidden(slow_obs, context_inputs, hidden, labels, texts, given)
        return context, logits, text_labels, fast_labels, prefix_count

    def _with_pose_condition(self, context: TaskContext, deltas: list) -> TaskContext:
        """The DiT time condition [B, D_e]: Harness 3D version B's pose embedding (per row harness_delta [2, 10] or
        None; None rows, or every row when harness.inputs leaves out point_3d, read the null embedding) plus the
        frame flag's row (action_model.frame_flag, context.frame_flag). Each part is recomputed, never added to an
        earlier time_condition, so calling it again gives the same context. Unchanged without either part."""
        if self.pose_condition is None and self.frame_flag is None:
            return context
        condition = None
        if self.pose_condition is not None:
            enabled = self.harness_inputs is None or "point_3d" in self.harness_inputs
            rows = [delta if enabled else None for delta in deltas]
            delta = self._to_tensor([np.zeros((2, 10), dtype=np.float32) if row is None else row for row in rows])
            condition = self.pose_condition(delta)  # [B, D_e]
        if self.frame_flag is not None:
            if context.frame_flag is None:
                raise ValueError("action_model.frame_flag needs the context's frame flags (_with_geometry)")
            flag = self.frame_flag(context.frame_flag)  # [B, D_e]
            condition = flag if condition is None else condition + flag
        return replace(context, time_condition=condition)

    @torch.inference_mode()
    def encode_context_with_subtask(
        self,
        slow_obs: SlowObservation,
        given: list[str | None] | None = None,
        max_new_tokens: int | None = None,
        pose_deltas: list | None = None,
    ) -> tuple[TaskContext, list[str]]:
        """Inference context of the autoregressive answer route: subtask first, then the context through it.

        Rows without a given subtask generate one greedily; every row's answer is then appended to the prompt and
        one VLM pass gives the DiT context through the answer end (dit_reads_answer), or the prefix only. With
        reuse_generation_states and a row to generate, the generation itself returns those states (given rows forced
        to their answers), so the prompt runs once.

        Args:
            slow_obs: batched observation, as for encode_context.
            given: B subtask strings, None where the model generates; None for all rows.
            max_new_tokens: generation limit, or None for subtask_supervision.autoregressive.max_new_tokens.
            pose_deltas: version B, B harness_delta [2, 10] or None (null embedding); None for all rows. Ignored
                without harness.pose_route 'adaln'.

        Returns:
            TaskContext (with version B's time_condition) and the B subtask strings it was built from.
        """
        context, given = self._answer_context(slow_obs, given, max_new_tokens)
        deltas = [None] * len(given) if pose_deltas is None else list(pose_deltas)
        return self._with_pose_condition(context, deltas), given

    def _answer_context(
        self, slow_obs: SlowObservation, given: list[str | None] | None, max_new_tokens: int | None
    ) -> tuple[TaskContext, list[str]]:
        """encode_context_with_subtask without version B's condition."""
        if self.subtask_supervision is None:
            raise ValueError("encode_context_with_subtask requires subtask_supervision.mode 'autoregressive'")
        answer_cfg = self.config.framework.subtask_supervision.autoregressive
        given = [None] * len(slow_obs.instructions) if given is None else list(given)
        if answer_cfg.given_placement == "answer":
            slow_obs = without_given_subtasks(slow_obs)
        turns = self._user_turns(slow_obs)
        missing = [row for row, text in enumerate(given) if text is None]
        generation_inputs = None
        if not answer_cfg.reuse_generation_states and 0 < len(missing) < len(given):
            # Select before processing: Qwen vision patches/grids are flattened across images, not batch-first.
            generation_inputs = self.qwen_vl_interface.build_inputs([turns[row] for row in missing])
        # Build the full action-context prompt last, matching the shared training/inference prompt contract.
        inputs = self.qwen_vl_interface.build_inputs(turns)
        if answer_cfg.reuse_generation_states and any(text is None for text in given):
            extended, hidden, given = self._generate_with_states(inputs, given, max_new_tokens)
            if not answer_cfg.dit_reads_answer:
                width = inputs["input_ids"].shape[1]
                return self._context_from_hidden(slow_obs, inputs, tuple(h[:, :width] for h in hidden)), given
            return self._context_from_hidden(slow_obs, extended, hidden), given
        longer = [False] * len(given)
        if missing:
            supervision = self.subtask_supervision
            generated, cut = supervision.generate_texts(
                inputs if generation_inputs is None else generation_inputs, self.qwen_vl_interface, max_new_tokens
            )
            limit = supervision.cfg.max_new_tokens if max_new_tokens is None else max_new_tokens
            # A row cut at a limit >= max_label_tokens reads as a longer label.
            for row, text, flag in zip(missing, generated, cut, strict=True):
                given[row] = text
                longer[row] = flag and limit >= supervision.cfg.max_label_tokens
        if not answer_cfg.dit_reads_answer:
            return self._context_from_hidden(slow_obs, inputs, self._vlm_hidden(inputs)), given
        extended, _, _ = self.subtask_supervision.append_answers(inputs, given, longer)
        return self._context_from_hidden(slow_obs, extended, self._vlm_hidden(extended)), given

    def _generate_with_states(
        self, inputs: dict, given: list[str | None], max_new_tokens: int | None
    ) -> tuple[dict, tuple[torch.Tensor, ...], list[str]]:
        """reuse_generation_states: (prompt + answer inputs, their VLM states, the B subtask strings)."""
        supervision = self.subtask_supervision
        limit = supervision.cfg.max_new_tokens if max_new_tokens is None else max_new_tokens
        if type(limit) is not int or limit <= 0:
            raise ValueError(f"max_new_tokens must be a positive integer, got {limit!r}")
        ids = inputs["input_ids"]
        suffix = ids.new_tensor(supervision.answer_prefix_ids)[None].expand(ids.shape[0], -1)  # [B, L_x]
        prompt = supervision._append_tokens(inputs, suffix, inputs["attention_mask"].new_ones(suffix.shape))
        forced = []
        for text in given:  # tokenized exactly as append_answers writes a teacher-forced answer
            if text is None:
                forced.append(None)
                continue
            tokens = supervision.tokenizer.encode(text, add_special_tokens=False)
            truncated = len(tokens) > supervision.cfg.max_label_tokens
            tokens = tokens[: supervision.cfg.max_label_tokens]
            forced.append(tokens if truncated else [*tokens, supervision.turn_end_id])
        pad_id = supervision.tokenizer.pad_token_id
        answer, mask, hidden, generated = generate_with_states(
            self.qwen_vl_interface.model,
            prompt,
            forced,
            limit,
            supervision.turn_end_id,
            pad_id,
            supervision.cfg.max_label_tokens,
            suppressed_ids=getattr(self.qwen_vl_interface, "fast_token_ids", ()),
        )
        texts = [
            text if text is not None else supervision.tokenizer.batch_decode(ids[None], skip_special_tokens=True)[0]
            for text, ids in zip(given, generated, strict=True)
        ]
        return supervision._append_tokens(prompt, answer, mask), hidden, texts

    def _context_from_hidden(
        self,
        slow_obs: SlowObservation,
        inputs: dict,
        hidden_states: tuple[torch.Tensor, ...],
        labels: HarnessLabels | None = None,
        subtask_texts: list[str | None] | None = None,
        subtask_given: torch.Tensor | None = None,
        geometry: bool = True,
    ) -> TaskContext:
        """Project only prefix states and give Harness the unchanged prefix inputs.

        geometry: attach the rows' frame flags and context poses (_with_geometry) from inputs' input_ids; False for
        the frozen-VLM cache, whose steps attach their own (_cached_context).
        With probe heads (_probe_hidden_sink set by probe_forward.encode_probe_batch) the hidden states projected here
        are appended to the sink; None, as everywhere else, does nothing."""
        if self._probe_hidden_sink is not None:
            self._probe_hidden_sink.append(hidden_states)
        original_hidden = hidden_states
        insulated = self._insulate_knowledge()
        if insulated:
            hidden_states = tuple(state.detach() for state in hidden_states)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            layer_features = self.project_layers(hidden_states)  # per block: [B, L_p, D_e] or None
        attention_mask = inputs["attention_mask"].bool()  # [B, L]
        if not self.mask_padding:
            attention_mask = torch.ones_like(attention_mask)
        if self.harness is not None:
            context = self.harness.build_context(
                inputs,
                hidden_states,
                layer_features,
                attention_mask,
                labels=labels,
                subtask_texts=subtask_texts,
                subtask_given=subtask_given,
            )
        else:
            context = TaskContext(layer_features=layer_features, attention_mask=attention_mask)

        if insulated and self.subtask_decoder is not None:
            # Register-text CE keeps its Qwen gradient; the DiT's projected/condition tokens were built from the
            # detached states above. harness_tokens is only the prediction readout, never the DiT's input.
            prefix = self.harness.prediction_prefix(inputs, original_hidden)
            groups = context.harness_groups or self.harness.tokens.group_ranges
            start, end = groups["subtask"]
            context = replace(
                context,
                harness_tokens=torch.cat(
                    (context.harness_tokens[:, :start], prefix, context.harness_tokens[:, end:]), dim=1
                ),
            )

        context = replace(
            context,
            obs_time=slow_obs.obs_time,
            instruction_version=slow_obs.instruction_version,
            condition_version=slow_obs.condition_version,
        )
        if not geometry:
            return context
        return self._with_geometry(context, slow_obs, inputs=inputs)

    # ------------------------------------------------------------------
    # Camera geometry: frame flag and context poses (action_model.frame_flag, action_model.camera_pe)
    # ------------------------------------------------------------------

    def _geometry_on(self) -> bool:
        return self.frame_flag_on or self.camera_pe_on

    def _image_index(self, input_ids: torch.Tensor | None, video_grid_thw=None) -> torch.Tensor | None:
        """[B, L] image_ordinals of the VLM input ids under camera_pe, else None."""
        if not self.camera_pe_on:
            return None
        if input_ids is None:
            raise ValueError("action_model.camera_pe maps context positions to cameras from the VLM input_ids")
        if video_grid_thw is not None:
            from alphamodel.model.modules.context_poses import video_image_ordinals
            return video_image_ordinals(input_ids, self.qwen_vl_interface.image_token_id,
                                        self.qwen_vl_interface.model.config.video_token_id, video_grid_thw)
        return image_ordinals(input_ids, self.qwen_vl_interface.image_token_id)

    def _view_geometry(self, slow_obs: SlowObservation) -> list[ViewGeometry]:
        """Each row's ViewGeometry: the observation's own, else a request in frame_flag.request_frame without
        extrinsics, through the same rules (camera_geometry.view_geometry)."""
        rows = slow_obs.geometry or [None] * len(slow_obs.images)
        geometry = []
        for views, row in zip(slow_obs.images, rows, strict=True):
            if row is None:
                main = self.harness_cfg.main_view if self.harness_cfg.main_view < len(views) else None
                row = view_geometry(len(views), self.request_frame, None, main)
            elif len(row.valid) != len(views):
                raise ValueError(f"camera geometry of {len(row.valid)} views for a row of {len(views)} views")
            geometry.append(row)
        return geometry

    def _with_geometry(
        self, context: TaskContext, slow_obs: SlowObservation, image_index: torch.Tensor | None = None,
        *, inputs: dict | None = None,
    ) -> TaskContext:
        """Context with the rows' frame flags [B] (frame_flag) and the pose of every context position [B, L, 4, 4]
        (camera_pe; None when every pose is the identity); unchanged with both switches off.

        image_index: [B, L] image_ordinals of the input ids the context's states came from (camera_pe), cut like
        the features. inputs supplies the map lazily when a camera has a valid pose."""
        if not self._geometry_on():
            return context
        rows = self._view_geometry(slow_obs)
        if self.camera_pe_on:
            for views, row in zip(slow_obs.images, rows, strict=True):
                if any(isinstance(view, (list, tuple)) for view in views) and np.any(row.valid):
                    raise ValueError("Historical videos currently require unposed camera geometry; "
                                     "per-frame historical extrinsics are not available")
        device = context.attention_mask.device
        flags, poses = None, None
        if self.frame_flag_on:
            if any(not 0 <= int(row.flag) < NUM_FRAME_FLAGS for row in rows):
                raise ValueError(f"frame flags must be in 0..{NUM_FRAME_FLAGS - 1}, got {[row.flag for row in rows]}")
            flags = to_device(torch.tensor([row.flag for row in rows], dtype=torch.long), device)  # [B]
        if self.camera_pe_on and any(np.any(row.valid) for row in rows):
            if image_index is None and inputs is not None:
                image_index = self._image_index(inputs.get("input_ids"), inputs.get("video_grid_thw"))
            width = context.attention_mask.shape[1]
            if image_index is None or tuple(image_index.shape) != (len(rows), width):
                raise ValueError(f"camera_pe needs the image map [{len(rows)}, {width}] of the context's input ids")
            poses = context_poses(image_index, rows, device)  # [B, L, 4, 4] or None
        return replace(context, frame_flag=flags, token_poses=poses)

    def _user_turns(self, slow_obs: SlowObservation) -> list[list[dict]]:
        """Build user turns in causal order: views, task text, ICL demonstrations, Harness segment, H tokens.

        Args:
            slow_obs: Batched images/instructions and optional state snapshots, demonstration lists and conditions.

        Returns:
            One image/text item list per sample, with no demonstration items when ICL is disabled.
        """
        if not self.icl_cfg.enabled and slow_obs.icl_demos is not None:
            raise ValueError("icl_demos were supplied but ICL is disabled; enable icl.enabled to use demonstrations")
        turns = []
        for i, (views, instruction) in enumerate(zip(slow_obs.images, slow_obs.instructions, strict=True)):
            if self.state_mode in ("A", "B") and slow_obs.state is not None:
                instruction = add_state_to_instruction(instruction, slow_obs.state[i])
            text = self.prompt_template.replace("{instruction}", instruction)  # replace, as starVLA: no str.format
            video_metadata = slow_obs.video_metadata[i] if slow_obs.video_metadata else None
            sparse_history = slow_obs.sparse_history[i] if slow_obs.sparse_history else None
            items = qwen_view_items(views, video_metadata, sparse_history)
            items.append({"type": "text", "text": text})
            if self.icl_cfg.enabled and self.icl_cfg.mode == "prompt":
                demos = slow_obs.icl_demos[i] if slow_obs.icl_demos is not None else []
                items += render_demonstrations(demos, self.icl_cfg)
            if self.harness is not None:
                conditions = slow_obs.harness[i] if slow_obs.harness is not None else None
                # The only prompt-rendering point, shared by forward, predict_action and encode_context.
                items += self.harness.prompt_items(select_inputs(conditions, self.harness_inputs), views)
            turns.append(items)
        return turns

    # ------------------------------------------------------------------
    # Fast branch
    # ------------------------------------------------------------------

    def _encode_fast(self, fast_obs: FastObservation) -> FastTokens | None:
        """State window (modes B, C) and sensor windows -> fast tokens, joined along the token axis."""
        parts = []
        if self.state_encoder is not None:
            parts.append(self.state_encoder(fast_obs.state, fast_obs.state_relative_time, fast_obs.state_valid))
        if self.sensor_encoders is not None:
            parts += [self.sensor_encoders[name](fast_obs.sensors[name]) for name in self.sensor_encoders]
        return FastTokens.concat(parts) if parts else None

    # ------------------------------------------------------------------
    # examples (list[dict]) -> typed inputs
    # ------------------------------------------------------------------

    def _slow_observation(self, examples: list[dict]) -> SlowObservation:
        has_snapshot = "state_snapshot" in examples[0]
        has_demos = any("icl_demos" in ex for ex in examples)
        geometry = None
        if self._geometry_on():
            geometry = [self._example_geometry(ex) for ex in examples]
            geometry = None if all(row is None for row in geometry) else geometry
        return SlowObservation(
            images=[ex["image"] for ex in examples],
            instructions=[ex["lang"] for ex in examples],
            state=np.stack([ex["state_snapshot"] for ex in examples]) if has_snapshot else None,  # [B, S]
            harness=[ex["harness"] for ex in examples] if "harness" in examples[0] else None,
            icl_demos=[ex["icl_demos"] if "icl_demos" in ex else [] for ex in examples] if has_demos else None,
            geometry=geometry,
            video_metadata=([ex.get("video_metadata") for ex in examples]
                            if any("video_metadata" in ex for ex in examples) else None),
            sparse_history=([ex.get("sparse_history") for ex in examples]
                            if any("sparse_history" in ex for ex in examples) else None),
        )

    def _example_geometry(self, example: dict) -> ViewGeometry | None:
        """An example's ViewGeometry: the processor's camera_geometry, or one built from a request's action_frame,
        camera_extrinsics and main_view (see predict_action); None when it carries neither."""
        if "camera_geometry" in example:
            return example["camera_geometry"]
        if not any(key in example for key in ("action_frame", "camera_extrinsics")):
            return None
        views = len(example["image"])
        main = example.get("main_view", self.harness_cfg.main_view)
        return view_geometry(
            views,
            example.get("action_frame", self.request_frame),
            example.get("camera_extrinsics"),
            main if main is not None and main < views else None,
        )

    def _fast_observation(self, examples: list[dict]) -> FastObservation:
        if self.state_encoder is None:
            return FastObservation()
        return FastObservation(
            state=self._to_tensor([ex["state"] for ex in examples]),  # [B, W, S]
            state_relative_time=self._to_tensor([ex["state_relative_time"] for ex in examples]),  # [B, W]
            state_valid=to_device(
                torch.as_tensor(np.stack([ex["state_valid"] for ex in examples]), dtype=torch.bool), self.device
            ),  # [B, W]
        )

    def _to_tensor(self, arrays: list[np.ndarray]) -> torch.Tensor:
        """Stack host arrays as fp32 on the model device, from pinned memory without a host sync."""
        return to_device(torch.as_tensor(np.stack(arrays), dtype=torch.float32), self.device)
