"""Data classes exchanged between modules and with the runtime.

Modules pass tensors and these data classes, not untyped dicts. The framework entry points keep the starVLA /
AlphaBrain sample convention (`examples: list[dict]`) and convert to these types in their first step.

Shape letters: B batch, L VLM sequence length, D_vlm VLM width, D_e DiT width, D_h Harness width, K fast tokens,
K_h Harness tokens, H action horizon, A action dim, W state window length, S state dim, T sensor window length,
C sensor channels.
"""

from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np
import torch
from PIL import Image


@dataclass
class TaskContext:
    """Slow-branch output read by the action expert.

    In training it is an intermediate of the joint forward and stays differentiable. At inference it is the snapshot
    the slow thread publishes; the version fields let the runtime reject stale results.
    """

    layer_features: list[torch.Tensor | None]  # one entry per DiT block: [B, L, D_e], None for self-attention blocks
    attention_mask: torch.Tensor  # [B, L] bool, True = the DiT may read this position
    harness_tokens: torch.Tensor | None = None  # [B, K_h, D_h]: method 1 D_vlm, method 3 module width; predictions
    obs_time: float | None = None  # seconds, time of the slow observation t_s
    instruction_version: int = 0
    context_version: int = 0
    condition_version: int = 0
    harness_groups: dict[str, tuple[int, int]] | None = None  # static half-open token ranges, no batch axis
    condition_tokens: list[torch.Tensor | None] | None = None  # per DiT block: [B, N, D_e], None for self-attention
    condition_mask: torch.Tensor | None = None  # [B, N] bool, shared by all blocks; None means all conditions readable
    time_condition: torch.Tensor | None = None  # [B, D_e] added to the DiT time embedding (Harness 3D version B)
    # action_model.frame_flag: [B] long, 0 camera frame, 1 base frame with a valid extrinsic, 2 base frame without
    frame_flag: torch.Tensor | None = None
    # action_model.camera_pe: [B, L, 4, 4] float32 pose E of every context position (x_cam = E x_action, meters):
    # its camera's extrinsic at image tokens, identity at text, padding and invalid views; None = identity everywhere
    token_poses: torch.Tensor | None = None

    def repeat_batch(self, k: int) -> "TaskContext":
        """Repeat every sample k times along the batch (several noise draws per example in training)."""
        return replace(
            self,
            layer_features=[None if f is None else f.repeat(k, 1, 1) for f in self.layer_features],
            attention_mask=self.attention_mask.repeat(k, 1),
            harness_tokens=None if self.harness_tokens is None else self.harness_tokens.repeat(k, 1, 1),
            condition_tokens=(
                None
                if self.condition_tokens is None
                else [None if tokens is None else tokens.repeat(k, 1, 1) for tokens in self.condition_tokens]
            ),
            condition_mask=None if self.condition_mask is None else self.condition_mask.repeat(k, 1),
            time_condition=None if self.time_condition is None else self.time_condition.repeat(k, 1),
            frame_flag=None if self.frame_flag is None else self.frame_flag.repeat(k),
            token_poses=None if self.token_poses is None else self.token_poses.repeat(k, 1, 1, 1),
        )


class DiTPlugin(Protocol):
    """Independent attention residual supplied to selected DiT blocks.

    Components:
        blocks: zero-based block indices; every plugin sees the same unmodified attention output.
        bind: binds the current (already repeated in training) context before each DiT invocation.
        block_delta: computes an additive residual after final_dropout and before the block residual.
    """

    blocks: tuple[int, ...]

    def bind(self, context: TaskContext) -> None:
        """Bind the context for one DiT invocation; context-free plugins may do nothing.

        Args:
            context: Current batch with optional per-block floating [B, N, D_e] conditions (None for
                self-attention blocks) and a shared bool [B, N] mask.

        Returns:
            None; binding must preserve autograd links to context tensors.
        """
        ...

    def block_delta(self, block_index: int, pre: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Return a residual for one selected block, without modifying its inputs.

        Args:
            block_index: Zero-based index from blocks.
            pre: Floating [B, T, D_e] attention input, after norm1 and positional embedding.
            out: Floating [B, T, D_e] attention output, including final_dropout.

        Returns:
            Additive [B, T, D_e] delta with the same dtype and device as out.
        """
        ...


@dataclass(frozen=True)
class TokenLayout:
    """Where each part sits in one action-expert DiT sequence; memory drivers build per-token write masks from it.

    Components:
        length: Sequence length S of the DiT call.
        actions: Positions of the H action tokens.
        registers: Positions of the memory registers, or None when the call carries none.
        state: Valid state tokens [B, S] bool, or None when the call carries none.
    """

    length: int
    actions: slice
    registers: slice | None = None
    state: torch.Tensor | None = None


@dataclass
class FastTokens:
    """Fast-side condition tokens (state, sensor windows) placed before the action tokens in the DiT sequence."""

    tokens: torch.Tensor  # [B, K, D_e]
    token_valid: torch.Tensor  # [B, K] bool, True = readable as a self-attention key
    time_range: torch.Tensor  # [B, K, 2] seconds relative to the fast observation time, <= 0
    token_type: torch.Tensor  # [B, K] long, index in the framework's fast-token type table, >= 0

    @classmethod
    def concat(cls, parts: list["FastTokens"]) -> "FastTokens":
        """Join the tokens of several encoders along the token axis."""
        return cls(
            tokens=torch.cat([p.tokens for p in parts], dim=1),
            token_valid=torch.cat([p.token_valid for p in parts], dim=1),
            time_range=torch.cat([p.time_range for p in parts], dim=1),
            token_type=torch.cat([p.token_type for p in parts], dim=1),
        )

    def repeat_batch(self, k: int) -> "FastTokens":
        """Repeat every sample k times along the batch."""
        return FastTokens(
            tokens=self.tokens.repeat(k, 1, 1),
            token_valid=self.token_valid.repeat(k, 1),
            time_range=self.time_range.repeat(k, 1, 1),
            token_type=self.token_type.repeat(k, 1),
        )


@dataclass
class SensorWindow:
    """Causal history window of one sensor stream, cut at the fast observation time."""

    values: torch.Tensor  # [B, T, C]
    relative_time: torch.Tensor  # [B, T] seconds relative to the observation time, <= 0
    sample_valid: torch.Tensor  # [B, T] bool
    channel_valid: torch.Tensor  # [B, T, C] bool; a zero force is a valid reading, a missing sensor is not


@dataclass
class TargetPoint:
    """A point the gripper should reach at the goal time t_g (a gripper target, not an object location).

    `frame` is "base" for 3D points in the robot base frame (meters), "camera" for 3D points in the main camera's
    frame at the observation (meters, fixed Harness slots), or a camera name for 2D points in Qwen's 0-1000 relative
    image coordinates. A 3D point is a position (x, y, z) or, in the fixed Harness slots, a pose
    (x, y, z, roll, pitch, yaw) with angles in degrees and R = Rz(yaw) Ry(pitch) Rx(roll).
    """

    coords: tuple[float, ...]  # (x, y, z[, roll, pitch, yaw]) in meters and degrees, or (u, v) in [0, 1000]
    frame: str = "base"
    render: str = "text"  # "text": written in the prompt; "mark": drawn on the trace image
    label: str | None = None  # optional arm name written with the point ("left", "right"); None writes none


@dataclass
class HarnessConditions:
    """External conditions of one sample; the upper-level Harness may replace any field at any time.

    Every field is optional; a missing field means the condition is absent.
    """

    subtask: str | None = None
    goal_image: Image.Image | None = None
    points: list[TargetPoint] = field(default_factory=list)
    trace_2d: np.ndarray | None = None  # [N, 2] main-camera gripper path, 0-1000 coordinates, ordered in time
    arms: list[str | None] | None = None  # fixed slots (Harness v1): this embodiment's arms; None: harness.slot_arms
    pose_frame: str | None = None  # fixed slots: this sample's 3D pose frame (base | camera); None: harness.pose_frame
    version: int = 0
    source: str = "annotation"  # "annotation" | "harness" | "human"
    metadata: dict = field(default_factory=dict)  # episode metadata; absent fields write null


@dataclass
class HarnessLabels:
    """Keep segment-end targets separate from supplied values, with per-condition valid/given batch masks."""

    point_3d: torch.Tensor | None = None  # [B, 3], base frame, meters
    point_2d: torch.Tensor | None = None  # [B, 2], main camera, [0, 1]
    trace_2d: torch.Tensor | None = None  # [B, N, 2], main camera, [0, 1]
    subtask: torch.Tensor | None = None  # [B, D_s], frozen sentence-encoder embedding, precomputed
    goal_image: torch.Tensor | None = None  # [B, D_g], frozen vision-encoder feature, precomputed
    valid: dict[str, torch.Tensor] = field(default_factory=dict)  # condition name -> [B] bool, target available
    given: dict[str, torch.Tensor] = field(default_factory=dict)  # condition name -> [B] bool, condition in input
    given_values: dict[str, torch.Tensor] = field(default_factory=dict)  # condition -> [B, *shape], label-space input


@dataclass
class AuxLabels:
    """Training-only auxiliary targets; each head has values and an explicit per-sample validity mask."""

    values: dict[str, torch.Tensor]  # regression: float32 [B, *shape]; CE: long [B]; time/normalization: data-defined
    valid: dict[str, torch.Tensor]  # head name -> [B] bool; False rows carry zero padding


@dataclass
class HarnessReadout:
    """What the Harness tokens say the goal is; published with each context for the Harness to inspect."""

    point_3d: torch.Tensor | None = None  # [B, 3]
    point_2d: torch.Tensor | None = None  # [B, 2]
    trace_2d: torch.Tensor | None = None  # [B, N, 2]
    subtask: torch.Tensor | None = None  # [B, D_s]; the caller compares it with candidate subtasks
    goal_image: torch.Tensor | None = None  # [B, D_g]; the caller compares it with candidate goal images
    context_version: int = 0


@dataclass
class ICLDemo:
    """One slow-side demonstration, independent of Harness conditions and execution memory.

    Components:
        frames: Time-ordered image frames.
        source: Demonstration origin; optional text, times and actions describe the same sequence.
    """

    frames: list[Image.Image]  # T frames in chronological order
    source: str  # "robot" | "human" | "video"
    instruction: str | None = None  # optional demonstration instruction
    frame_times: np.ndarray | None = None  # [T] float seconds relative to the demonstration start
    actions: np.ndarray | None = None  # [T, A] normalized floating-point actions in [-1, 1]


@dataclass
class ViewGeometry:
    """Camera geometry of one sample's views relative to the frame its actions are in (action_model.frame_flag and
    action_model.camera_pe); built by modules/camera_geometry.view_geometry for training and inference.

    Components:
        poses: [V, 4, 4] float32 extrinsic E_j of view j, x_cam = E_j @ x_action, translation in meters, camera j in
            forward/left/up axes (not optical axes; modules/camera_geometry.py); identity at invalid views.
        valid: [V] bool, whether view j has an extrinsic.
        main: Index of the main camera among the views (its pose is the subgoal image's), or None.
        flag: 0 the actions are in a camera frame, 1 a base frame with a valid extrinsic, 2 a base frame without.
    """

    poses: np.ndarray
    valid: np.ndarray
    main: int | None
    flag: int


@dataclass
class SlowObservation:
    """Inputs of one slow-branch refresh."""

    images: list[list[Image.Image | list[Image.Image]]]  # B x views; a view may be a causal video clip
    instructions: list[str]  # B task instructions
    state: np.ndarray | None = None  # [B, S] normalized state snapshot written into the prompt (state modes A, B)
    harness: list[HarnessConditions] | None = None
    obs_time: float | None = None
    instruction_version: int = 0
    condition_version: int = 0
    icl_demos: list[list[ICLDemo]] | None = None  # B demonstration lists; None when no sample supplies demonstrations
    # B ViewGeometry aligned with `images` (frame flag, camera_pe); None (or a None row): the request default
    geometry: list[ViewGeometry | None] | None = None
    video_metadata: list[dict | None] | None = None  # source fps and sampled frame indices, per sample
    sparse_history: list[dict | None] | None = None  # still RGB images and control-step indices, per sample


@dataclass
class FastObservation:
    """Inputs of one action-expert call."""

    state: torch.Tensor | None = None  # [B, W, S] normalized state window ending at obs_time (state modes B, C)
    state_relative_time: torch.Tensor | None = None  # [B, W] seconds, <= 0
    state_valid: torch.Tensor | None = None  # [B, W] bool, True = observed sample, False = padding (modes B, C)
    sensors: dict[str, SensorWindow] = field(default_factory=dict)
    obs_time: float | None = None


@dataclass
class ActionChunk:
    """One action chunk produced by `act`."""

    actions: torch.Tensor  # [B, H, A]
    normalized: bool = True  # True: model space [-1, 1]; False: physical units
    start_time: float | None = None
    action_dt: float | None = None  # seconds between consecutive actions
    instruction_version: int = 0
    context_version: int = 0
    condition_version: int = 0
    # Denoising-acceleration readout (AlphaVLA.set_denoise_readout); None while it is off
    accel: torch.Tensor | None = None  # [B] float32, higher = less confident
    denoise_path: torch.Tensor | None = None  # [B, T+1, W, A] Euler iterates of the executed window W, noise first
