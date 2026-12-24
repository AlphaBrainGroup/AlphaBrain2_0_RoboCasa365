"""SequencePolicy: closed-loop inference of AlphaVLA under the step-memory protocol (memory contract v1, section 6).

One instance drives one environment (batch 1); every simulator worker uses the same calls:

    policy.reset()                               # episode start: memory back to W0, control-step position 0
    policy.demo(images, instruction, state)      # optional demonstration frames, one control step each
    result = policy.act(images, instruction, state, seed=None)
    execute result.actions[:policy.execute_steps], observe, act again ...

reset() is reset_memory(1). demo() is write_memory_step: one DiT pass over zero actions at memory.demo_time, which
writes the registers and is committed, as the demonstration steps of a training sequence. act() encodes the frame
exactly as the training sequence path does (AlphaVLA._sequence_inputs: camera frames as given, no resize; the state
normalized with the checkpoint's q01/q99 statistics, as the prompt snapshot in state modes A and B and as a
one-sample fast window in modes B and C) and calls AlphaVLA.act: framework.num_inference_steps Euler rounds, each
round begin_step/end_step with only the last round committed (memory.denoise_commit: last), the step position
advancing by one per control step. The memory state stays in the model between calls, so it carries across control
steps until the next reset(). The caller executes framework.execution_horizon actions of every chunk and replans.
With memory.write_source branch (default) the rounds only read and commit nothing; the write branch
(registers and state token, plus the executed actions of the final chunk with write_branch.actions executed)
writes and commits once after them, and demo() is that branch without actions.

A memory-off configuration (framework.memory.enabled: false) takes the same calls: reset() and demo() then change no
state (demo() is skipped), and act() is the plain single-step sampler, the no-memory control on the same path.

A checkpoint with action_model.strict_dim_mask samples only the dimensions the robot has: the caller passes
the embodiment's action_dim_mask() as action_dim_mask, read as BatchPolicy reads it (scripts/v2/infer/action_dims.py),
and construction refuses without it. Without the mask act() calls AlphaVLA.act exactly as before.

reset_every (None by default) also returns the memory to W0 and the position to 0 every that many control steps.
Training cuts episodes into segments of read.sequence.max_steps control steps that never share state, so
reset_every=max_steps reproduces the training segmentation; None keeps one state for the whole episode (contract).

WarmPrior checkpoints also retain the last normalized prediction independently of memory, reusing its unexecuted
T-E forecast on the next act(). reset(), demonstration frames and failed requests clear this preview. The caller still
selects only execute_steps E; action_dim_mask is required for warm sampling even without strict_dim_mask, so unused
model-space action slots cannot become a prior.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from scripts.v2.infer.action_dims import action_dim_rows, strict_action_dims
from scripts.v2.infer.external_conditions import ExternalConditions, supplied
from scripts.v2.infer import warm_prior


@dataclass
class ActResult:
    actions: np.ndarray  # [H, A] native controller commands (denormalized when the model is normalized)
    normalized: np.ndarray  # [H, A] model-space chunk
    position: int  # control-step position (StepInfo.pos) of this call
    seconds: float
    accel: float | None = None  # denoising acceleration of the chunk (AlphaVLA.set_denoise_readout); None while off
    denoise_path: np.ndarray | None = None  # [T+1, W, A] Euler iterates of the executed window, when recorded


def readout_fields(chunk) -> dict:
    """ActResult's accel / denoise_path of a batch-1 ActionChunk; empty while the readout is off."""
    if chunk.accel is None:
        return {}
    path = None if chunk.denoise_path is None else chunk.denoise_path[0].float().cpu().numpy()
    return {"accel": float(chunk.accel[0]), "denoise_path": path}


def _as_chw(image) -> torch.Tensor:
    """uint8 [3, H, W] tensor from an HxWx3 array (or a CHW tensor / PIL image)."""
    if torch.is_tensor(image):
        frame = image
    else:
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError(f"Expected an HxWx3 RGB frame, got {array.shape}")
        frame = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)
    if frame.dtype != torch.uint8 or frame.ndim != 3 or frame.shape[0] != 3:
        raise ValueError(f"Expected a uint8 RGB frame, got {frame.dtype} {tuple(frame.shape)}")
    return frame


class SequencePolicy:
    """Episode-stateful wrapper of an AlphaVLA core for closed-loop control (one environment)."""

    def __init__(
        self,
        core,
        stats: dict | None = None,
        *,
        state_enabled: bool = True,
        state_dim: int | None = None,
        cameras: list[str] | None = None,
        resize_max_pixels: int | None = None,
        reset_every: int | None = None,
        action_dim_mask=None,
        source: str | None = None,
        action_metadata: dict | None = None,
        allow_unverified_goal_frame: bool = False,
    ):
        """
        Args:
            core: AlphaVLA (the .model of AlphaVLADataEngine), in eval mode on its device.
            stats: Native q01/q99 statistics of the checkpoint; None feeds state and returns actions as given (model
                space), which the tests use.
            state_enabled: framework.data_engine_adapter.state.enabled; False sends a zero, invalid state as the
                training processor does.
            state_dim: framework.state.state_dim, the width of the zero state when state_enabled is False.
            cameras: Training camera keys in view order, including the main camera used by external slots.
            resize_max_pixels: None for sequence-trained models (the sequence path feeds native frames); the
                window path's runtime.max_image_pixels for window-trained models.
            reset_every: Control steps per memory segment, None for one segment per episode.
            action_dim_mask: [A] bool action dimensions of the embodiment (its action_dim_mask(), as BatchPolicy
                reads them) or a zero-argument callable returning them. A checkpoint with action_model.strict_dim_mask
                needs them and is refused at construction without; otherwise they are ignored and sampling stays as
                before.
            source: Training source id for main-camera and arm-count overrides of external conditions.
            action_metadata: Trusted embodiment action-frame metadata (eef_delta_frame and optionally
                eef_delta_frame_by_arm); compared through the recipe's frame map when a 3D goal is supplied. Without
                it a 3D goal is refused, unless allow_unverified_goal_frame.
            allow_unverified_goal_frame: Accept 3D goals whose action frame cannot be established (logged once per
                reason). Off by default.
        """
        if reset_every is not None and reset_every <= 0:
            raise ValueError("reset_every must be positive or None")
        self.action_dims = strict_action_dims(getattr(core, "action_model", None), action_dim_mask)  # [A] or None
        self.core = core
        from inference_support.dataloader.action_space import check_statistics

        if stats is not None:
            check_statistics(stats, None)  # Delta slot checkpoints use BatchPolicy.
        self.stats = stats
        self.state_enabled = state_enabled
        self.state_dim = state_dim
        self.cameras = list(cameras) if cameras else None
        self.resize_max_pixels = resize_max_pixels
        self.reset_every = reset_every
        self.external_conditions = ExternalConditions(
            core,
            self.cameras,
            cfg=getattr(core, "config", None),
            source=source,
            action_metadata=action_metadata,
            allow_unverified_goal_frame=allow_unverified_goal_frame,
        )
        self.position = 0
        self.calls = 0
        self._warm_prior_actions = None
        self._warm_prior_execution_steps = None
        self._warm_prior_dimensions = None
        if warm_prior.enabled(core):
            if action_dim_mask is None:
                raise ValueError("WarmPrior needs the embodiment action_dim_mask even without strict_dim_mask")
            self._warm_prior_dimensions = np.asarray(action_dim_mask() if callable(action_dim_mask) else action_dim_mask)
            if (self._warm_prior_dimensions.shape != (int(core.action_model.action_dim),)
                    or self._warm_prior_dimensions.dtype != np.bool_):
                raise ValueError("WarmPrior needs a boolean embodiment action_dim_mask")
            warm_prior.runtime(core)

    @classmethod
    def from_config(
        cls,
        core,
        cfg: dict,
        stats: dict | None,
        reset_every: int | None = None,
        action_dim_mask=None,
        allow_unverified_goal_frame: bool = False,
    ) -> "SequencePolicy":
        """Read the state switch, cameras and image path of the training recipe; action_dim_mask and
        allow_unverified_goal_frame as in __init__."""
        framework = cfg["framework"]
        adapter = framework.get("data_engine_adapter") or {}
        from inference_support.dataloader.action_space import require_defaults

        require_defaults(adapter, "SequencePolicy (use BatchPolicy for delta slot checkpoints)")
        if adapter.get("normalization", "v2") == "data_engine":
            # The per-source statistics of such a checkpoint live in data_engine_normalization/, which this policy
            # never reads: it would feed native states and return normalized actions as commands.
            raise ValueError(
                "A data_engine-normalized checkpoint is evaluated through scripts/v2/eval (batch_policy reads "
                "Normalization.from_checkpoint); SequencePolicy and HarnessPolicy apply V2 statistics only"
            )
        engine = cfg.get("datasets", {}).get("vla_data", {}).get("data_engine") or {}
        overrides = engine.get("overrides") or {}
        sequence = (overrides.get("read") or {}).get("unit", "window") == "sequence"
        max_pixels = None if sequence else (overrides.get("runtime") or {}).get("max_image_pixels")
        if not sequence:
            if max_pixels is None:
                raise ValueError("A window-trained recipe needs data_engine.overrides.runtime.max_image_pixels")
            from inference_support.dataloader import upstream

            upstream.api(engine)  # select the delivery whose resize helpers the window path trained with
        state_enabled = bool((adapter.get("state") or {}).get("enabled", False))
        if state_enabled and stats is None and adapter.get("norm_stats_path"):
            raise ValueError("State evaluation needs the checkpoint's normalization statistics")
        policy = cls(
            core,
            stats,
            state_enabled=state_enabled,
            state_dim=(framework.get("state") or {}).get("state_dim"),
            cameras=engine.get("cameras"),
            resize_max_pixels=max_pixels,
            reset_every=reset_every,
            action_dim_mask=action_dim_mask,
            allow_unverified_goal_frame=allow_unverified_goal_frame,
        )

        policy.external_conditions.settings = adapter.get("harness") or {}
        return policy

    # ------------------------------------------------------------------
    # Properties of the loaded model
    # ------------------------------------------------------------------

    @property
    def memory(self) -> bool:
        return self.core.memory is not None

    @property
    def execute_steps(self) -> int:
        """framework.execution_horizon: actions executed from every chunk before the next act()."""
        return int(self.core.execution_horizon)

    @property
    def horizon(self) -> int:
        return int(self.core.action_horizon)

    @property
    def action_dim(self) -> int:
        return int(self.core.action_model.action_dim)

    @property
    def denoising_steps(self) -> int:
        return int(self.core.action_model.num_inference_timesteps)

    # ------------------------------------------------------------------
    # Episode protocol
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Start an episode: memory to W0 (reset_memory(1)), position 0."""
        self.core.reset_memory(1)
        self.position = 0
        self.calls = 0
        self._warm_prior_actions = None
        self._warm_prior_execution_steps = None

    def demo(self, images, instruction: str, state=None) -> bool:
        """Write one demonstration frame into memory (registers only, committed); False without memory."""
        if warm_prior.enabled(self.core):
            self._warm_prior_actions = None
            self._warm_prior_execution_steps = None
        if not self.memory:
            return False
        return self.demo_inputs(*self.observation(images, instruction, state))

    def act(
        self,
        images,
        instruction: str,
        state=None,
        seed: int | None = None,
        *,
        points=None,
        goal_image=None,
        goal_image_camera=None,
    ) -> ActResult:
        """One control step: encode the frame, sample a chunk carrying the memory state, advance the position."""
        started = time.monotonic()
        try:
            slow_obs, fast_obs = self.observation(
                images,
                instruction,
                state,
                points=points,
                goal_image=goal_image,
                goal_image_camera=goal_image_camera,
            )
        except BaseException:
            if warm_prior.enabled(self.core):
                self._warm_prior_actions = None
                self._warm_prior_execution_steps = None
            raise
        return self.act_inputs(slow_obs, fast_obs, seed, started)

    def demo_inputs(self, slow_obs, fast_obs) -> bool:
        """demo() on model-ready inputs (SlowObservation, FastObservation of batch 1)."""
        if warm_prior.enabled(self.core):
            self._warm_prior_actions = None
            self._warm_prior_execution_steps = None
        if not self.memory:
            return False
        self._segment()
        with torch.inference_mode():
            self.core.write_memory_step(self.core.encode_context(slow_obs), fast_obs)
        self.position += 1
        return True

    def act_inputs(self, slow_obs, fast_obs, seed: int | None = None, started: float | None = None) -> ActResult:
        try:
            return self._act_inputs(slow_obs, fast_obs, seed, started)
        except BaseException:
            if warm_prior.enabled(self.core):
                self._warm_prior_actions = None
                self._warm_prior_execution_steps = None
            raise

    def _act_inputs(self, slow_obs, fast_obs, seed: int | None = None, started: float | None = None) -> ActResult:
        """act() on model-ready inputs (SlowObservation, FastObservation of batch 1)."""
        started = time.monotonic() if started is None else started
        self._segment()
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        position = self.position
        with torch.inference_mode():
            chunk = self.core.act(self.core.encode_context(slow_obs), fast_obs, **self.sample_options())
        normalized = chunk.actions[0].float().cpu().numpy()  # [H, A]
        pending = None
        if warm_prior.enabled(self.core):
            if not np.isfinite(normalized).all():
                raise ValueError("Model returned non-finite WarmPrior actions")
            pending = normalized.copy()  # the normalizer may modify its input in place
        if self.stats is not None:
            from inference_support.dataloader.normalization import denormalize_action

            actions = denormalize_action(normalized, self.stats)
        else:
            actions = normalized
        self.position += 1
        self.calls += 1
        result = ActResult(
            actions=actions,
            normalized=normalized,
            position=position,
            seconds=time.monotonic() - started,
            **readout_fields(chunk),
        )
        if pending is not None:
            if not np.isfinite(actions).all():
                raise ValueError("Native WarmPrior actions are non-finite")
            available = self.execute_steps < self.horizon
            self._warm_prior_actions = pending if available else None
            self._warm_prior_execution_steps = self.execute_steps if available else None
        return result

    def sample_options(self) -> dict:
        """AlphaVLA.act's action_dim_mask [1, A] for a strict-mask checkpoint; empty otherwise (the call as before)."""
        options = {} if self.action_dims is None else {
            "action_dim_mask": action_dim_rows(self.action_dims, 1, self.core.device)}
        if warm_prior.enabled(self.core):
            execution, count = warm_prior.runtime(self.core)
            options.update(warm_prior.preview_options(
                self.core, [self._warm_prior_actions], [self._warm_prior_execution_steps], [count],
                self._warm_prior_dimensions, device=self.core.device, dtype=torch.float32))
        return options

    def memory_state(self) -> dict | None:
        """Detached copy of the episode memory ({"step", "blocks"}), None without memory."""
        if not self.memory:
            return None
        state = self.core.memory_state()
        blocks = {b: {n: v.detach().clone() for n, v in s.items()} for b, s in state["blocks"].items()}
        return {"step": state["step"], "blocks": blocks}

    def load_memory_state(self, state: dict) -> None:
        """Resume an episode from a memory_state() export."""
        self.core.load_memory_state(state)
        self.position = int(state["step"])
        # Memory exports do not acknowledge which physical actions were executed. Start the preview cold.
        self._warm_prior_actions = None
        self._warm_prior_execution_steps = None

    def _segment(self) -> None:
        if self.reset_every is not None and self.position >= self.reset_every:
            self.core.reset_memory(1)
            self.position = 0

    # ------------------------------------------------------------------
    # Inputs, as AlphaVLA._sequence_inputs builds them in training
    # ------------------------------------------------------------------

    def observation(
        self,
        images,
        instruction: str,
        state=None,
        *,
        points=None,
        goal_image=None,
        goal_image_camera=None,
    ):
        """(SlowObservation, FastObservation) of one frame, batch 1.

        Args:
            images: One RGB frame per camera, in the training camera order: HxWx3 uint8 arrays (or uint8 CHW).
            instruction: Task text; the model applies framework.prompt_template.
            state: Native state vector, or None for no state (zero and invalid, as a demonstration step without
                state in training). With stats None the state is taken as already normalized.
            points: Optional TargetPoint mappings (coords, frame, label); 2D [2] in [0, 1000) main-image
                coordinates or rot6d pose [9] in the base/camera action frame. [] is equivalent to None.
            goal_image: Optional RGB goal frame, processed with the same resize path as observations.
            goal_image_camera: Training main-camera key; required with goal_image.
        """
        from alphamodel.model.framework.alphavla import _frame
        from alphamodel.model.interfaces import FastObservation, SlowObservation

        if self.cameras is not None and len(images) != len(self.cameras):
            raise ValueError(f"Expected {len(self.cameras)} camera frames ({self.cameras}), got {len(images)}")
        frames = [_as_chw(image) for image in images]
        frames = self._resize_frames(frames)
        views = [_frame(frame) for frame in frames]
        normalized, valid = self._state(state)
        snapshot = None
        if self.core.state_mode in ("A", "B") and (valid or self.resize_max_pixels is None):
            # The sequence processor always sends a state (zero when absent); the window processor only when on.
            snapshot = normalized[None]
        slow_obs = SlowObservation(images=[views], instructions=[instruction], state=snapshot)
        spatial = dict(points=points, goal_image=goal_image, goal_image_camera=goal_image_camera)
        if supplied(spatial):  # absent, null and points=[] never reach the validator: slow_obs stays as before
            slow_obs.harness = [self.external_conditions.prepare(spatial, views, self._resize_frames)]
        fast_obs = FastObservation()
        if self.core.state_encoder is not None:
            device = self.core.device
            fast_obs = FastObservation(
                state=torch.as_tensor(normalized, dtype=torch.float32, device=device)[None, None],  # [1, 1, D_s]
                state_relative_time=torch.zeros(1, 1, dtype=torch.float32, device=device),
                state_valid=torch.full((1, 1), valid, dtype=torch.bool, device=device),
            )
        return slow_obs, fast_obs

    def _resize_frames(self, frames):
        """Resize uint8 frames [3,H,W] exactly as this policy's observations."""
        if self.resize_max_pixels is None:
            return frames
        from inference_support.dataloader.images import bounded_image_size, resize_like_training

        sizes = [bounded_image_size(f.shape[1], f.shape[2], self.resize_max_pixels) for f in frames]
        return resize_like_training(frames, sizes, False)

    def _state(self, state) -> tuple[np.ndarray, bool]:
        """Normalized float32 state and its validity, as the training processor produces them."""
        if state is None or not self.state_enabled:
            if not self.state_dim:
                raise ValueError("A zero state needs framework.state.state_dim")
            return np.zeros(self.state_dim, dtype=np.float32), False
        state = np.asarray(state, dtype=np.float32)
        if self.state_dim and state.shape != (self.state_dim,):
            raise ValueError(f"Expected a native state of width {self.state_dim}, got {state.shape}")
        if self.stats is None:
            return state, True
        from inference_support.dataloader.normalization import normalize

        return normalize(state, self.stats, "state"), True
