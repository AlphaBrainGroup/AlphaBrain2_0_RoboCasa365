"""Batch V2 inference.

BatchPolicy serves formal checkpoints to benchmark workers: one model call per batch of sessions, one session per
episode. Inputs: predict_action(examples=[...]), one wire request per session (session, seed, episode_start,
instruction, images, state, optional subtask_text and spatial conditions, optional demo). Outputs: action requests
{"actions": native [B, H, A_native]} (plus "subtasks" on the autoregressive answer route, plus "reports" when the
requests ask with report true, see below); demonstration requests
(demo true) {"written": True, "positions": [B] step positions written at} (plus "subtasks"), or {"written": False,
"reason": str} for a policy without memory.

With framework.memory every session keeps its own memory state, W0 at episode_start; a call stacks the batch's
states into the model's memory rows, runs one control step and splits the committed state back per row, and each
session's step position advances by one. An action request samples one chunk (StepInfo kind EXEC). A demonstration
request is AlphaVLA.write_memory_step per row (kind DEMO, the row's own position): the frame is encoded as an action
request's, then the demonstration write pass (with memory.write_source branch: the write branch without actions) is
committed, as training's sequence forward commits a demonstration step. It samples nothing, draws no noise from the
session's generator and returns no actions. A batch is all demonstration requests or none; a policy without memory
only opens or checks the sessions of demonstration requests.

prompt_only_context (off by default; server_policy.py --prompt-only-context, evaluation option
prompt_only_context=true): a model on the autoregressive answer route generates no subtask and appends no answer on
either request kind; the DiT reads the prompt alone (AlphaVLA.encode_prompt_context), as training reads a row without
a subtask annotation. Requests then may not carry subtask_text and replies carry no "subtasks". Other models encode
the prompt alone already, so the switch changes nothing for them. Off, every path is as before.

Query reports (off unless requested): an action request with
report true gets one entry of "reports" [B]: {subtask, subtask_source, subtask_used, denoising_steps,
execution_horizon}. subtask is the text this query generated, null when it generated none; subtask_source says why:
"generated", "external" (the request's subtask_text), "cached" (the session's previous answer, still fresh) or
"disabled" (prompt_only_context, or a model without the autoregressive answer route); subtask_used is the text the DiT
read. A batch is all report requests or none; without them the reply is as before.

gripper_invert ("auto" by default; server_policy.py --gripper-invert, evaluation option gripper_invert=on|off):
whether the model's action gripper is negated back before denormalizing (Normalization.set_gripper_invert). auto reads
framework.data_engine_adapter.gripper_action_invert from the checkpoint's recipe, so a checkpoint trained without it,
and every older one, is served as before.

WarmPrior-Preview keeps each session's previous full prediction in normalized model space on CPU, independently of
memory. Only execution length E is selected; the next source reuses all T-E forecast actions, with invalid embodiment
dimensions masked. Warm checkpoints require warm_prior_step (query index, starting at zero) to reject lost/replayed
responses, and may receive warm_prior_execution_steps when the simulator executes another E. episode_start clears the
preview; failed requests and demonstration frames invalidate it. The candidate prediction is copied before any action
conversion and published only after the complete native reply validates. Off, wire fields and numerical calls stay as
before.
"""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from inference_support.dataloader import upstream
from inference_support.dataloader.gripper_invert import names as gripper_names
from scripts.v2.eval import benchmarks
from scripts.v2.eval.embodiments.normalization import training_contract

from . import loading
from .action_dims import action_dim_rows, strict_action_dims
from .external_conditions import ExternalConditions, supplied
from . import warm_prior

# Numerical/model modules load at use sites; DataLoader imports must also follow upstream.api's version selection.
NOT_WRITTEN = "the policy has no memory module; demonstration frames are not written"  # demo result without memory


@dataclass
class _Episode:
    seed: int
    generator: object
    position: int = 0
    memory: dict | None = None
    subtask: str | None = None
    instruction: str | None = None
    since: int = 0
    subtask_demo: bool = False  # the cached subtask came from a demonstration request
    warm_prior_actions: object = None  # CPU normalized full prediction; published only after successful decoding
    warm_prior_execution_steps: int | None = None  # actions actually scheduled from that prediction
    warm_prior_request_execution: int | None = None
    warm_prior_request_count: int | None = None


def report_batch(examples) -> bool:
    """Whether a batch's action requests ask for query reports (example report true): all of them or none."""
    flags = []
    for example in examples:
        report = example.get("report")
        if report is not None and not isinstance(report, bool):
            raise ValueError("report must be bool or None")
        flags.append(bool(report))
    if any(flags) and not all(flags):
        raise ValueError("A batch must be all report requests (report true) or none")
    return flags[0]


def demonstration_batch(examples) -> bool:
    """Whether a batch holds demonstration requests (example demo true): all of them or none, else ValueError.

    A missing or null demo is false; any other non-bool value is refused.
    """
    flags = []
    for example in examples:
        demo = example.get("demo")
        if demo is not None and not isinstance(demo, bool):
            raise ValueError("demo must be bool or None")
        flags.append(bool(demo))
    if any(flags) and not all(flags):
        raise ValueError("A batch must be all demonstration requests (demo true) or none")
    return flags[0]


class BatchPolicy:
    prompt_only_context = False  # the instance's switch (__init__); policies assembled without __init__ keep it off

    def __init__(
        self,
        checkpoint,
        *,
        config=None,
        build_report=None,
        benchmark,
        normalization_stats=None,
        device="cuda",
        camera_roles=None,
        allow_unverified_goal_frame=False,
        prompt_only_context=False,
        gripper_invert="auto",
    ):
        """allow_unverified_goal_frame: accept external 3D goal poses even when the checkpoint's action frame cannot
        be established (see scripts/v2/infer/external_conditions.py); off by default, such poses are refused.
        prompt_only_context: the DiT reads the prompt alone, no subtask answer (module docstring); off by default.
        gripper_invert: auto, on or off (module docstring)."""
        if not isinstance(prompt_only_context, bool):
            raise ValueError("prompt_only_context must be bool")
        embodiment_module = benchmarks.load_embodiment(benchmark)
        import torch

        self.checkpoint = Path(checkpoint).resolve()
        config = config or self.checkpoint.parent.parent / "config.effective.json"
        self.report_path = (
            Path(build_report).expanduser().resolve()
            if build_report is not None
            else self.checkpoint.parent.parent / "build_report.json"
        )
        if not self.report_path.is_file():
            raise ValueError(f"Missing run build_report.json: {self.report_path}")
        self.report = json.loads(self.report_path.read_text(encoding="utf-8"))
        select_embodiment = getattr(embodiment_module, "select_embodiment", None)
        embodiment_type = select_embodiment(self.report) if select_embodiment else embodiment_module.Embodiment
        self.benchmark, self.camera_roles = benchmark, camera_roles
        overrides = (
            ()
            if str(config).lower().endswith(".json")
            else ("checkpoint.init_weights=null", "checkpoint.resume_from=null")
        )
        self.loaded = loading.load_model(config, self.checkpoint, device=device, overrides=overrides)
        self.core, self.cfg = self.loaded.core, self.loaded.cfg
        self.contract = training_contract(
            self.cfg,
            self.report,
            native_action_dim=embodiment_type.native_action_dim,
            native_state_dim=embodiment_type.native_state_dim,
            native_representation=embodiment_type.native_representation,
        )
        upstream.api(self.cfg["datasets"]["vla_data"]["data_engine"])
        framework = self.cfg.get("framework", {})
        harness = framework.get("harness", {})
        supervision = framework.get("subtask_supervision", {})
        autoregressive = supervision.get("autoregressive", {})
        self.harness = supervision.get("mode") == "autoregressive" and bool(
            autoregressive.get("dit_reads_answer", False)
        )
        if self.harness and not callable(getattr(self.core, "encode_context_with_subtask", None)):
            raise ValueError("Harness checkpoint lacks encode_context_with_subtask")
        refresh_seconds = harness.get("subtask_refresh_seconds", 1.0)
        self.harness_refresh = (
            None
            if refresh_seconds is None
            else max(
                1,
                round(
                    float(refresh_seconds)
                    * embodiment_type.control_hz
                    / int(self.contract["execution_horizon"])
                ),
            )
        )
        embodiment_options = {}
        if getattr(embodiment_type, "accepts_native_state", False):
            embodiment_options["delta_action_mask"] = framework.get("data_engine_adapter", {}).get("delta_action_mask")
            embodiment_options["checkpoint"] = self.checkpoint
        self.embodiment = embodiment_type(
            int(self.core.action_model.action_dim),
            representation=self.contract["representation"],
            cameras=self.contract["cameras"],
            camera_policy=self.contract["camera_policy"],
            camera_roles=camera_roles,
            **embodiment_options,
        )
        self.normalizer = embodiment_module.normalization(
            self.cfg, self.checkpoint, self.report, self.contract, normalization_stats=normalization_stats
        )
        set_gripper_invert = getattr(self.normalizer, "set_gripper_invert", None)
        if set_gripper_invert is not None:
            set_gripper_invert(self.cfg, gripper_invert)
        elif gripper_invert != "auto" or gripper_names(self.cfg["framework"].get("data_engine_adapter")):
            raise ValueError(f"{type(self.normalizer).__name__} does not implement the gripper flip")
        self.external_conditions = ExternalConditions(
            self.core,
            self.embodiment.camera_order,
            cfg=self.cfg,
            source=self.normalizer.info.get("source"),
            action_metadata=getattr(self.normalizer, "action_metadata", None),
            allow_unverified_goal_frame=allow_unverified_goal_frame,
        )
        self.device = torch.device(device)
        self.episodes = {}
        self._initial_memory = None
        if self.core.memory is not None:
            self.core.memory.reset(1)
            state = self.core.memory.memory_state()
            self._initial_memory = {
                block: {name: value.detach().clone() for name, value in tensors.items()}
                for block, tensors in state.items()
            }
        self.prompt_only_context = prompt_only_context
        self.metadata = self._metadata(benchmark)
        if allow_unverified_goal_frame:
            self.metadata["allow_unverified_goal_frame"] = True  # absent by default: metadata stays as before
        if prompt_only_context:
            self.metadata["prompt_only_context"] = True  # absent by default, as above

    def _metadata(self, benchmark):
        value = dict(
            policy_backend="v2",
            benchmark=benchmark,
            **self.embodiment.metadata,
            model_action_dim=int(self.core.action_model.action_dim),
            action_horizon=int(self.core.action_horizon),
            execution_horizon=int(self.core.execution_horizon),
            checkpoint=str(self.checkpoint),
            checkpoint_update=self.loaded.info.get("checkpoint_update"),
            build_report=str(self.report_path),
            normalization=self.normalizer.info,
            resolved_loading_config=self.contract,
            memory=self.core.memory is not None,
            denoising_steps=int(self.core.action_model.num_inference_timesteps),
            harness=self.harness,
            subtask_refresh_calls=self.harness_refresh if self.harness else None,
        )
        settings = warm_prior.metadata(self.core, self.report.get("effective_model_config") or self.cfg["framework"])
        if settings is not None:
            value["warm_prior"] = settings
        return value

    @property
    def memory(self):
        return self.core.memory is not None

    def _episode(self, example):
        import torch

        session, seed, start = example.get("session"), example.get("seed"), example.get("episode_start")
        if not isinstance(session, str) or not session:
            raise ValueError("session must be a nonempty string")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        if not isinstance(start, bool):
            raise ValueError("episode_start must be bool")
        if start:
            self.episodes[session] = _Episode(seed, torch.Generator(device=self.device).manual_seed(seed))
        episode = self.episodes.get(session)
        if episode is None or episode.seed != seed:
            raise ValueError(f"Session {session!r} has no episode with seed {seed}; send episode_start first")
        return episode

    def _observations(self, examples):
        """Convert wire observations into the model's slow/fast batches."""
        if self.contract.get('observation_history') is not None:
            from .observation_history import observations
            return observations(self, examples)
        import numpy as np
        import torch

        from alphamodel.model.framework.alphavla import _frame
        from alphamodel.model.interfaces import FastObservation, SlowObservation
        from scripts.v2.infer.sequence_policy import _as_chw

        images, states, valid, instructions = [], [], [], []
        for example in examples:
            instruction = example.get("instruction")
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("instruction must be a nonempty string")
            views = self.embodiment.images(example.get("images"))
            if not views:
                raise ValueError("images must contain at least one camera frame")
            frames = [_as_chw(image) for image in views]
            frames = self._resize_frames(frames)
            frames = [_frame(frame) for frame in frames]
            images.append(frames)
            instructions.append(instruction)
            native, mask = self.embodiment.state(example.get("state"))
            native, mask = np.asarray(native, dtype=np.float32), np.asarray(mask, dtype=bool)
            if self.contract["state_enabled"]:
                normalized = np.asarray(self.normalizer.state(native, mask), dtype=np.float32)
            else:
                normalized = np.zeros_like(native, dtype=np.float32)
                mask = np.zeros_like(mask, dtype=bool)
            normalized[~mask] = 0
            states.append(normalized)
            sparse = self.contract["normalization"] == "data_engine" or self.contract.get("slot_map") is not None
            valid.append(bool(mask.any()) if sparse else bool(mask.all()))
        state_values = np.stack(states)
        slow_state = (
            state_values if self.contract["state_enabled"] and self.contract["state_mode"] in ("A", "B") else None
        )
        slow = SlowObservation(images=images, instructions=instructions, state=slow_state)
        state = torch.as_tensor(state_values, dtype=torch.float32, device=self.device)[:, None]
        state_valid = torch.as_tensor(valid, dtype=torch.bool, device=self.device)[:, None]
        if not self.contract["state_enabled"] or self.contract["state_mode"] == "A":
            state, state_valid = torch.zeros_like(state), torch.zeros_like(state_valid)
        fast = FastObservation(
            state=state, state_relative_time=torch.zeros(len(examples), 1, device=self.device), state_valid=state_valid
        )
        return slow, fast

    def _resize_frames(self, frames):
        if self.contract["unit"] == "sequence" or self.contract["max_image_pixels"] is None:
            return frames
        from inference_support.dataloader.images import bounded_image_size, resize_like_training

        limit = self.contract["max_image_pixels"]
        image_resize = self.contract.get("image_resize")
        if image_resize is None:
            sizes = [bounded_image_size(*frame.shape[-2:], limit) for frame in frames]
            return resize_like_training(frames, sizes, False)
        from data_engine.loading.batching.image_resize import output_image_size

        sizes = [output_image_size(*frame.shape[-2:], limit, image_resize) for frame in frames]
        return resize_like_training(frames, sizes, False, image_resize["interpolation"], patch_aligned=True)

    def _load_memory(self, episodes):
        """Stack the sessions' stored states (W0 for a session without a step yet) into the memory rows, batch order."""
        import torch

        memory = self.core.memory
        rows = [self._initial_memory if e.memory is None else e.memory for e in episodes]
        memory.reset(len(rows))
        memory.load_memory_state(
            {
                block: {name: torch.cat([row[block][name] for row in rows]) for name in rows[0][block]}
                for block in rows[0]
            }
        )

    def _store_memory(self, episodes):
        """Split the committed memory state back into the sessions: row r [1, ...] of every tensor to episodes[r]."""
        state = self.core.memory.memory_state()
        for row, episode in enumerate(episodes):
            episode.memory = {
                block: {name: value[row : row + 1].detach().clone() for name, value in tensors.items()}
                for block, tensors in state.items()
            }

    def _sample(self, context, fast, episodes):
        import torch

        from alphamodel.model.modules.memory import EXEC, StepInfo

        model, memory = self.core, self.core.memory
        feature = next((value for value in context.layer_features if value is not None), None)
        dtype = feature.dtype if feature is not None else torch.float32
        shape = (model.action_horizon, model.action_model.action_dim)
        medoid_k = int(os.environ.get("ROBOCASA_MEDOID_K", "5"))
        medoid_horizon = int(os.environ.get("ROBOCASA_MEDOID_HORIZON", "15"))
        step = None
        if memory is not None:
            self._load_memory(episodes)
            step = StepInfo.uniform(EXEC, torch.as_tensor([e.position for e in episodes], device=self.device))
        fast_tokens = model._encode_fast(fast)
        options = {}
        if warm_prior.enabled(model):
            options.update(warm_prior.preview_options(
                model, [e.warm_prior_actions for e in episodes],
                [e.warm_prior_execution_steps for e in episodes],
                [e.warm_prior_request_count for e in episodes], self.embodiment.action_dim_mask(),
                device=self.device, dtype=dtype))
        # A strict checkpoint samples only the dimensions each row's robot has; the head refuses without
        # them. Every row here is the same embodiment: [A] -> [B, A]. Without the mask nothing is read or passed.
        dims = action_dim_rows(
            strict_action_dims(model.action_model, lambda: self.embodiment.action_dim_mask()), len(episodes), self.device
        )
        if dims is not None:
            options["action_dim_mask"] = dims
        autocast = (
            torch.autocast("cuda", dtype=torch.float32) if self.device.type == "cuda" else contextlib.nullcontext()
        )
        if medoid_k > 1 and memory is None:
            if not getattr(self, "_medoid_logged", False):
                print(f"[medoid] parallel batched enabled: K={medoid_k}, horizon={medoid_horizon}", flush=True)
                self._medoid_logged = True
            bsz = len(episodes)
            noises = [
                torch.stack(
                    [torch.randn(shape, generator=episode.generator, device=self.device, dtype=dtype) for episode in episodes]
                )
                for _ in range(medoid_k)
            ]
            # Tile context, fast_tokens, and per-row options along batch axis to run all K trajectories in one pass.
            noise_batched = torch.cat(noises, dim=0)
            ctx_batched = context.repeat_batch(medoid_k)
            fast_batched = None if fast_tokens is None else fast_tokens.repeat_batch(medoid_k)
            opts_batched = {
                k: (v.repeat(medoid_k, *([1] * (v.ndim - 1))) if torch.is_tensor(v) else v)
                for k, v in options.items()
            }
            with autocast:
                cand_batched = model.action_model.sample(
                    ctx_batched,
                    fast_batched,
                    memory=None,
                    noise=noise_batched,
                    plugins=model.dit_plugins,
                    memory_step=None,
                    commit_every_round=False,
                    **opts_batched,
                )
            candidates = cand_batched.reshape(medoid_k, bsz, *cand_batched.shape[1:])
            h = min(medoid_horizon, candidates.shape[2])
            flat = candidates[:, :, :h, :].float().permute(1, 0, 2, 3).reshape(bsz, medoid_k, -1)
            dists = torch.cdist(flat, flat, p=2)
            best_idx = dists.sum(dim=-1).argmin(dim=-1)
            batch_idx = torch.arange(bsz, device=candidates.device)
            actions = candidates[best_idx, batch_idx]
        else:
            noise = torch.stack(
                [torch.randn(shape, generator=episode.generator, device=self.device, dtype=dtype) for episode in episodes]
            )
            with autocast:
                actions = model.action_model.sample(
                    context,
                    fast_tokens,
                    memory=memory,
                    noise=noise,
                    plugins=model.dit_plugins,
                    memory_step=step,
                    commit_every_round=(memory is not None and model.memory_cfg.denoise_commit == "every"),
                    **options,
                )
        if memory is not None:
            self._store_memory(episodes)
        return actions

    def _write_demonstration(self, context, fast, episodes):
        """AlphaVLA.write_memory_step on the batch's sessions, each row at its session's position; returns those [B].

        The same pass as write_memory_step (scripts/v2/infer/sequence_policy.py demo() calls it): StepInfo kind DEMO,
        every row valid and not reset (a new session's row is loaded with W0), the head's memory_write_pass at the
        demonstration timestep (write_source branch: the write branch without actions), committed. Training's sequence
        forward runs a demonstration step through the same write (AlphaVLA._sequence_step, sequence_step_error with
        the row clean); the stored states come back per row.
        """
        import torch

        from alphamodel.model.modules.memory import DEMO, StepInfo

        model, memory = self.core, self.core.memory
        positions = [episode.position for episode in episodes]
        self._load_memory(episodes)
        fast_tokens = model._encode_fast(fast)
        memory.begin_step(StepInfo.uniform(DEMO, torch.as_tensor(positions, device=self.device)))
        autocast = (
            torch.autocast("cuda", dtype=torch.float32) if self.device.type == "cuda" else contextlib.nullcontext()
        )
        try:
            with autocast:  # the head runs in fp32, as write_memory_step and training run it
                model.action_model.memory_write_pass(
                    context, fast_tokens, memory, model._demo_timestep(), model.dit_plugins
                )
        except BaseException:
            memory.end_step(commit=False)
            raise
        memory.end_step(commit=True)
        self._store_memory(episodes)
        return positions

    def _inputs(self, examples):
        """(SlowObservation, FastObservation, episodes) of a batch, opening or checking every session."""
        # Validate the complete spatial batch before creating/resetting any session.
        if any(supplied(example) for example in examples):
            slow, fast = self._observations(examples)
            slow.harness = [
                self.external_conditions.prepare(example, views, self._resize_frames)
                for example, views in zip(examples, slow.images, strict=True)
            ]
            episodes = [self._episode(example) for example in examples]
        else:
            episodes = [self._episode(example) for example in examples]
            slow, fast = self._observations(examples)
        if warm_prior.enabled(self.core):
            for example, episode in zip(examples, episodes, strict=True):
                if type(example.get("warm_prior_step")) is not int or example["warm_prior_step"] != episode.position:
                    raise ValueError("WarmPrior query index differs from the session; reset or restart the episode")
                execution, count = warm_prior.runtime(
                    self.core, example.get("warm_prior_execution_steps"), example.get("warm_prior_steps"))
                if episode.warm_prior_actions is not None:
                    warm_prior.partition(int(self.core.action_horizon), episode.warm_prior_execution_steps, count)
                episode.warm_prior_request_execution, episode.warm_prior_request_count = execution, count
        return slow, fast, episodes

    def _context(self, slow, examples, episodes, external, demo, sources=None):
        """The batch's TaskContext and its subtask texts on the autoregressive answer route (else None).

        Demonstration and action requests are encoded alike, as training encodes demonstration steps like execution
        steps (AlphaVLA._sequence_step: the same per-step answer, teacher-forced, no text loss on demonstration rows).
        A session reuses its cached subtask while it is fresh (subtask_refresh_seconds), the instruction is unchanged
        and the cached text came from a request of the same kind: training reads each step's own annotation, and a
        demonstration's last subtask is not the execution's first. A supplied subtask_text overrides the cache and
        restarts the refresh count. Without demonstration requests this is the action path as before. With
        prompt_only_context the context is the prompt's alone and no subtask is generated, cached or returned.
        A list `sources` receives each row's subtask_source (module docstring, "Query reports"); nothing else changes.
        """
        if self.prompt_only_context or not self.harness:
            if sources is not None:
                sources.extend(["disabled"] * len(examples))
            if self.prompt_only_context:
                return self.core.encode_prompt_context(slow), None
            return self.core.encode_context(slow), None
        given = [
            (
                None
                if e.subtask is None
                or e.instruction != example["instruction"]
                or e.subtask_demo != demo
                or self.harness_refresh is None
                or e.since >= self.harness_refresh
                else e.subtask
            )
            for e, example in zip(episodes, examples, strict=True)
        ]
        if sources is not None:
            sources.extend(
                "external" if text is not None else "cached" if cached is not None else "generated"
                for text, cached in zip(external, given, strict=True)
            )
        given = [text if text is not None else cached for text, cached in zip(external, given, strict=True)]
        context, subtasks = self.core.encode_context_with_subtask(slow, given)
        for episode, example, given_text, generated in zip(episodes, examples, given, subtasks, strict=True):
            episode.since = episode.since + 1 if given_text is not None and example.get("subtask_text") is None else 1
            episode.subtask, episode.instruction, episode.subtask_demo = generated, example["instruction"], demo
        return context, subtasks

    def _demonstrate(self, examples, external):
        """Write each session's demonstration frame into its memory and advance its position (see the module
        docstring); without memory only open or check the sessions."""
        if warm_prior.enabled(self.core):
            self._clear_warm_prior(examples)
        if not self.memory:
            for example in examples:
                self._episode(example)
            return {"written": False, "reason": NOT_WRITTEN}
        import torch

        from alphamodel.model.modules.memory import StepMemory

        if not isinstance(self.core.memory, StepMemory):  # write_memory_step's condition, checked before any session
            raise ValueError(f"Demonstration frames need memory.driver='step', got {self.core.memory_cfg.driver!r}")
        slow, fast, episodes = self._inputs(examples)
        with torch.inference_mode():
            context, subtasks = self._context(slow, examples, episodes, external, demo=True)
            positions = self._write_demonstration(context, fast, episodes)
        for episode in episodes:
            episode.position += 1
        result = {"written": True, "positions": positions}
        if subtasks is not None:
            result["subtasks"] = list(subtasks)
        return result

    def predict_action(self, *, examples):
        """A failed request invalidates its previews: an unacknowledged chunk cannot anchor a later query."""
        try:
            return self._predict_action(examples=examples)
        except BaseException:
            if warm_prior.enabled(getattr(self, "core", None)):
                self._clear_warm_prior(examples)
            raise

    def _clear_warm_prior(self, examples):
        for example in (() if examples is None else examples):
            episode = self.episodes.get(example.get("session")) if isinstance(example, dict) else None
            if episode is not None:
                episode.warm_prior_actions = None
                episode.warm_prior_execution_steps = None

    def _predict_action(self, *, examples):
        """Infer one chunk per session, or write demonstration frames (all examples demo true) into the sessions'
        memory; optional example subtask_text overrides the cached/generated answer. Results: module docstring."""
        if not examples:
            raise ValueError("examples must be nonempty")
        sessions = [example.get("session") for example in examples]
        if len(set(sessions)) != len(sessions):
            raise ValueError("A batch may hold one request per session")
        external = [example.get("subtask_text") for example in examples]
        if any(text is not None and not isinstance(text, str) for text in external):
            raise ValueError("subtask_text must be str or None")
        if any(text is not None for text in external) and self.prompt_only_context:
            raise ValueError("subtask_text cannot be used with prompt_only_context: the context holds no answer")
        if any(text is not None for text in external) and not self.harness:
            raise ValueError("subtask_text requires an autoregressive policy with dit_reads_answer enabled")
        reporting = report_batch(examples)
        if demonstration_batch(examples):
            if reporting:
                raise ValueError("report applies to action requests, not demonstration frames")
            return self._demonstrate(examples, external)
        import numpy as np
        import torch

        slow, fast, episodes = self._inputs(examples)
        sources = [] if reporting else None
        with torch.inference_mode():
            context, subtasks = self._context(slow, examples, episodes, external, demo=False, sources=sources)
            values = self._sample(context, fast, episodes).float().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Model returned non-finite actions")
        pending_preview = values.copy() if warm_prior.enabled(self.core) else None
        for episode in episodes:
            episode.position += 1
        decoded = self.normalizer.actions(values)
        if getattr(self.embodiment, "accepts_native_state", False):
            actions = self.embodiment.actions(decoded, state=[example.get("state") for example in examples])
        else:
            actions = self.embodiment.actions(decoded)
        if (
            actions.ndim != 3
            or actions.shape[0] != len(examples)
            or actions.shape[-1] != self.embodiment.native_action_dim
        ):
            raise ValueError(f"Expected native actions [B,H,{self.embodiment.native_action_dim}], got {actions.shape}")
        if not np.isfinite(actions).all():
            raise ValueError("Native actions are non-finite")
        result = {"actions": actions}
        if subtasks is not None:
            result["subtasks"] = list(subtasks)
        if reporting:
            result["reports"] = self._reports(sources, subtasks)
        if pending_preview is not None:
            for row, episode in enumerate(episodes):
                available = episode.warm_prior_request_execution < int(self.core.action_horizon)
                episode.warm_prior_actions = pending_preview[row] if available else None
                episode.warm_prior_execution_steps = episode.warm_prior_request_execution if available else None
        return result

    def _reports(self, sources, subtasks):
        """One query report per row (module docstring, "Query reports")."""
        steps = int(self.core.action_model.num_inference_timesteps)
        horizon = int(self.core.execution_horizon)
        reports = []
        for row, source in enumerate(sources):
            used = None if subtasks is None else subtasks[row]
            reports.append({
                "subtask": used if source == "generated" else None,
                "subtask_source": source,
                "subtask_used": used,
                "denoising_steps": steps,
                "execution_horizon": horizon,
            })  # fmt: skip
        return reports

    def warmup(self, max_batch_size):
        observation = self.embodiment.warmup_observation()
        if self.contract.get('observation_history') is not None:
            from .observation_history import warmup_observation
            observation = warmup_observation(self, observation)
        examples = [
            {**observation, "instruction": "warm up", "session": f"warmup-{i}", "seed": i, "episode_start": True}
            for i in range(max_batch_size)
        ]
        if warm_prior.enabled(self.core):
            for example in examples:
                example["warm_prior_step"] = 0
        self.predict_action(examples=examples)
        self.episodes.clear()
