# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved. Modified by Jinhui YE (HKUST) in 2026 for starVLA.
# Adapted from starVLA `modules/action_model/LayerwiseFM_ActionHeader.py` @ 985c223 for alphamodel (2026):
#   - the DiT width is passed in explicitly instead of being written into the config by the framework;
#   - the state MLP moved to `modules/sensors` (fast tokens arrive ready-made); an action mask is supported;
#   - RTC sampling (`predict_action_realtime`) is not copied yet.
# Parameter names of the copied parts are unchanged, so released checkpoints load with the same keys.
"""Layer-wise flow-matching action head: a DiT denoises the action chunk while reading the TaskContext block by block.

Sequence fed to the DiT:  [fast tokens F (state / sensors)] [future tokens] [noisy action tokens]
With step memory, its registers join every control step before the actions (memory contract v1 section 4):
    [F] [future] [registers] [actions], every token reads every valid token (RoboTTT: registers precede the actions
    and the actions see them; the register-after-actions option was removed).
Time convention (starVLA): τ = 0 is the source, τ = 1 is data; x_τ = (1 - τ)·source + τ·action, target velocity
= action - source. The default source is Gaussian noise. WarmPrior-Preview optionally centers a prefix on a
demonstrated/previously forecast action with residual noise (warm_prior.py). Only action positions are supervised.

Strict dimension mask (action_model.strict_dim_mask; GR00T N1.7 strict_action_padding_mask): a dimension a
sample does not have (False at every position of its action_mask, e.g. the 42 to 66 empty slots of an 80D chunk) is
zeroed in the noisy actions the encoder reads and in the predicted velocity, in training (loss, sequence_step_error)
and at every Euler step of sampling, which then needs each row's action_dim_mask. memory_write_pass already feeds
zero actions. Off (the default), every computation is unchanged.

Write branch (memory.write_source branch; TTT in VLA arXiv 2610.32094 section 3.2.2): the action passes carry
no registers, [F] [future] [actions], and their memory blocks only read the previous step's fast weights. After them
the step runs the write branch, a pass of the same DiT reading the same layer-wise context (training packs it with
the action pass into one call, block-diagonal self-attention and per-token flow times, _packed_velocity; sampling
runs it alone after the last round, write_branch_pass):
    [F] [registers] [executed clean actions, only with memory.write_branch.actions 'executed']
at the fixed flow time WRITE_BRANCH_TAU (clean data), every token reading every valid key; its memory blocks only
write, and nothing of it is decoded. Training feeds the step's targets as the clean actions, sampling the chunk of its
last Euler step; executed positions without an executed action (past the episode end, demo rows) are hidden keys.
No sequence position embedding (diffusion_model_cfg.positional_embeddings None, the default) makes the token order
irrelevant; the action tokens keep their chunk position embeddings.

Camera extrinsic position encoding (action_model.camera_pe, flow_matching_head/camera_pe.py): every DiT call passes
the context's per-position poses (TaskContext.token_poses) to the cross-attention blocks; the action-side tokens are
in the action frame (identity pose), so the write branch and the packed call read the same context poses as the
action pass. None (switch off, or every pose the identity) computes exactly what it did before.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.distributions import Beta

from alphamodel.model.interfaces import DiTPlugin, FastTokens, TaskContext, TokenLayout

if TYPE_CHECKING:
    from alphamodel.model.modules.memory.drivers.base import MemoryDriver, StepInfo
from alphamodel.model.modules.action_model.flow_matching_head.action_encoder import (
    MLP,
    ActionEncoder,
    sinusoidal_features,
)
from alphamodel.model.modules.action_model.flow_matching_head.cross_attention_dit import DiT
from alphamodel.model.modules.action_model.warm_prior import (
    resolve_steps as warm_prior_resolve_steps,
    sampling_source as warm_sampling_source,
    settings as warm_prior_settings,
    training_source as warm_training_source,
)

# Flow time of the write branch (memory.write_source branch), the same in training and sampling: tau = 1 is clean data
# in this head (x_tau = (1 - tau) * noise + tau * action), matching the clean actions it may carry; it enters the DiT
# as the bucket int(WRITE_BRANCH_TAU * num_timestep_buckets), like the clean demonstration passes (memory.demo_time).
WRITE_BRANCH_TAU = 1.0

# Hidden width of the action decoder MLP, independent of the DiT width.
ACTION_DECODER_HIDDEN = 1024


class FastTimeEmbedding(nn.Module):
    """Embed both endpoints of a fast token's relative time range, in seconds.

    Components:
        sinusoidal_features: the 64-dimensional sinusoidal encoding of ActionEncoder, applied to each endpoint
        projection: concatenated endpoint features -> Linear -> ReLU -> Linear -> DiT width

    Scaling seconds by 2*pi*1000 gives 32 log-spaced frequencies from about 0.133 Hz to 1000 Hz
    (periods 7.5 s to 1 ms). This covers millisecond sensor timing and histories on the ten-second scale
    without tying the representation to a sampling rate. The projection uses default MLP initialization,
    so timing affects the tokens from the first forward pass.
    """

    def __init__(self, dit_hidden_dim: int) -> None:
        super().__init__()
        self.projection = MLP(input_dim=128, hidden_dim=dit_hidden_dim, output_dim=dit_hidden_dim)

    def forward(self, time_range: torch.Tensor) -> torch.Tensor:
        """Project endpoint times to one embedding per fast token.

        Args:
            time_range: [B, K, 2] floating-point seconds relative to the fast observation, <= 0.

        Returns:
            [B, K, D_e] embeddings in the projection parameter dtype.
        """
        # Step 1: encode endpoints in fp32 to preserve sub-second phase resolution.
        phase = time_range.float() * (2 * torch.pi * 1000)  # [B, K, 2]
        features = sinusoidal_features(phase, 64).flatten(start_dim=-2)  # [B, K, 128]

        # Step 2: mix start/end features with a trainable projection.
        return self.projection(features.to(self.projection.layer1.weight.dtype))  # [B, K, D_e]


class LayerwiseFlowMatchingHead(nn.Module):
    """Flow-matching action expert.

    Components:
        model: DiT; cross-attention block i reads `TaskContext.layer_features[i]`
        action_encoder: noisy actions + τ -> action tokens
        action_decoder: DiT states at the action positions -> velocity
        future_tokens: learnable tokens between the fast tokens and the actions (kept from starVLA)
        position_embedding: positions of the action tokens (only action tokens get one)
        fast_type_embedding, fast_time_embedding: fast-token metadata, built only for a nonempty type table
    """

    def __init__(self, action_cfg: Any, dit_hidden_dim: int, fast_token_types: list[str],
                 *, execution_horizon: int | None = None) -> None:
        super().__init__()
        dit_cfg = action_cfg.diffusion_model_cfg
        self.action_dim = action_cfg.action_dim
        self.action_horizon = action_cfg.action_horizon
        self.num_inference_timesteps = action_cfg.num_inference_timesteps
        self.num_timestep_buckets = action_cfg.num_timestep_buckets
        self.noise_s = action_cfg.noise_s
        self.noise_tau = action_cfg.noise_tau  # "gr00t" | "robottt", see _sample_tau
        self.strict_dim_mask = bool(action_cfg.get("strict_dim_mask", False))  # see the module docstring
        warm_prior = warm_prior_settings(action_cfg.get("warm_prior"))
        self.warm_prior_mode, self.warm_prior_sigma = warm_prior["mode"], warm_prior["sigma"]
        self.warm_prior_warm_steps = warm_prior["warm_steps"]
        self.warm_prior_execution_horizon = execution_horizon
        self.warm_prior_horizon = 0
        if self.warm_prior_mode == "preview":
            if execution_horizon is None:
                if self.warm_prior_warm_steps == "remaining":
                    raise ValueError("WarmPrior warm_steps='remaining' needs execution_horizon at head construction")
                # A standalone head can state K explicitly; framework construction also validates E+K<=T.
                if self.warm_prior_warm_steps > self.action_horizon:
                    raise ValueError("WarmPrior warm_steps exceeds action_horizon")
                self.warm_prior_horizon = self.warm_prior_warm_steps
            else:
                self.warm_prior_horizon = warm_prior_resolve_steps(
                    self.warm_prior_warm_steps, self.action_horizon, execution_horizon)
        self.warm_prior_steps = self.warm_prior_horizon
        camera_pe = action_cfg.get("camera_pe") or {}

        self.model = DiT(
            num_attention_heads=dit_hidden_dim // dit_cfg.attention_head_dim,
            attention_head_dim=dit_cfg.attention_head_dim,
            num_layers=dit_cfg.num_layers,
            dropout=dit_cfg.dropout,
            final_dropout=dit_cfg.final_dropout,
            norm_type=dit_cfg.norm_type,
            positional_embeddings=dit_cfg.positional_embeddings,
            interleave_self_attention=dit_cfg.interleave_self_attention,
            cross_attention_dim=dit_hidden_dim,
            output_dim=dit_hidden_dim,  # unused output projection, stored at the DiT width in released QwenPI_v3 weights
            camera_pe_dims=camera_pe.get("dims", 32) if camera_pe.get("enabled", False) else None,
        )
        self.action_encoder = ActionEncoder(action_dim=self.action_dim, hidden_size=dit_hidden_dim)
        self.action_decoder = MLP(input_dim=dit_hidden_dim, hidden_dim=ACTION_DECODER_HIDDEN, output_dim=self.action_dim)
        self.future_tokens = nn.Embedding(action_cfg.num_target_vision_tokens, dit_hidden_dim)
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)
        self.position_embedding = None
        if action_cfg.add_pos_embed:
            self.position_embedding = nn.Embedding(action_cfg.max_seq_len, dit_hidden_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        self.beta_dist = Beta(action_cfg.noise_beta_alpha, action_cfg.noise_beta_beta)
        self.fast_token_types = tuple(fast_token_types)
        if fast_token_types:
            self.fast_type_embedding = nn.Embedding(len(fast_token_types), dit_hidden_dim)
            nn.init.normal_(self.fast_type_embedding.weight, mean=0.0, std=0.02)
            self.fast_time_embedding = FastTimeEmbedding(dit_hidden_dim)

    def loss(
        self,
        context: TaskContext,
        actions: torch.Tensor,
        fast_tokens: FastTokens | None = None,
        action_mask: torch.Tensor | None = None,
        memory: nn.Module | None = None,
        sample_weight: torch.Tensor | None = None,
        plugins: Sequence[DiTPlugin] = (),
        row_sums: list | None = None,
        draws: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Flow-matching velocity loss.

        Args:
            context: layer-wise context, batch B, already repeated for noise draws by the framework.
            actions: [B, H, A] normalized target chunk.
            fast_tokens: optional fast-side tokens, batch B.
            action_mask: [B, H, A] bool, False on padded dimensions or steps; None = all valid.
            memory: Optional execution memory passed to DiT for each selected block.
            sample_weight: Optional finite nonnegative [B] weights with a positive sum. Each sample's
                error averages its valid action entries; samples with no valid entries contribute zero.
            plugins: Optional DiT plugins, bound to context before the velocity prediction.
            row_sums: Optional list that receives the detached per-row sums [B] of the squared errors over the valid
                entries (runtime.source_metrics); None, as in training without it, computes nothing more. Only
                without sample_weight.
            draws: Optional (noise [B, H, A], tau [B]) given by the caller instead of drawn here (probe heads share
                one draw, framework/probe_forward.py; sequence_step_draws draws them in this function's order).
                None draws them here as before.

        Returns:
            Scalar mean squared velocity error, optionally weighted across samples.
        """
        # Step 1: sample τ and build the noisy chunk
        if draws is None:
            noise = torch.randn_like(actions)  # [B, H, A]
            tau = self._sample_tau(actions.shape[0], actions.device, actions.dtype)  # [B]
        else:
            noise, tau = draws
            if tuple(noise.shape) != tuple(actions.shape) or tuple(tau.shape) != (actions.shape[0],):
                raise ValueError(
                    f"draws must be noise {list(actions.shape)} and tau [{actions.shape[0]}], "
                    f"got {list(noise.shape)} and {list(tau.shape)}"
                )
        if self.warm_prior_mode == "preview":
            noise = warm_training_source(noise, actions, self.warm_prior_sigma, self.warm_prior_horizon, action_mask)
        noisy_actions = (1 - tau[:, None, None]) * noise + tau[:, None, None] * actions
        velocity = actions - noise
        dims = self._strict_dims(action_mask)  # [B, 1, A] or None
        if dims is not None:
            noisy_actions = noisy_actions.masked_fill(~dims, 0.0)

        # Step 2: predict the velocity at the action positions
        timestep = (tau * self.num_timestep_buckets).long()  # [B]
        pred_velocity = self._predict_velocity(
            context, noisy_actions, timestep, fast_tokens, memory, plugins
        )  # [B, H, A]
        if dims is not None:
            pred_velocity = pred_velocity.masked_fill(~dims, 0.0)

        # Step 3: mean squared error over the valid entries
        error = (pred_velocity - velocity) ** 2
        if row_sums is not None:
            if sample_weight is not None:
                raise NotImplementedError("row_sums collects unweighted rows only")
            detached_error = error.detach()
            row_sums.append(
                (detached_error if action_mask is None else detached_error * action_mask).sum(dim=(1, 2))
            )  # [B]
        if sample_weight is None:
            if action_mask is None:
                return error.mean()
            return (error * action_mask).sum() / action_mask.sum().clamp_min(1)
        weight_sum = sample_weight.sum()
        if action_mask is None:
            per_sample = error.mean(dim=(1, 2))
        else:
            valid = action_mask.to(dtype=error.dtype)
            valid_count = valid.sum(dim=(1, 2))
            per_sample = torch.where(
                valid_count > 0,
                (error * valid).sum(dim=(1, 2)) / valid_count.clamp_min(1),
                torch.zeros_like(valid_count),
            )
        return (per_sample * sample_weight.to(dtype=per_sample.dtype)).sum() / weight_sum

    def sequence_step_error(
        self,
        context: TaskContext,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        supervised: torch.Tensor,
        clean: torch.Tensor,
        clean_timestep: int,
        fast_tokens: FastTokens | None,
        memory: "MemoryDriver | None",
        plugins: Sequence[DiTPlugin] = (),
        row_weight: torch.Tensor | None = None,
        flow_u: torch.Tensor | None = None,
        dim_mask: torch.Tensor | None = None,
        row_sums: list | None = None,
        draws: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Summed squared velocity error of one control step, for the sequence forward with or without memory.

        Every row draws its own τ and noise (sequence action forcing). Clean rows (demonstration steps) instead
        see zero actions at the fixed clean_timestep, so their register writes do not depend on random draws.
        With memory.write_source 'branch' the action pass only reads and shares one DiT call with the step's write
        branch, fed the clean targets `actions` (_packed_velocity); the error is the action pass's alone.

        Args:
            context: Layer-wise context, batch B.
            actions: [B, H, A] normalized target chunks.
            action_mask: [B, H, A] bool, False on padded entries.
            supervised: [B] bool, rows whose valid entries enter the loss (valid execution steps).
            clean: [B] bool, rows run at clean_timestep with zero noisy actions.
            clean_timestep: Integer DiT timestep bucket of clean rows.
            fast_tokens: Optional fast-side tokens, batch B.
            memory: Active step-memory driver, or None for the no-memory control (no registers).
            plugins: Optional DiT plugins, bound to context before the velocity prediction.
            row_weight: Optional [B] factors of each row's errors (framework.fork_weight); None weighs every row 1.
            flow_u: Optional [B] Beta draws u of the rows' flow times (draw_flow_u), on the actions' device and
                dtype, drawn before the step loop (AlphaVLA._sequence_flow_draws); None draws them here.
            dim_mask: Optional [B, A] bool, each row's action dimensions for strict_dim_mask (the framework passes
                them over the whole sequence, so a step without targets keeps them); None takes them from action_mask.
            row_sums: Optional list that receives the detached per-row sums [B] of the same errors (the memory age
                probe); None, as in training, computes nothing more.
            draws: Optional (noise [B, H, A], tau [B]) drawn beforehand with sequence_step_draws, for several control
                steps packed into one call (runtime.sequence_step_chunk: each step draws its own, in step order, as
                its own call would); flow_u is then not read. None draws them here.

        Returns:
            Scalar fp32 sum of squared errors over supervised rows' valid entries; divide by their count.
        """
        if draws is None:
            noise, tau = self.sequence_step_draws(actions, flow_u)
        else:
            noise, tau = draws
            if tuple(noise.shape) != tuple(actions.shape) or tuple(tau.shape) != (actions.shape[0],):
                raise ValueError(
                    f"draws must be noise {list(actions.shape)} and tau [{actions.shape[0]}], "
                    f"got {list(noise.shape)} and {list(tau.shape)}"
                )
        noisy_actions = (1 - tau[:, None, None]) * noise + tau[:, None, None] * actions
        velocity = actions - noise
        timestep = (tau * self.num_timestep_buckets).long()  # [B]
        noisy_actions = torch.where(clean[:, None, None], 0.0, noisy_actions)
        dims = self._strict_dims(action_mask, dim_mask)  # [B, 1, A] or None
        if dims is not None:
            noisy_actions = noisy_actions.masked_fill(~dims, 0.0)
        timestep = torch.where(clean, clean_timestep, timestep)
        if memory is not None and memory.write_source == "branch":  # one DiT call: write branch + action pass
            pred_velocity = self._packed_velocity(
                context, noisy_actions, timestep, fast_tokens, memory, plugins, actions, dims
            )
        else:
            pred_velocity = self._predict_velocity(context, noisy_actions, timestep, fast_tokens, memory, plugins)
        if dims is not None:
            pred_velocity = pred_velocity.masked_fill(~dims, 0.0)
        error = (pred_velocity - velocity) ** 2  # [B, H, A]
        error = torch.where(action_mask & supervised[:, None, None], error, 0.0)
        if row_weight is not None:
            error = error * row_weight.to(dtype=error.dtype)[:, None, None]
        if row_sums is not None:
            row_sums.append(error.detach().sum(dim=(1, 2)))  # [B]
        return error.sum()

    def sequence_step_draws(
        self, actions: torch.Tensor, flow_u: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The random inputs of one control step of sequence_step_error, in its order: noise [B, H, A] like actions
        (device generator), then flow times tau [B] from flow_u [B] or, when it is None, from a CPU draw here."""
        noise = torch.randn_like(actions)  # [B, H, A]
        if flow_u is None:
            tau = self._sample_tau(actions.shape[0], actions.device, actions.dtype)  # [B]
        else:
            if tuple(flow_u.shape) != (actions.shape[0],):
                raise ValueError(f"flow_u must be [{actions.shape[0]}], got {tuple(flow_u.shape)}")
            tau = self._tau_from_u(flow_u)  # [B]
        return noise, tau

    @torch.no_grad()
    def memory_write_pass(
        self,
        context: TaskContext,
        fast_tokens: FastTokens | None,
        memory: "MemoryDriver",
        timestep: int,
        plugins: Sequence[DiTPlugin] = (),
    ) -> None:
        """Run one DiT pass over zero actions at a fixed timestep, for a demonstration step of step memory.

        Matches the clean rows of sequence_step_error, so inference writes demonstration registers as in training.
        With memory.write_source 'branch' the pass is the write branch without actions instead (training's demo rows
        carry none either), and timestep is not used.

        Args:
            context: Layer-wise context, batch B.
            fast_tokens: Optional fast-side tokens, batch B.
            memory: Step-memory driver inside an active demonstration step.
            timestep: Integer DiT timestep bucket of demonstration steps.
            plugins: Optional DiT plugins, bound to context before the pass.
        """
        if memory.write_source == "branch":
            self.write_branch_pass(context, fast_tokens, memory, plugins)
            return
        first_feature = next(f for f in context.layer_features if f is not None)
        batch_size, device, dtype = first_feature.shape[0], first_feature.device, first_feature.dtype
        actions = torch.zeros(batch_size, self.action_horizon, self.action_dim, device=device, dtype=dtype)
        steps = torch.full((batch_size,), timestep, device=device, dtype=torch.long)
        self._predict_velocity(context, actions, steps, fast_tokens, memory, plugins)

    def write_branch_pass(
        self,
        context: TaskContext,
        fast_tokens: FastTokens | None,
        memory: "MemoryDriver",
        plugins: Sequence[DiTPlugin] = (),
        actions: torch.Tensor | None = None,
        dim_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The write branch of the active memory step (memory.write_source 'branch'): one DiT pass that only writes.

        Opens the branch (memory.begin_write_branch), builds [F] [registers] [executed actions] and runs the DiT at
        WRITE_BRANCH_TAU on the same context; the memory blocks stage W_t, nothing is decoded. Gradients flow from the
        staged states into the registers, the state token and the shells' write parameters.

        Args:
            context: Layer-wise context of the step's action passes, batch B (no second VLM call).
            fast_tokens: Optional fast-side tokens of the step (the state token), batch B.
            memory: Step-memory driver inside an active step whose action passes are done.
            plugins: Optional DiT plugins, bound to context before the pass.
            actions: [B, H, A] clean normalized chunk (training: the step's targets; sampling: the final chunk). With
                write_branch.actions 'executed' its first memory.branch_action_horizon(H) positions join the branch;
                None (demonstration steps) carries no actions.
            dim_mask: Optional [B, 1, A] bool action dimensions of the rows (strict_dim_mask); the other dimensions of
                the carried actions are zeroed, as in the action passes.

        Returns:
            fp32 scalar zero tied to the pass's DiT output (supervised_logits.zero_loss), which training adds to the
            step's error: the writes reach the loss through the blocks' insides, and FSDP's DiT-block units start
            their backward only from a used output.
        """
        sequence, self_attention_mask, layout, timestep = self._branch_inputs(
            context, fast_tokens, memory, actions, dim_mask
        )
        memory.bind_layout(layout)
        for plugin in plugins:
            plugin.bind(context)
        hidden = self.model(
            hidden_states=sequence,
            encoder_hidden_states=context.layer_features,
            timestep=timestep,
            encoder_attention_mask=context.attention_mask,
            return_pre_output=True,
            self_attention_mask=self_attention_mask,
            memory=memory,
            plugins=plugins,
            time_condition=context.time_condition,
            context_poses=context.token_poses,
        )  # [B, S, D_e]; the pass exists for its memory writes
        return hidden.float().sum() * 0

    def _packed_velocity(
        self,
        context: TaskContext,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        fast_tokens: FastTokens | None,
        memory: "MemoryDriver",
        plugins: Sequence[DiTPlugin],
        actions: torch.Tensor,
        dim_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Training step of write_source branch: the write branch and the action pass in one DiT call.

        Sequence [branch: F_w, registers, executed clean actions] [action pass: F, future, noisy actions]; the fast
        tokens are encoded once and placed in both parts. Each token takes its part's flow time (WRITE_BRANCH_TAU in
        the branch, timestep [B] in the action pass); cross-attention blocks read the one context with every token;
        self-attention is block diagonal (each part sees only its own valid keys, so the action pass attends exactly
        as without the branch); the memory blocks write W_t from the branch tokens and read W_{t-1} with the others
        (StepMemory.bind_packed). Sampling runs the two parts as separate calls (_predict_velocity rounds, then
        write_branch_pass).

        Returns:
            Velocity [B, H, A] at the action positions.
        """
        horizon = noisy_actions.shape[1]
        action_tokens = self.action_encoder(noisy_actions, timestep)  # [B, H, D_e]
        if self.position_embedding is not None:
            action_tokens = action_tokens + self.position_embedding.weight[:horizon]
        main, main_keys, main_layout = self._dit_sequence(action_tokens, fast_tokens, None)  # [B, S_m, D_e]
        branch, branch_keys, branch_layout, branch_time = self._branch_inputs(
            context, fast_tokens, memory, actions, dim_mask
        )  # [B, S_b, D_e]
        batch_size, split = main.shape[0], branch.shape[1]
        length = split + main.shape[1]
        memory.bind_packed(branch_layout, length)
        sequence = torch.cat((branch, main), dim=1)  # [B, S, D_e]
        ones = torch.ones(batch_size, length, dtype=torch.bool, device=sequence.device)
        keys = torch.cat(
            (
                ones[:, :split] if branch_keys is None else branch_keys,
                ones[:, split:] if main_keys is None else main_keys,
            ),
            dim=1,
        )  # [B, S]
        part = torch.arange(length, device=sequence.device) >= split  # [S]: False branch, True action pass
        self_attention_mask = (part[:, None] == part[None, :])[None] & keys[:, None, :]  # [B, S, S] query-key
        steps = torch.cat(
            (branch_time[:, None].expand(-1, split), timestep[:, None].expand(-1, length - split)), dim=1
        )  # [B, S]
        for plugin in plugins:
            plugin.bind(context)
        hidden = self.model(
            hidden_states=sequence,
            encoder_hidden_states=context.layer_features,
            timestep=steps,
            encoder_attention_mask=context.attention_mask,
            return_pre_output=True,
            self_attention_mask=self_attention_mask,
            memory=memory,
            plugins=plugins,
            time_condition=context.time_condition,
            context_poses=context.token_poses,
        )  # [B, S, D_e]
        return self.action_decoder(hidden[:, split + main_layout.actions.start : split + main_layout.actions.stop])

    def _branch_inputs(
        self,
        context: TaskContext,
        fast_tokens: FastTokens | None,
        memory: "MemoryDriver",
        actions: torch.Tensor | None,
        dim_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, TokenLayout, torch.Tensor]:
        """Open the write branch (memory.begin_write_branch); return its sequence [B, S_b, D_e], key mask, layout and
        flow-time buckets [B] (WRITE_BRANCH_TAU). Arguments as in write_branch_pass."""
        memory.begin_write_branch()
        first_feature = next(f for f in context.layer_features if f is not None)
        batch_size, device = first_feature.shape[0], first_feature.device
        timestep = torch.full(
            (batch_size,), int(WRITE_BRANCH_TAU * self.num_timestep_buckets), device=device, dtype=torch.long
        )  # [B]
        action_tokens, action_valid = None, None
        horizon = 0 if actions is None else memory.branch_action_horizon(actions.shape[1])
        if horizon:
            executed = actions[:, :horizon]  # [B, h, A]
            if dim_mask is not None:
                executed = executed.masked_fill(~dim_mask, 0.0)
            action_tokens = self.action_encoder(executed, timestep)  # [B, h, D_e]
            if self.position_embedding is not None:
                action_tokens = action_tokens + self.position_embedding.weight[:horizon]
            action_valid = memory.branch_action_valid(horizon).to(device)  # [B, h]
        registers = memory.step_registers()  # [N_register, D_e]
        sequence, keys, layout = self._branch_sequence(batch_size, fast_tokens, registers, action_tokens, action_valid)
        return sequence, keys, layout, timestep

    def _branch_sequence(
        self,
        batch_size: int,
        fast_tokens: FastTokens | None,
        registers: torch.Tensor,
        action_tokens: torch.Tensor | None = None,
        action_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, TokenLayout]:
        """Build the write-branch sequence, its self-attention key mask and its token layout.

        Args:
            batch_size: Rows B.
            fast_tokens: Optional fast-side tokens [B, K, D_e]; their invalid entries are hidden keys.
            registers: Step registers [N_register, D_e], shared by every row.
            action_tokens: Optional encoded executed actions [B, h, D_e] with position embeddings.
            action_valid: [B, h] bool with action_tokens; False positions (no executed action) are hidden keys.

        Returns:
            Sequence [B, S, D_e] with S = K + N_register + h, [F] [registers] [actions]; the mask is None (no fast
            tokens and no actions: every key readable) or [B, S] keys; and the layout.
        """
        parts = [registers.unsqueeze(0).expand(batch_size, -1, -1)]  # [B, N_register, D_e]
        if fast_tokens is not None:
            parts.insert(0, self._fast_part(fast_tokens))
        prefix = parts[0].shape[1] if fast_tokens is not None else 0  # K
        num_registers = registers.shape[0]
        horizon = 0 if action_tokens is None else action_tokens.shape[1]
        if action_tokens is not None:
            parts.append(action_tokens)
        sequence = torch.cat(parts, dim=1)  # [B, S, D_e]
        length = sequence.shape[1]
        state = None
        if fast_tokens is not None and "state" in self.fast_token_types:
            state_type = self.fast_token_types.index("state")
            state = torch.zeros(batch_size, length, dtype=torch.bool, device=sequence.device)  # [B, S]
            state[:, :prefix] = fast_tokens.token_valid & (fast_tokens.token_type == state_type)
        layout = TokenLayout(
            length=length,
            actions=slice(prefix + num_registers, prefix + num_registers + horizon),
            registers=slice(prefix, prefix + num_registers),
            state=state,
        )
        if fast_tokens is None and action_tokens is None:
            return sequence, None, layout
        keys = [torch.ones(batch_size, num_registers, dtype=torch.bool, device=sequence.device)]
        if fast_tokens is not None:
            keys.insert(0, fast_tokens.token_valid)
        if action_tokens is not None:
            keys.append(action_valid)
        return sequence, torch.cat(keys, dim=1), layout  # mask [B, S]

    @torch.no_grad()
    def sample(
        self,
        context: TaskContext,
        fast_tokens: FastTokens | None = None,
        memory: "MemoryDriver | None" = None,
        noise: torch.Tensor | None = None,
        plugins: Sequence[DiTPlugin] = (),
        memory_step: "StepInfo | None" = None,
        commit_every_round: bool = False,
        return_path: bool = False,
        action_dim_mask: torch.Tensor | None = None,
        warm_prior_actions: torch.Tensor | None = None,
        warm_prior_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Euler-integrate from the configured source (τ = 0) to actions (τ = 1) in `num_inference_timesteps` steps.

        The context and the fast tokens are computed once by the caller and reused at every step. With memory,
        every denoising round is one memory step: begin_step(memory_step), one DiT pass, then end_step, committing
        only the last round unless commit_every_round (memory contract v1 section 6). With memory.write_source
        'branch' every round only reads and commits nothing; after the last round one more memory step runs the write
        branch over the final chunk (its first execution_horizon actions with write_branch.actions 'executed') and
        commits it, so commit_every_round must be False.

        Args:
            context: Layer-wise context, batch B.
            fast_tokens: Optional fast-side tokens, batch B.
            memory: Optional execution-memory driver; requires memory_step.
            noise: Optional Gaussian residual draw [B, H, A], matching the context device and dtype; None draws
                fresh noise. The prior options below center only their selected prefix before Euler integration.
            plugins: Optional DiT plugins, rebound to context before every denoising step.
            memory_step: The control step's rows, reused by every round.
            commit_every_round: Commit the writes of every round instead of only the last one.
            return_path: Also return every Euler iterate (the denoising-acceleration readout, denoise_geometry.py).
            action_dim_mask: [B, A] bool, the action dimensions each row's embodiment has; required with
                strict_dim_mask, whose iterates keep the other dimensions at zero; ignored otherwise.
            warm_prior_actions: WarmPrior-Preview mean [B, K, A] in normalized space; None starts cold. K can
                differ from the training warm_steps; the external policy checks actual execution alignment.
            warm_prior_mask: Optional bool mask of the same shape; False entries retain standard Gaussian noise.

        Returns:
            [B, H, A] normalized actions; with return_path also the iterates [B, T+1, H, A], noise first.
        """
        if memory is not None and memory_step is None:
            raise ValueError("sampling with memory requires memory_step")
        branch = memory is not None and memory.write_source == "branch"
        if branch and commit_every_round:
            raise ValueError("memory.write_source 'branch' commits one write after the last round, not every round")
        first_feature = next(f for f in context.layer_features if f is not None)
        batch_size, device, dtype = first_feature.shape[0], first_feature.device, first_feature.dtype
        actions = (
            torch.randn(batch_size, self.action_horizon, self.action_dim, device=device, dtype=dtype)
            if noise is None
            else noise
        )
        if self.warm_prior_mode == "preview":
            actions = warm_sampling_source(actions, warm_prior_actions, warm_prior_mask, self.warm_prior_sigma)
        elif warm_prior_actions is not None or warm_prior_mask is not None:
            raise ValueError("warm_prior_actions/mask require action_model.warm_prior.mode='preview'")
        dims = None
        if self.strict_dim_mask:
            if action_dim_mask is None:
                raise ValueError(
                    "action_model.strict_dim_mask needs each row's action_dim_mask [B, A] at sampling "
                    "(the embodiment's action dimensions)"
                )
            dims = torch.as_tensor(action_dim_mask, device=device)
            if dims.dtype != torch.bool or tuple(dims.shape) != (batch_size, self.action_dim):
                raise ValueError(
                    f"action_dim_mask must be bool [{batch_size}, {self.action_dim}], "
                    f"got {dims.dtype} {tuple(dims.shape)}"
                )
            dims = dims[:, None, :]  # [B, 1, A]
            actions = actions.masked_fill(~dims, 0.0)
        path = [actions] if return_path else None
        dt = 1.0 / self.num_inference_timesteps
        for step in range(self.num_inference_timesteps):
            # Discretize τ in Python floats, as starVLA does; a bf16 tensor would floor 0.7 * 1000 to 699.
            bucket = int(step / self.num_inference_timesteps * self.num_timestep_buckets)
            timestep = torch.full((batch_size,), bucket, device=device, dtype=torch.long)
            if memory is None:
                actions = actions + dt * self._predict_velocity(context, actions, timestep, fast_tokens, None, plugins)
            else:
                memory.begin_step(memory_step)
                try:
                    velocity = self._predict_velocity(context, actions, timestep, fast_tokens, memory, plugins)
                finally:
                    memory.end_step(
                        commit=not branch and (commit_every_round or step == self.num_inference_timesteps - 1)
                    )
                actions = actions + dt * velocity
            if dims is not None:
                actions = actions.masked_fill(~dims, 0.0)
            if path is not None:
                path.append(actions)
        if branch:  # the step's one write: the write branch over the chunk the robot executes
            memory.begin_step(memory_step, check_values=False)  # the rounds checked these kinds (one sync)
            try:
                self.write_branch_pass(context, fast_tokens, memory, plugins, actions=actions, dim_mask=dims)
            except BaseException:
                memory.end_step(commit=False)
                raise
            memory.end_step(commit=True)
        return actions if path is None else (actions, torch.stack(path, dim=1))

    def _strict_dims(
        self, action_mask: torch.Tensor | None, dim_mask: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """[B, 1, A] bool of the dimensions each row has (dim_mask [B, A], else valid anywhere in its chunk), or None
        when not strict."""
        if not self.strict_dim_mask:
            return None
        if dim_mask is not None:
            return dim_mask[:, None, :]
        return None if action_mask is None else action_mask.any(dim=1, keepdim=True)

    def _sample_tau(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Flow times [batch_size] from u ~ Beta(alpha, beta), more samples near the noise end.

        noise_tau "gr00t": τ = (s - u) / s, the starVLA and GR00T code (τ in [1 - 1/s, 1]); "robottt": τ = s(1 - u),
        RoboTTT eq. 5 and pi0 (τ in [0, s], never clean data). Both draw the same u, so the random stream is shared.
        """
        return self._tau_from_u(self.draw_flow_u(batch_size).to(device, dtype=dtype))

    def draw_flow_u(self, batch_size: int) -> torch.Tensor:
        """Beta draws u [batch_size] (fp32) on the global CPU generator, the random input of _tau_from_u."""
        return self.beta_dist.sample([batch_size])

    def _tau_from_u(self, u: torch.Tensor) -> torch.Tensor:
        """Flow times [B] from Beta draws u [B], in u's device and dtype (noise_tau, see _sample_tau)."""
        if self.noise_tau == "robottt":
            return self.noise_s * (1 - u)
        return (self.noise_s - u) / self.noise_s

    def _predict_velocity(
        self,
        context: TaskContext,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        fast_tokens: FastTokens | None,
        memory: "MemoryDriver | None" = None,
        plugins: Sequence[DiTPlugin] = (),
    ) -> torch.Tensor:
        """One DiT pass at discrete time `timestep` [B] (τ * num_timestep_buckets); returns the velocity [B, H, A]."""
        horizon = noisy_actions.shape[1]

        # Step 1: action tokens with time and position
        action_tokens = self.action_encoder(noisy_actions, timestep)  # [B, H, D_e]
        if self.position_embedding is not None:
            action_tokens = action_tokens + self.position_embedding.weight[:horizon]

        # Step 2: [fast] [future] [registers?] [actions]; invalid fast tokens are hidden as keys
        registers = None if memory is None else memory.step_registers()
        sequence, self_attention_mask, layout = self._dit_sequence(action_tokens, fast_tokens, registers)
        if memory is not None:
            memory.bind_layout(layout)

        # Step 3: DiT, then decode the action positions
        for plugin in plugins:
            plugin.bind(context)
        hidden = self.model(
            hidden_states=sequence,
            encoder_hidden_states=context.layer_features,
            timestep=timestep,
            encoder_attention_mask=context.attention_mask,
            return_pre_output=True,
            self_attention_mask=self_attention_mask,
            memory=memory,
            plugins=plugins,
            time_condition=context.time_condition,  # Harness 3D version B and the frame flag; None otherwise
            context_poses=context.token_poses,  # camera_pe; None otherwise
        )  # [B, S, D_e]
        return self.action_decoder(hidden[:, layout.actions])

    def _dit_sequence(
        self,
        action_tokens: torch.Tensor,
        fast_tokens: FastTokens | None,
        registers: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, TokenLayout]:
        """Build the DiT sequence, its self-attention mask and the token layout.

        Args:
            action_tokens: [B, H, D_e] encoded actions with position embeddings.
            fast_tokens: optional fast-side tokens [B, K, D_e]; their invalid entries are hidden as keys.
            registers: optional step registers [N_register, D_e], shared by every row, placed before the actions
                and visible to every token.

        Returns:
            Sequence [B, S, D_e] with S = K + N_future (+ N_register) + H; the mask is None (all keys readable) or
            a [B, S] key mask; and the layout of the sequence.
        """
        batch_size, horizon = action_tokens.shape[:2]
        parts = [self.future_tokens.weight.expand(batch_size, -1, -1)]
        if fast_tokens is not None:
            parts.insert(0, self._fast_part(fast_tokens))
        prefix = sum(part.shape[1] for part in parts)  # K + N_future
        num_registers = 0 if registers is None else registers.shape[0]
        if registers is not None:
            parts.append(registers.unsqueeze(0).expand(batch_size, -1, -1))
        parts.append(action_tokens)
        actions = slice(prefix + num_registers, prefix + num_registers + horizon)
        register_slice = slice(prefix, prefix + num_registers)
        sequence = torch.cat(parts, dim=1)  # [B, S, D_e]
        length = sequence.shape[1]
        state = None
        if fast_tokens is not None and "state" in self.fast_token_types:
            state = torch.zeros(batch_size, length, dtype=torch.bool, device=sequence.device)  # [B, S]
            state[:, : fast_tokens.tokens.shape[1]] = fast_tokens.token_valid & (
                fast_tokens.token_type == self.fast_token_types.index("state")
            )
        layout = TokenLayout(
            length=length,
            actions=actions,
            registers=register_slice if registers is not None else None,
            state=state,
        )

        self_attention_mask = None  # no fast tokens: the DiT call is unchanged (config A)
        if fast_tokens is not None:
            num_fast = fast_tokens.token_valid.shape[1]
            action_valid = torch.ones(batch_size, length - num_fast, dtype=torch.bool, device=sequence.device)
            self_attention_mask = torch.cat((fast_tokens.token_valid, action_valid), dim=1)  # [B, S]
        return sequence, self_attention_mask, layout

    def _fast_part(self, fast_tokens: FastTokens) -> torch.Tensor:
        """Add input type and relative-time embeddings; validity is handled by the DiT key mask."""
        return (
            fast_tokens.tokens
            + self.fast_type_embedding(fast_tokens.token_type)
            + self.fast_time_embedding(fast_tokens.time_range)
        )  # [B, K, D_e]
