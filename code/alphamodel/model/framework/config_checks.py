"""Validate framework configuration before loading VLM weights.

Input is the merged framework config; validation returns None or raises the original boundary error.
This module does not build modules or modify config. Add new module checks by configuration section here,
then add one ordered call in validate_framework_config.
"""

from itertools import pairwise
from math import isfinite
from pathlib import Path

from omegaconf import DictConfig, ListConfig
from torch import nn

from alphamodel.model.modules.camera_geometry import (
    ACTION_FRAMES,
    SYNTHETIC_POSES,
    check_camera_pe_dims,
    synthetic_setting,
)
from alphamodel.model.modules.harness import HARNESS_MODES, HEAD_NAMES
from alphamodel.model.modules.harness.heads import HEAD_GROUPS
from alphamodel.model.modules.harness.slots import validate_slot_options
from alphamodel.model.modules.harness.tokens import H_GROUP_NAMES
from alphamodel.model.modules.memory import ttt
from alphamodel.model.modules.memory.drivers.step_memory import BRANCH_ACTIONS, WRITE_SOURCES
from alphamodel.model.modules.memory.placement import PLACEMENTS, RESERVED_PLACEMENTS
from alphamodel.model.modules.memory.registry import AUX_RULES, DRIVERS, RESERVED_WRITE_RULES, WRITE_RULES
from alphamodel.model.modules.memory.write_rules import gd
from alphamodel.model.modules.subtask.answer import validate_answer_options
from alphamodel.model.modules.action_model.warm_prior import resolve_steps as warm_prior_resolve_steps
from alphamodel.model.modules.action_model.warm_prior import settings as warm_prior_settings

STATE_MODES = ("A", "B", "C")  # A: prompt snapshot; B: prompt snapshot + fast tokens; C: fast tokens only
DENOISE_COMMITS = ("last", "every")
RECOMPUTE_MODES = ("none", "step", "sqrt")
NOISE_TAU_FORMS = ("gr00t", "robottt")  # action_model.noise_tau, see LayerwiseFMHead._sample_tau
ICL_MODES = ("prompt",)
# Reject obsolete keys so that unused settings cannot be silently ignored.
REMOVED_MEMORY_KEYS = {
    "memory.register_position": "registers before the actions, visible to them (front)",
    "memory.readout_heads": "no probe heads (they belonged to the demonstration driver)",
    "memory.ttt.input": "the RMS-normalized attention output (attn_out)",
    "memory.ttt.fast_model": "the two-layer GELU MLP with inner and output LayerNorm (mlp)",
    "memory.ttt.w2_init": "normal initialization of W2 (normal)",
    "memory.ttt.qk_l2": "no per-head q/k L2 normalization (false)",
    "memory.ttt.use_rope": "RoPE on q and k (true)",
}


def validate_framework_config(fw: DictConfig) -> None:
    """Check framework configuration: keys removed first, then the original first-error order.

    Args:
        fw: Merged framework configuration, before constructing any modules.

    Returns:
        None when every configuration boundary accepts the supplied values.
    """
    _reject_removed_keys(fw)
    _validate_subtask_supervision(fw)
    _validate_fast(fw)
    _validate_vlm_graph(fw)
    _validate_action_graph(fw)
    _validate_modes(fw)
    _positive_integer(fw.num_inference_steps, "num_inference_steps")
    _positive_integer(fw.execution_horizon, "execution_horizon")
    _validate_warm_prior(fw)
    _number(fw.state_dropout, "state_dropout", maximum=1, finite=True)
    if type(fw.action_model.diffusion_model_cfg.interleave_self_attention) is not bool:
        raise ValueError("action_model.diffusion_model_cfg.interleave_self_attention must be bool")
    if fw.action_model.noise_tau not in NOISE_TAU_FORMS:
        raise ValueError(
            f"action_model.noise_tau must be one of {list(NOISE_TAU_FORMS)}, got {fw.action_model.noise_tau!r}"
        )
    _validate_state_visibility(fw)
    _validate_module_harness(fw)
    validate_slot_options(fw)
    _validate_dit_route(fw)
    _validate_h_groups(fw)
    _validate_head_weights(fw)
    _validate_aux_heads(fw)
    _validate_block_attention(fw)
    _validate_memory_config(fw)
    _validate_fork_weight(fw)
    _validate_camera_geometry(fw)
    _validate_head_size(fw)
    _validate_probe_heads(fw)


def _validate_warm_prior(fw):
    prior = warm_prior_settings(fw.action_model.get("warm_prior"))
    if prior["mode"] == "off":
        return
    if fw.action_model.head_type != "layerwise_fm":
        raise ValueError("WarmPrior-Preview requires action_model.head_type='layerwise_fm'")
    warm_prior_resolve_steps(prior["warm_steps"], fw.action_model.action_horizon, fw.execution_horizon)
    if fw.action_model.cuda_graph.enabled:
        raise NotImplementedError("WarmPrior-Preview needs the eager sampler; action_model.cuda_graph is unsupported")
    if fw.memory.enabled:
        raise NotImplementedError("WarmPrior-Preview currently supports window training without execution memory")


PROBE_HEAD_KEYS = ("name", "width", "num_layers", "layer_map", "seed", "recompute")
PROBE_HEAD_REQUIRED = ("name", "width", "num_layers", "seed")
PROBE_RESERVED_NAMES = ("reference",)  # probe_forward.REFERENCE, the original head in the evaluation readings
# nn.ModuleDict refuses keys that are attributes of the dict (training, forward, keys, items, type, half, ...); the
# heads live in one, so these names are refused here, before the VLM loads, instead of after.
MODULE_DICT_ATTRIBUTES = frozenset(dir(nn.ModuleDict()))


def _validate_probe_heads(fw: DictConfig) -> None:
    """framework.probe_heads (framework/probe_heads.py), an optional key with no default: absent, nothing is
    checked. Present, a nonempty list of heads {name, width, num_layers, layer_map, seed, recompute}: names unique
    identifiers other than the reserved ones and nn.ModuleDict's attributes, width a positive multiple of
    attention_head_dim, num_layers positive, layer_map null or one VLM layer integer per cross-attention block of the
    head's depth, seed a nonnegative int, recompute a bool or absent. Refused with the switches whose width-dependent modules a probe head does not copy:
    Harness methods other than steerable, Harness 3D version B, DiT plugins, memory, sensors, the graphed sampler and
    the register-text decoder; and with fork_weight, which weighs sequence batches only."""
    if "probe_heads" not in fw:
        return
    heads = fw.probe_heads
    if not isinstance(heads, (list, ListConfig)) or not heads:
        raise ValueError(
            f"framework.probe_heads must be a nonempty list of heads (leave the key out for none), got {heads!r}"
        )
    dit = fw.action_model.diffusion_model_cfg
    names = []
    for index, head in enumerate(heads):
        path = f"framework.probe_heads[{index}]"
        if not isinstance(head, (dict, DictConfig)):
            raise ValueError(f"{path} must be a mapping, got {head!r}")
        unknown = sorted(set(head) - set(PROBE_HEAD_KEYS))
        missing = [key for key in PROBE_HEAD_REQUIRED if key not in head]
        if unknown or missing:
            raise ValueError(f"{path}: unknown keys {unknown}, missing keys {missing}; keys are {list(PROBE_HEAD_KEYS)}")
        name = head["name"]
        if type(name) is not str or not name.isidentifier() or name in PROBE_RESERVED_NAMES:
            raise ValueError(f"{path}.name must be an identifier other than {list(PROBE_RESERVED_NAMES)}, got {name!r}")
        if name in MODULE_DICT_ATTRIBUTES:
            raise ValueError(
                f"{path}.name {name!r} is an attribute of torch.nn.ModuleDict, which holds the heads; choose another"
            )
        if name in names:
            raise ValueError(f"framework.probe_heads names must be unique, {name!r} repeats")
        names.append(name)
        path = f"framework.probe_heads[{name}]"
        width, layers = head["width"], head["num_layers"]
        _positive_integer(width, f"{path}.width")
        _positive_integer(layers, f"{path}.num_layers")
        if width % dit.attention_head_dim:
            raise ValueError(
                f"{path}.width={width} must be a multiple of action_model.diffusion_model_cfg.attention_head_dim="
                f"{dit.attention_head_dim}"
            )
        layer_map = head.get("layer_map")
        if layer_map is not None:
            cross_blocks = sum(1 for block in range(layers) if not (dit.interleave_self_attention and block % 2 == 1))
            if not isinstance(layer_map, (list, ListConfig)) or any(type(layer) is not int for layer in layer_map):
                raise ValueError(f"{path}.layer_map must be null or a list of VLM layer integers, got {layer_map!r}")
            if len(layer_map) != cross_blocks:
                raise ValueError(
                    f"{path}.layer_map has {len(layer_map)} entries for {cross_blocks} cross-attention blocks "
                    f"(num_layers={layers}, interleave_self_attention={dit.interleave_self_attention})"
                )
        seed = head["seed"]
        if type(seed) is not int or seed < 0:
            raise ValueError(f"{path}.seed must be a nonnegative integer, got {seed!r}")
        recompute = head.get("recompute")
        if recompute is not None and type(recompute) is not bool:
            raise ValueError(f"{path}.recompute must be a bool or absent, got {recompute!r}")
    refused = {
        "harness.mode other than null or steerable": fw.harness.mode not in (None, "steerable"),
        "harness.pose_route adaln": fw.harness.mode is not None and fw.harness.pose_route == "adaln",
        "action_model.dit_plugins": any(plugin.enabled for plugin in fw.action_model.dit_plugins.values()),
        "memory.enabled": bool(fw.memory.enabled),
        "sensors.enabled": bool(fw.sensors.enabled),
        "action_model.cuda_graph.enabled": bool(fw.action_model.cuda_graph.enabled),
        "subtask_supervision.mode register_text": fw.subtask_supervision.mode == "register_text",
        "fork_weight.weight != 1": fw.fork_weight.weight != 1.0,
    }
    on = [switch for switch, enabled in refused.items() if enabled]
    if on:
        raise ValueError(f"framework.probe_heads cannot run with {on}: a probe head copies none of their modules")


def _validate_head_size(fw: DictConfig) -> None:
    """Action-head width and depth: context.dit_hidden_dim a positive multiple of
    diffusion_model_cfg.attention_head_dim (the DiT has width / head_dim heads, and its blocks, the projector and the
    fast-side encoders must share one width), num_layers positive, and an explicit context.layer_map with one entry
    per cross-attention block. Checked before the VLM loads; the projector's build_layer_map would raise the same
    length error only after it."""
    width = fw.context.dit_hidden_dim
    dit = fw.action_model.diffusion_model_cfg
    _positive_integer(width, "context.dit_hidden_dim")
    _positive_integer(dit.attention_head_dim, "action_model.diffusion_model_cfg.attention_head_dim")
    _positive_integer(dit.num_layers, "action_model.diffusion_model_cfg.num_layers")
    if width % dit.attention_head_dim:
        raise ValueError(
            f"context.dit_hidden_dim={width} must be a multiple of action_model.diffusion_model_cfg.attention_head_dim="
            f"{dit.attention_head_dim} (the DiT has dit_hidden_dim / attention_head_dim heads)"
        )
    layer_map = fw.context.layer_map
    if layer_map is None:
        return
    cross_blocks = sum(1 for index in range(dit.num_layers) if not (dit.interleave_self_attention and index % 2 == 1))
    if not isinstance(layer_map, (list, ListConfig)) or any(type(layer) is not int for layer in layer_map):
        raise ValueError(f"context.layer_map must be null or a list of VLM layer integers, got {layer_map!r}")
    if len(layer_map) != cross_blocks:
        raise ValueError(
            f"context.layer_map has {len(layer_map)} entries for {cross_blocks} cross-attention blocks "
            f"(num_layers={dit.num_layers}, interleave_self_attention={dit.interleave_self_attention})"
        )


def _validate_camera_geometry(fw: DictConfig) -> None:
    """action_model.frame_flag and action_model.camera_pe (camera_geometry.py, flow_matching_head/camera_pe.py).

    Every path into the action head carries the flags and poses, or is refused here: the graphed sampler (it copies
    only layer features and the mask), heads other than layerwise_fm, ICL prompt demonstrations (their frames are not
    views) and the Harness token and module methods (their context positions are not prompt positions).
    """
    action = fw.action_model
    flag, pe = action.get("frame_flag") or {}, action.get("camera_pe") or {}
    flag_on, pe_on = flag.get("enabled", False), pe.get("enabled", False)
    for name, value in (("frame_flag.enabled", flag_on), ("camera_pe.enabled", pe_on)):
        if type(value) is not bool:
            raise ValueError(f"action_model.{name} must be bool, got {value!r}")
    _choice(flag.get("request_frame", "base"), ACTION_FRAMES, "action_model.frame_flag.request_frame")
    synthetic = synthetic_setting(pe.get("synthetic_poses", "off"))
    _choice(synthetic, SYNTHETIC_POSES, "action_model.camera_pe.synthetic_poses")
    if synthetic != "off" and not (flag_on or pe_on):
        raise ValueError("action_model.camera_pe.synthetic_poses needs frame_flag or camera_pe enabled")
    if not (flag_on or pe_on):
        return
    if action.head_type != "layerwise_fm":
        raise NotImplementedError("frame_flag / camera_pe are implemented for head_type 'layerwise_fm' only")
    if action.cuda_graph.enabled:
        raise NotImplementedError(
            "action_model.cuda_graph with frame_flag / camera_pe: the graphed sampler copies only the layer features "
            "and the mask of a context, not its time condition or poses"
        )
    if not pe_on:
        return
    check_camera_pe_dims(pe.get("dims", 32), action.diffusion_model_cfg.attention_head_dim)
    if fw.icl.enabled:
        raise NotImplementedError("action_model.camera_pe with icl: demonstration frames are not camera views")
    if fw.harness.mode in ("h_token", "module"):
        raise NotImplementedError(
            f"action_model.camera_pe with harness.mode {fw.harness.mode!r}: its context positions are not the prompt's"
        )


def _reject_removed_keys(fw: DictConfig) -> None:
    """Name the first removed memory key present in the merged section, with the value the code now fixes."""
    for path, fixed in REMOVED_MEMORY_KEYS.items():
        *parents, key = path.split(".")
        node = fw
        for part in parents:
            node = node.get(part) if isinstance(node, (dict, DictConfig)) else None
        if isinstance(node, (dict, DictConfig)) and key in node:
            raise ValueError(
                f"{path} is obsolete. The implementation uses {fixed}. Delete this key."
            )
    if fw.memory.driver == "demo":
        raise ValueError(
            "memory.driver='demo' is unsupported. Use the step driver."
        )
    if fw.icl.mode == "ttt":
        raise ValueError(
            "icl.mode='ttt' is unsupported. For step memory set memory.enabled=True."
        )


def _validate_subtask_supervision(fw: DictConfig) -> None:
    cfg = fw.subtask_supervision
    if cfg.mode not in ("embedding", "autoregressive", "register_text"):
        raise ValueError(
            f"subtask_supervision.mode must be 'embedding', 'autoregressive' or 'register_text', got {cfg.mode!r}"
        )
    for name in ("max_label_tokens", "max_new_tokens"):
        _positive_integer(cfg.autoregressive[name], f"subtask_supervision.autoregressive.{name}")
    _number(cfg.autoregressive.loss_weight, "subtask_supervision.autoregressive.loss_weight")
    validate_answer_options(fw)
    if cfg.mode == "autoregressive":
        if fw.harness.mode == "h_token":
            raise ValueError(f"autoregressive supervision requires harness.mode without H, got {fw.harness.mode!r}")
        if fw.harness.mode == "module" and "subtask" in fw.harness.heads:
            raise ValueError(
                "autoregressive supervision with harness.mode 'module' requires harness.heads without 'subtask', "
                f"got {list(fw.harness.heads)!r}"
            )
        if fw.qwenvl.bidirectional_blocks:
            raise ValueError(
                "autoregressive supervision requires empty qwenvl.bidirectional_blocks, "
                f"got {list(fw.qwenvl.bidirectional_blocks)!r}"
            )
        # Fully masked padding queries attend to every key, answers included; DiT must not read them.
        if not fw.context.mask_padding:
            raise ValueError(
                f"autoregressive supervision requires context.mask_padding=True, got {fw.context.mask_padding!r}"
            )
    if cfg.mode == "register_text":
        if fw.harness.mode not in ("h_token", "module"):
            raise ValueError(f"register_text requires harness.mode 'h_token' or 'module', got {fw.harness.mode!r}")
        if fw.harness.mode == "module":
            if fw.harness.module.replace_space != "explicit":
                raise ValueError(
                    "register_text with harness.mode 'module' requires module.replace_space 'explicit', "
                    f"got {fw.harness.module.replace_space!r}"
                )
        else:
            groups = fw.harness.h_token.groups
            if not isinstance(groups, (dict, DictConfig)) or "subtask" not in groups:
                raise ValueError(f"register_text requires harness.h_token.groups containing 'subtask', got {groups!r}")
        if "subtask" in fw.harness.heads:
            raise ValueError(f"register_text requires harness.heads without 'subtask', got {list(fw.harness.heads)!r}")
        decoder_cfg = cfg.register_text
        if not isinstance(decoder_cfg.decoder_path, str) or not decoder_cfg.decoder_path.strip():
            raise ValueError(
                "subtask_supervision.register_text.decoder_path must be a nonempty local HF directory, "
                f"got {decoder_cfg.decoder_path!r}"
            )
        for name in ("max_label_tokens", "max_new_tokens"):
            _positive_integer(decoder_cfg[name], f"subtask_supervision.register_text.{name}")
        _number(decoder_cfg.loss_weight, "subtask_supervision.register_text.loss_weight", finite=True)


def _validate_fast(fw: DictConfig) -> None:
    cfg, insulation = fw.fast, fw.knowledge_insulation
    for name, section in (("fast", cfg), ("knowledge_insulation", insulation)):
        if type(section.enabled) is not bool:
            raise ValueError(f"{name}.enabled must be bool, got {section.enabled!r}")
    if type(cfg.supervise) is not bool:
        raise ValueError("fast.supervise must be bool")
    if not cfg.supervise and not cfg.enabled:
        raise ValueError("fast.supervise=false requires fast.enabled=true")
    for name in ("vocab_size", "max_tokens", "min_prefix_steps"):
        _positive_integer(cfg[name], f"fast.{name}")
    if not isinstance(cfg.tokenizer_path, str) or not cfg.tokenizer_path.strip():
        raise ValueError("fast.tokenizer_path must be a nonempty local path or Hub ID")
    _number(cfg.loss_weight, "fast.loss_weight", finite=True)
    if cfg.ce_reduction not in ("chunk", "token"):
        raise ValueError(f"fast.ce_reduction must be 'chunk' or 'token', got {cfg.ce_reduction!r}")
    release = insulation.release_after_steps
    if release is not None and (type(release) is not int or release < 0):
        raise ValueError("knowledge_insulation.release_after_steps must be null or a nonnegative integer")
    if insulation.enabled and not (cfg.enabled and cfg.supervise):
        raise ValueError("knowledge_insulation.enabled requires fast.enabled=true and fast.supervise=true")


def _validate_vlm_graph(fw: DictConfig) -> None:
    vlm_graph_cfg = fw.qwenvl.cuda_graph
    _increasing_buckets(vlm_graph_cfg.sequence_buckets, "qwenvl.cuda_graph.sequence_buckets")
    if vlm_graph_cfg.enabled and fw.qwenvl.attn_implementation != "sdpa":
        raise ValueError(
            "qwenvl.cuda_graph.enabled requires attn_implementation 'sdpa', " f"got {fw.qwenvl.attn_implementation!r}"
        )
    if vlm_graph_cfg.enabled and fw.qwenvl.bidirectional_blocks:
        raise ValueError(
            "qwenvl.cuda_graph.enabled requires empty bidirectional_blocks, " f"got {fw.qwenvl.bidirectional_blocks!r}"
        )
    if vlm_graph_cfg.enabled and fw.harness.h_token.group_mask:
        raise ValueError("qwenvl.cuda_graph.enabled requires harness.h_token.group_mask=False, got True")


def _validate_action_graph(fw: DictConfig) -> None:
    graph_cfg = fw.action_model.cuda_graph
    _increasing_buckets(graph_cfg.context_buckets, "action_model.cuda_graph.context_buckets")
    if graph_cfg.enabled and fw.memory.enabled:
        raise ValueError(
            "action_model.cuda_graph.enabled conflicts with memory.enabled: graphs cannot replay stateful memory"
        )
    if graph_cfg.enabled and any(cfg.enabled for cfg in fw.action_model.dit_plugins.values()):
        raise ValueError(
            "action_model.cuda_graph.enabled conflicts with enabled DiT plugins: graphs cannot rebind plugins"
        )
    strict = fw.action_model.get("strict_dim_mask", False)
    if not isinstance(strict, bool):
        raise ValueError(f"action_model.strict_dim_mask must be bool, got {strict!r}")
    if strict and graph_cfg.enabled:
        raise NotImplementedError("action_model.strict_dim_mask with cuda_graph: the graphed sampler takes no mask")
    if strict and fw.action_model.head_type != "layerwise_fm":
        raise NotImplementedError(
            f"action_model.strict_dim_mask is implemented for head_type 'layerwise_fm', not {fw.action_model.head_type!r}"
        )


def _validate_modes(fw: DictConfig) -> None:
    if fw.state.mode not in STATE_MODES:
        raise ValueError(f"state.mode must be one of {STATE_MODES}, got {fw.state.mode!r}")
    if fw.harness.mode not in HARNESS_MODES:
        raise ValueError(f"harness.mode must be one of {HARNESS_MODES}, got {fw.harness.mode!r}")


def _validate_state_visibility(fw: DictConfig) -> None:
    """Without memory, state C needs a self-attention block to reach the action tokens."""
    dit = fw.action_model.diffusion_model_cfg
    if fw.state.mode == "C" and not fw.memory.enabled and (not dit.interleave_self_attention or dit.num_layers == 1):
        raise ValueError(
            "state.mode='C' with memory.enabled=False requires "
            "action_model.diffusion_model_cfg.interleave_self_attention=True and num_layers >= 2: "
            "actions cannot read state tokens in an all-cross-attention DiT "
            "(the first self-attention block is layer 2)"
        )


def _validate_module_harness(fw: DictConfig) -> None:
    module_cfg = fw.harness.module
    _condition_names(fw.harness.inputs, "harness.inputs")
    _condition_names(module_cfg.condition_groups, "harness.module.condition_groups")
    if module_cfg.condition_groups is not None and fw.harness.mode != "module":
        raise ValueError("harness.module.condition_groups requires harness.mode 'module', " f"got {fw.harness.mode!r}")
    if fw.harness.mode == "module":
        names = list(fw.harness.heads if module_cfg.condition_groups is None else module_cfg.condition_groups)
        if not set(fw.harness.heads) <= set(names):
            raise ValueError(
                "harness.heads must be a subset of harness.module.condition_groups, "
                f"got heads={list(fw.harness.heads)!r}, condition_groups={names!r}"
            )
        if fw.subtask_supervision.mode == "register_text":
            if "subtask" in names:
                raise ValueError("register_text requires harness.module.condition_groups without 'subtask'")
            names.append("subtask")
        if not names:
            raise ValueError("harness.module.condition_groups must provide at least one final condition group, got []")
    if module_cfg.replace_space not in ("latent", "explicit"):
        raise ValueError(
            f"harness.module.replace_space must be 'latent' or 'explicit', got {module_cfg.replace_space!r}"
        )
    probability = module_cfg.pred_mix_prob
    _number(probability, "harness.module.pred_mix_prob", maximum=1)
    if probability > 0 and module_cfg.replace_space != "explicit":
        raise ValueError(
            "harness.module.pred_mix_prob > 0 requires replace_space 'explicit', " f"got {module_cfg.replace_space!r}"
        )
    if module_cfg.replace_space == "explicit" and module_cfg.alignment_weight != 0:
        raise ValueError(
            "harness.module.replace_space 'explicit' requires alignment_weight=0, "
            f"got {module_cfg.alignment_weight!r}"
        )
    if not isinstance(module_cfg.group_mask, bool):
        raise ValueError(f"harness.module.group_mask must be bool, got {module_cfg.group_mask!r}")


def _validate_dit_route(fw: DictConfig) -> None:
    if fw.harness.dit_route not in ("context", "plugin"):
        raise ValueError(f"harness.dit_route must be 'context' or 'plugin', got {fw.harness.dit_route!r}")
    if fw.harness.dit_route == "plugin":
        if fw.harness.mode not in ("h_token", "module"):
            raise ValueError(
                f"harness.dit_route 'plugin' requires harness.mode 'h_token' or 'module', got {fw.harness.mode!r}"
            )
        if not fw.action_model.dit_plugins.condition_attention.enabled:
            raise ValueError(
                "harness.dit_route 'plugin' requires action_model.dit_plugins.condition_attention.enabled=True, "
                "got False"
            )


def _validate_h_groups(fw: DictConfig) -> None:
    if fw.harness.point_2d_format not in ("legacy", "qwen3vl"):
        raise ValueError(f"harness.point_2d_format must be 'legacy' or 'qwen3vl', got {fw.harness.point_2d_format!r}")
    h_cfg = fw.harness.h_token
    if not h_cfg.mask_conditions_from_dit and fw.harness.mode != "h_token":
        raise ValueError(
            "harness.h_token.mask_conditions_from_dit=False requires harness.mode 'h_token', " f"got {fw.harness.mode!r}"
        )
    if h_cfg.group_mask and (fw.harness.mode != "h_token" or h_cfg.groups is None):
        raise ValueError(
            "harness.h_token.group_mask requires harness.mode 'h_token' and nonempty groups, "
            f"got mode={fw.harness.mode!r}, groups={h_cfg.groups!r}"
        )
    if h_cfg.groups is not None:
        groups = h_cfg.groups
        if not isinstance(groups, (dict, DictConfig)) or not groups:
            raise ValueError(f"harness.h_token.groups must be a nonempty group-to-count mapping, got {groups!r}")
        unknown = set(groups) - set(H_GROUP_NAMES)
        if unknown:
            raise ValueError(f"harness.h_token.groups must use {H_GROUP_NAMES}, got unknown groups {sorted(unknown)}")
        for name, count in groups.items():
            _positive_integer(count, f"harness.h_token.groups.{name}")
        unknown_heads = set(fw.harness.heads) - set(HEAD_NAMES)
        if unknown_heads:
            raise ValueError(f"unknown Harness heads {sorted(unknown_heads)}; choose from {HEAD_NAMES}")
        required = {HEAD_GROUPS[name] for name in fw.harness.heads}
        if fw.subtask_supervision.mode == "register_text":
            required.add("subtask")
        if not required <= set(groups):
            raise ValueError(
                "harness.h_token.groups must include enabled condition heads and text supervision: "
                f"missing groups {sorted(required - set(groups))}"
            )


def _validate_head_weights(fw: DictConfig) -> None:
    _number(fw.harness.head_given_weight, "harness.head_given_weight", maximum=1)


def _validate_aux_heads(fw: DictConfig) -> None:
    if fw.harness.aux_heads and fw.harness.mode not in ("h_token", "module"):
        raise ValueError(
            f"nonempty harness.aux_heads require harness.mode 'h_token' or 'module', got {fw.harness.mode!r}"
        )
    for name, spec in fw.harness.aux_heads.items():
        if name in HEAD_NAMES:
            raise ValueError(f"harness.aux_heads name must differ from condition heads {HEAD_NAMES}, got {name!r}")
        _head_spec(spec, f"harness.aux_heads.{name}", ("l1", "mse", "cosine", "ce"))


def _validate_block_attention(fw: DictConfig) -> None:
    blocks = fw.qwenvl.bidirectional_blocks
    block_names = ("observation", "conditions", "h_tokens")
    if any(name not in block_names for name in blocks):
        raise ValueError(f"qwenvl.bidirectional_blocks must be a subset of {block_names}, got {blocks!r}")
    if "conditions" in blocks and fw.harness.mode not in ("steerable", "h_token"):
        raise ValueError(
            f"bidirectional conditions require harness.mode 'steerable' or 'h_token', got {fw.harness.mode!r}"
        )
    if "h_tokens" in blocks and fw.harness.mode != "h_token":
        raise ValueError(f"bidirectional h_tokens require harness.mode 'h_token', got {fw.harness.mode!r}")
    if (blocks or fw.harness.h_token.group_mask) and fw.qwenvl.attn_implementation not in ("sdpa", "eager"):
        raise ValueError(
            "qwenvl.bidirectional_blocks or harness.h_token.group_mask "
            "require attn_implementation 'sdpa' or 'eager', "
            f"got {fw.qwenvl.attn_implementation!r}"
        )


def _validate_memory_config(fw: DictConfig) -> None:
    _choice(fw.icl.mode, ICL_MODES, "icl.mode")
    blocks = fw.memory.blocks
    num_blocks = fw.action_model.diffusion_model_cfg.num_layers
    if blocks is not None:
        if not isinstance(blocks, (list, ListConfig)) or any(
            type(idx) is not int or not 0 <= idx < num_blocks for idx in blocks
        ):
            raise ValueError(f"memory.blocks must be null or integer indices in [0, {num_blocks}), got {blocks!r}")
        if len(set(blocks)) != len(blocks):
            raise ValueError(f"memory.blocks must not contain duplicate indices, got {blocks!r}")
    for name in ("frames_per_write", "max_frames_per_demo"):
        _positive_integer(fw.icl[name], f"icl.{name}")
    if fw.icl.max_frames_per_demo % fw.icl.frames_per_write:
        raise ValueError(
            "icl.frames_per_write must divide max_frames_per_demo, "
            f"got {fw.icl.frames_per_write} and {fw.icl.max_frames_per_demo}"
        )
    _positive_integer(fw.memory.num_registers, "memory.num_registers")
    if fw.memory.demo_time is not None:  # None selects clean demonstrations (1.0)
        _number(fw.memory.demo_time, "memory.demo_time", maximum=1)
    _validate_memory_variants(fw)


def _validate_memory_variants(fw: DictConfig) -> None:
    """Driver, write rule, placement and TTT options (memory contract v1 section 3); reserved names pass here and
    are rejected as unimplemented by the framework."""
    memory = fw.memory
    _choice(memory.driver, tuple(DRIVERS), "memory.driver")
    _choice(memory.write_rule, (*WRITE_RULES, *RESERVED_WRITE_RULES), "memory.write_rule")
    _choice(memory.placement, (*PLACEMENTS, *RESERVED_PLACEMENTS), "memory.placement")
    _choice(memory.denoise_commit, DENOISE_COMMITS, "memory.denoise_commit")
    _choice(memory.recompute, RECOMPUTE_MODES, "memory.recompute")
    if not isinstance(memory.write_state, bool):
        raise ValueError(f"memory.write_state must be bool, got {memory.write_state!r}")
    _choice(memory.get("write_actions", "executed"), ("executed", "all"), "memory.write_actions")
    _choice(memory.get("carry_scope", "run"), ("run", "update"), "memory.carry_scope")
    if not isinstance(memory.freeze_after_demo, bool):
        raise ValueError(f"memory.freeze_after_demo must be bool, got {memory.freeze_after_demo!r}")
    _positive_integer(memory.telemetry.every_steps, "memory.telemetry.every_steps")
    _positive_integer(memory.telemetry.probe_batches, "memory.telemetry.probe_batches")
    ttt.validate_config(memory.ttt, fw.context.dit_hidden_dim)
    if memory.write_rule == "gd":
        gd.validate_config(memory.ttt)
    for name in ("base_lr", "init_std", "rope_theta"):
        _number(memory.ttt[name], f"memory.ttt.{name}", finite=True)
    _number(memory.ttt.gate_init, "memory.ttt.gate_init", minimum=float("-inf"), finite=True)
    _validate_memory_aux(memory)
    _validate_write_branch(fw)
    carry = memory.get("carry", False)
    if not isinstance(carry, bool):
        raise ValueError(f"memory.carry must be bool, got {carry!r}")
    if carry and not memory.enabled:
        raise ValueError("memory.carry=True (carried states across segments) requires memory.enabled=True")
    if memory.get("carry_scope", "run") == "update" and not carry:
        raise ValueError("memory.carry_scope='update' (windows chained inside one update) needs memory.carry=True")
    if not memory.enabled:
        return
    if memory.driver == "step":
        if fw.icl.enabled:
            raise ValueError("memory.driver='step' trains on sequence batches and requires icl.enabled=False")
        # Harness v1 sequences: prompt-only Harness and autoregressive subtasks train on sequence batches
        # whose steps carry the Harness processor's fields; Harness tokens and modules do not.
        if fw.harness.mode not in (None, "steerable"):
            raise ValueError(f"memory.driver='step' requires harness.mode None or 'steerable', got {fw.harness.mode!r}")
        text_mode = fw.subtask_supervision.mode
        if text_mode not in ("embedding", "autoregressive"):
            raise ValueError(
                "memory.driver='step' requires subtask_supervision.mode 'embedding' or 'autoregressive', "
                f"got {text_mode!r}"
            )


def _validate_write_branch(fw: DictConfig) -> None:
    """memory.write_source and memory.write_branch: their values always; with memory on and the write
    branch, the combinations it does not implement. denoise_commit must be 'last' (the branch writes once, after the
    last denoising round, so 'every' would commit nothing different). memory.aux rules observe the registers and the
    action reads of one pass (the branch splits them). The branch is a pass of the layer-wise flow-matching head."""
    memory = fw.memory
    source = memory.get("write_source", "branch")
    _choice(source, WRITE_SOURCES, "memory.write_source")
    branch = memory.get("write_branch")
    if branch is not None:
        if not isinstance(branch, (dict, DictConfig)):
            raise ValueError(f"memory.write_branch must be a mapping with actions, got {branch!r}")
        unknown = sorted(set(branch) - {"actions"})
        if unknown:
            raise ValueError(f"memory.write_branch has unknown keys {unknown}; it takes actions only")
        _choice(branch.get("actions", "none"), BRANCH_ACTIONS, "memory.write_branch.actions")
    if not memory.enabled or source != "branch":
        return
    if memory.denoise_commit != "last":
        raise ValueError(
            "memory.write_source 'branch' writes once after the last denoising round: memory.denoise_commit must be "
            f"'last', got {memory.denoise_commit!r}"
        )
    aux = memory.get("aux")
    name = aux.get("name") if isinstance(aux, (dict, DictConfig)) else None
    if name is not None:
        raise NotImplementedError(
            f"memory.aux.name={name!r} observes the registers and action reads of one pass; with "
            "memory.write_source 'branch' they are in two passes. Use write_source 'main'"
        )
    if fw.action_model.head_type != "layerwise_fm":
        raise NotImplementedError(
            f"memory.write_source 'branch' is a pass of head_type 'layerwise_fm', not {fw.action_model.head_type!r}"
        )
    positional = (fw.action_model.get("diffusion_model_cfg") or {}).get("positional_embeddings")
    if positional is not None:
        raise NotImplementedError(
            "memory.write_source 'branch' packs the write branch before the action pass in training and runs them "
            f"apart at inference; diffusion_model_cfg.positional_embeddings={positional!r} would shift the action "
            "pass positions between the two"
        )


def _validate_memory_aux(memory: DictConfig) -> None:
    """memory.aux: name null or a registered rule, a finite weight >= 0, the rule's own keys; a named rule
    needs memory.enabled, since a rule without the step driver would be silently unused."""
    aux = memory.get("aux")
    if aux is None:
        return
    if not isinstance(aux, (dict, DictConfig)):
        raise ValueError(f"memory.aux must be a mapping with name and weight, got {aux!r}")
    name = aux.get("name")
    if name is not None and name not in AUX_RULES:
        raise ValueError(f"memory.aux.name must be null or one of {tuple(AUX_RULES)}, got {name!r}")
    _number(aux.get("weight"), "memory.aux.weight", finite=True)
    if name is None:
        return
    if not memory.enabled:
        raise ValueError(f"memory.aux.name={name!r} requires memory.enabled=True")
    AUX_RULES[name].validate_config(aux, memory)


def _validate_fork_weight(fw: DictConfig) -> None:
    """Fork-step weighting of the sequence action loss: a positive factor; other than 1 it needs a fork table and
    whole-episode rows (no memory.carry)."""
    cfg = fw.fork_weight
    weight = cfg.weight
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not isfinite(weight) or not weight > 0:
        raise ValueError(f"fork_weight.weight must be a finite number > 0, got {weight!r}")
    if float(weight) == 1.0:
        return
    table = cfg.fork_table
    if not isinstance(table, str) or not table:
        raise ValueError(f"fork_weight.fork_table must be the path of a fork table json, got {table!r}")
    if not Path(table).is_file():
        raise ValueError(f"fork_weight.fork_table does not exist: {table}")
    if not isinstance(cfg.scene_key, str) or not cfg.scene_key:
        raise ValueError(f"fork_weight.scene_key must be a nonempty string, got {cfg.scene_key!r}")
    if fw.memory.enabled and fw.memory.carry:
        raise ValueError("fork_weight.weight != 1 needs whole episodes per row: memory.carry must be False")


def _choice(value: object, choices: tuple, path: str) -> None:
    """Require one of the listed values."""
    if value not in choices:
        raise ValueError(f"{path} must be one of {choices}, got {value!r}")


def _condition_names(value: object, path: str) -> None:
    """Validate optional lists of unique external condition names before constructing modules."""
    if value is None:
        return
    if not isinstance(value, (list, ListConfig)) or any(name not in HEAD_NAMES for name in value):
        raise ValueError(f"{path} must be null or a list of names from {HEAD_NAMES}, got {value!r}")
    if len(set(value)) != len(value):
        raise ValueError(f"{path} must not contain duplicate names, got {value!r}")


def _positive_integer(value: object, path: str) -> None:
    """Require a built-in positive int, excluding bool and integral floats."""
    if type(value) is not int or value <= 0:
        raise ValueError(f"{path} must be a positive integer, got {value!r}")


def _number(
    value: object, path: str, *, minimum: int | float = 0, maximum: int | float | None = None, finite: bool = False
) -> None:
    """Keep each numeric boundary's range, finiteness and original error wording."""
    requirement = f"{'finite ' if finite else ''}number"
    requirement += f" >= {minimum}" if maximum is None else f" in [{minimum}, {maximum}]"
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or (finite and not isfinite(value))
        or not value >= minimum
        or (maximum is not None and not value <= maximum)
    ):
        raise ValueError(f"{path} must be a {requirement}, got {value!r}")


def _increasing_buckets(value: object, path: str) -> None:
    """Require a nonempty list of strictly increasing built-in positive ints."""
    if (
        not isinstance(value, (list, ListConfig))
        or not value
        or any(type(size) is not int or size <= 0 for size in value)
        or any(left >= right for left, right in pairwise(value))
    ):
        raise ValueError(f"{path} must be strictly increasing positive integers, got {value!r}")


def _head_spec(spec: DictConfig, path: str, losses: tuple[str, ...]) -> None:
    """Validate loss, shape and weight in the shared original first-error order."""
    if spec.loss not in losses:
        choices = f"{', '.join(losses[:-1])} or {losses[-1]}"
        raise ValueError(f"{path}.loss must be {choices}, got {spec.loss!r}")
    if (
        not isinstance(spec.shape, (list, ListConfig))
        or not spec.shape
        or any(type(size) is not int or size <= 0 for size in spec.shape)
    ):
        raise ValueError(f"{path}.shape must be a nonempty list of positive integers, got {spec.shape!r}")
    if spec.loss == "ce" and len(spec.shape) != 1:
        raise ValueError(f"{path}.shape for ce must be [num_classes], got {spec.shape!r}")
    _number(spec.weight, f"{path}.weight")
