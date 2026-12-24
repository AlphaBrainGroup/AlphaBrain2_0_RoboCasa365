"""RoboCasa365 V2 benchmark adapter.

Numerical and simulator imports wait for worker initialization and simulator environment configuration.
"""

import os
from pathlib import Path
import random
import socket
import math

from scripts.v2.eval.embodiments import robocasa as robocasa_embodiment
from deployment.model_server.tools import websocket_policy_client
from . import robocasa_runtime
from ..rollout.results import summarize_counts


SIM_PYTHON_ENV = "ROBOCASA_PYTHON"
REPLAN_STEPS = 15


def simulation_environment(environment):
    environment = dict(environment)
    root = Path(__file__).resolve().parents[4]
    loader = root / "vendor" / "data_engine" / "current" / "DataLoader"
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = os.pathsep.join(str(path) for path in (loader, existing) if path)
    return environment


def prepare_worker(render_gpu):
    robocasa_runtime.configure_simulator()
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(int(render_gpu))
    return int(render_gpu)


def episodes(config):
    # Match the reference rollout's longest-first scheduling; seeds identify scenes.
    return [{**scene, "group": scene["episode_id"]}
            for scene in sorted(config["scenes"], key=lambda scene: -scene["horizon"])]


def summarize(records):
    # The shared result publisher checks episode counts but ignores benchmark
    # completeness flags. Retain diagnostic traces, but never publish their rate.
    if any(not record["complete_episode"] for record in records):
        raise ValueError(
            "RoboCasa diagnostic limit left incomplete episodes; "
            "see episodes.jsonl; no success rate published"
        )
    return {**summarize_counts(records, "task"), "complete_episodes": True}


def _native_to_env(command):
    """DataLoader/native [base4, mode, arm6, gripper] -> RoboCasa action dict."""
    import numpy as np
    from robocasa.utils.env_utils import convert_action

    native = np.asarray(command, dtype=np.float32)
    openpi = np.empty(12, dtype=np.float32)
    openpi[0:3], openpi[3:6], openpi[6] = native[5:8], native[8:11], native[11]
    openpi[7:11], openpi[11] = native[0:4], native[4]
    return convert_action(openpi)


def _unwrap(previous, current):
    return previous + (current - previous + math.pi) % (2 * math.pi) - math.pi


def advance(env, full_chunk, *, steps, limit, replan_steps, representation, R_base_camera,
            yaw, anchor_yaw, requires_step_context=True, observation_callback=None):
    """Execute one replan prefix with conversion only for camera-frame targets."""
    success = terminated = truncated = False
    reason = None
    count = min(replan_steps, len(full_chunk), limit - steps)
    if count <= 0:
        raise ValueError("Cannot advance an empty chunk or a completed episode")
    for index in range(count):
        if requires_step_context:
            converted = robocasa_embodiment.commands_from_chunk(full_chunk, R_base_camera,
                representation=representation, base_yaw_since_anchor=yaw - anchor_yaw)
            command = converted[index]
        else:
            command = full_chunk[index]
        observation, _, terminated, truncated, info = env.step(_native_to_env(command))
        steps += 1
        success = bool(info["success"])
        state = robocasa_runtime.native_state(env, observation)
        yaw = _unwrap(yaw, robocasa_runtime.base_yaw(state[3:7]))
        if observation_callback is not None:
            observation_callback(observation, state, steps)
        if success or terminated or truncated or steps >= limit:
            reason = (
                "success" if success else "terminated" if terminated else
                "truncated" if truncated else "horizon"
            )
            break
    return {"observation": observation, "state": state, "steps": steps, "yaw": yaw,
            "success": success, "terminated": bool(terminated),
            "truncated": bool(truncated), "reason": reason}


def _policy_contract(metadata):
    horizon = metadata.get("execution_horizon")
    action_horizon = metadata.get("action_horizon")
    representation = metadata.get("representation")
    action_space = metadata.get("action_space")
    requires_context = metadata.get("requires_step_context")
    camera = action_space == "robocasa_camera_targets" and requires_context is True
    native = (
        action_space == robocasa_embodiment.NATIVE_ACTION_SPACE
        and requires_context is False and representation == "sequential"
    )
    valid = (
        type(horizon) is int and horizon >= 1
        and type(action_horizon) is int and action_horizon >= horizon
        and metadata.get("action_dim") == 12
        and (camera or native)
        and representation in ("sequential", "relative_to_current")
    )
    if not valid:
        raise ValueError("server RoboCasa action contract is invalid")
    if metadata.get("warm_prior") is not None:
        from scripts.v2.infer.warm_prior import validate_metadata
        validate_metadata(metadata["warm_prior"], action_horizon, horizon)
    return horizon, action_horizon, representation, requires_context


class Environment:
    def __init__(self, config, context):
        robocasa_runtime.configure_simulator()
        robocasa_runtime.check_simulator_versions()
        self.config, self.context = config, context
        self.client = websocket_policy_client.WebsocketClientPolicy(context.host, context.port)
        self.session = f"{socket.gethostname()}:{os.getpid()}:{context.index}"
        metadata = self.client.get_server_metadata()
        try:
            (self.horizon, self.action_horizon, self.representation,
             self.requires_step_context) = _policy_contract(metadata)
            self.warm_prior = None
            if metadata.get("warm_prior") is not None:
                from scripts.v2.infer.warm_prior import validate_metadata
                self.warm_prior = validate_metadata(metadata["warm_prior"], self.action_horizon,
                                                   self.config["replan_steps"])
            self.observation_history = metadata.get('resolved_loading_config', {}).get('observation_history')
            if self.observation_history is not None and self.requires_step_context:
                raise ValueError('Observation history currently requires native RoboCasa commands')
        except ValueError:
            self.client.close()
            raise

    def _create_episode(self, episode):
        import gymnasium as gym
        import numpy as np
        import robocasa  # noqa: F401
        from robocasa.utils.dataset_registry_utils import get_task_horizon
        if get_task_horizon(episode["task"]) != episode["horizon"]:
            raise ValueError("RoboCasa task horizon changed")
        robocasa_runtime.stabilize_counter_regions()
        seed = episode["scene_seed"]
        random.seed(seed)
        np.random.seed(seed)
        env = gym.make("robocasa/" + episode["task"], split="target", seed=seed,
                       obj_registries=("objaverse", "lightwheel"))
        ready = False
        try:
            observation, _ = env.reset(seed=seed)
            robocasa_runtime.environment_contract(env)
            self.mount = robocasa_runtime.camera_mount(env)
            from data_engine.loading.semantics.robocasa_camera import base_camera
            self.R_base_camera = base_camera(self.mount)[:3, :3]
            state = robocasa_runtime.native_state(env, observation)
            ready = True
            return env, observation, state
        finally:
            if not ready:
                env.close()

    def run(self, episode):
        import numpy as np
        env, observation, state = self._create_episode(episode)
        initial_state, yaw_start = state.copy(), robocasa_runtime.base_yaw(state[3:7])
        yaw = yaw_start
        seed = robocasa_runtime.sampling_seed(episode["scene_seed"])
        limit = episode["horizon"]
        if self.config["max_steps"] is not None:
            limit = min(limit, self.config["max_steps"])
        steps, queries, success, terminated, truncated, reason = 0, 0, False, False, False, None
        ensemble = None
        if (half_life := self.config.get("temporal_ensemble_half_life_chunks")) is not None:
            if self.requires_step_context or self.representation != "sequential" or self.warm_prior is not None:
                env.close()
                raise ValueError("Temporal ensembling requires independent native sequential chunks")
            from .temporal_ensemble import TemporalEnsemble

            ensemble = TemporalEnsemble(min(self.config["replan_steps"], self.horizon), half_life)
        history = None
        if getattr(self, 'observation_history', None) is not None:
            from .observation_history import ObservationHistory
            history = ObservationHistory(self.observation_history)
            history.append(observation, state, 0)
        try:
            while steps < limit and not success and not terminated and not truncated:
                example = robocasa_runtime.policy_observation(
                    observation, state=state, initial_state=initial_state,
                    yaw_start=yaw_start, yaw=yaw, mount=self.mount,
                    task=episode["task"])
                example.update({"session": self.session, "seed": seed,
                                "episode_start": steps == 0})
                if getattr(self, "warm_prior", None) is not None:
                    example.update(warm_prior_step=queries,
                                   warm_prior_execution_steps=self.config["replan_steps"],
                                   warm_prior_steps=self.warm_prior["runtime_warm_steps"])
                if history is not None:
                    example['observation_history'] = history.payload()
                response = self.client.infer({"examples": [example]})
                actions = np.asarray(response.get("actions"))
                if actions.shape != (1, self.action_horizon, 12):
                    raise ValueError(f"invalid RoboCasa actions shape {actions.shape}")
                chunk = actions[0] if ensemble is None else ensemble.blend(steps, actions[0])
                result = advance(env, chunk, steps=steps, limit=limit,
                    replan_steps=(self.config["replan_steps"] if getattr(self, "warm_prior", None) is not None
                                  else min(self.config["replan_steps"], self.horizon)),
                    representation=self.representation, R_base_camera=self.R_base_camera,
                    yaw=yaw, anchor_yaw=yaw, requires_step_context=self.requires_step_context,
                    observation_callback=history.append if history is not None else None)
                observation, state, steps, yaw = (result[key]
                    for key in ("observation", "state", "steps", "yaw"))
                success, terminated, truncated, reason = (result[key]
                    for key in ("success", "terminated", "truncated", "reason"))
                queries += 1
        finally:
            env.close()
        diagnostic = (steps == limit and limit < episode["horizon"]
                      and not success and not terminated and not truncated)
        return {"success": success, "steps": steps, "terminated": bool(terminated),
                "truncated": bool(truncated),
                "reason": "diagnostic_limit" if diagnostic else reason or "horizon",
                "complete_episode": not diagnostic, "queries": queries}

    def close(self):
        self.client.close()

