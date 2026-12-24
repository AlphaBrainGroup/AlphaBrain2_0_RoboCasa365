"""Full Target50 creation with pinned tasks' own object registries.
"""
import random

from scripts.v2.eval.benchmarks import robocasa_runtime as runtime


# Audited from the pinned commit's task __init__; remaining Target50 tasks use
# Kitchen's (objaverse, lightwheel) default. check_simulator_versions pins code.
TASK_REGISTRIES = {
    "GarnishPancake": ("aigen", "objaverse", "lightwheel"),
    "PortionHotDogs": ("aigen", "lightwheel", "objaverse"),
}


def expected_object_registries(task):
    from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
    if task not in TASK_SET_REGISTRY["target50"]:
        raise ValueError(f"Task is not in pinned Target50: {task}")
    return TASK_REGISTRIES.get(task, ("objaverse", "lightwheel"))


def environment_contract(environment, task, *, split):
    """Preserve the physical/camera contract, validate task-default registries."""
    import robosuite.macros as macros

    inner = environment.unwrapped.env
    registries = tuple(inner.obj_registries)
    if (type(inner.robots[0].robot_model).__name__ != "PandaOmron"
            or inner.control_freq != 20 or inner.model_timestep != .002
            or macros.SIMULATION_TIMESTEP != .002 or not inner.ignore_done
            or registries != expected_object_registries(task)
            or inner.obj_instance_split != split or inner.randomize_cameras):
        raise ValueError("RoboCasa scene differs from pinned Target50 task/physical/camera protocol")
    controller = inner.robots[0].composite_controller_config["body_parts"]["right"]
    if (controller["type"] != "OSC_POSE" or controller["input_type"] != "delta"
            or controller["input_ref_frame"] != "base"):
        raise ValueError("RoboCasa requires OSC_POSE delta commands in the base frame")


def create_episode(policy_environment, episode):
    """Return the same env/observation/native-state tuple as the six-scene adapter.

    Used inside measured_target50.Environment._create_episode before its timing
    and trace instrumentation. The policy contract and action conversion remain
    inherited from the repository adapter.
    """
    import gymnasium as gym
    import numpy as np
    import robocasa  # noqa: F401
    from data_engine.loading.semantics.robocasa_camera import base_camera
    from robocasa.utils.dataset_registry_utils import get_task_horizon

    runtime.check_simulator_versions()
    if get_task_horizon(episode["task"]) != episode["horizon"]:
        raise ValueError("RoboCasa task horizon changed")
    split = policy_environment.config["scene_split"]
    seed = episode["scene_seed"]
    random.seed(seed)
    np.random.seed(seed)
    # Omit obj_registries intentionally: each pinned task owns its official
    # default, including the two tasks requiring the aigen registry.
    env = gym.make("robocasa/" + episode["task"], split=split, seed=seed)
    ready = False
    try:
        observation, _ = env.reset()
        environment_contract(env, episode["task"], split=split)
        policy_environment.mount = runtime.camera_mount(env)
        policy_environment.R_base_camera = base_camera(policy_environment.mount)[:3, :3]
        state = runtime.native_state(env, observation)
        ready = True
        return env, observation, state
    finally:
        if not ready:
            env.close()
