"""Small RoboCasa runtime helpers used by the V2 benchmark adapter.

The simulator compatibility patch applies only to the loaded package after a source hash check.
NumPy and simulator imports stay at use sites; protocol inspection does not load a simulator environment.
"""

import hashlib
import importlib
import inspect
from importlib import metadata
import json
import math
import os
import textwrap

from scripts.v2.eval.embodiments.robocasa import CAMERA_KEYS

COMPATIBILITY_ID = "counter_regions_preserve_source_order_v1"
UPSTREAM_METHOD_SHA256 = "c87d0353b3605b40e85c061bec6c1311a63c761c59197b4409a02e7045539de2"
# Simulator revisions for compatibility checks.
SIMULATOR_COMMITS = {"robocasa": "56e355ccc64389dfc1b8a61a33b9127b975ba681",
                     "robosuite": "aaa8b9b214ce8e77e82926d677b4d61d55e577ab"}
ROBOCASA_COMMITS_BY_VERSION = {
    "1.0.0": SIMULATOR_COMMITS["robocasa"],
    "1.0.1": "4f8a2980def75a55dff96b990745b83540425f09",
}


def _stable_method_source(source):
    if hashlib.sha256(source.encode()).hexdigest() != UPSTREAM_METHOD_SHA256:
        raise ValueError("Counter.get_reset_regions source changed; review the compatibility fix")
    old = "valid_geoms = list(set(valid_geoms))"
    if source.count(old) != 1:
        raise ValueError("Expected exactly one unordered counter-region deduplication")
    return source.replace(old, "valid_geoms = list(dict.fromkeys(valid_geoms))")


def stabilize_counter_regions():
    from robocasa.models.fixtures import counter

    method = counter.Counter.get_reset_regions
    if getattr(method, "_alphabrain_compatibility", None) == COMPATIBILITY_ID:
        return
    namespace = {}
    source = _stable_method_source(inspect.getsource(method))
    exec(compile(textwrap.dedent(source), __file__, "exec"), vars(counter), namespace)
    method = namespace["get_reset_regions"]
    method._alphabrain_compatibility = COMPATIBILITY_ID
    counter.Counter.get_reset_regions = method


def configure_simulator():
    for key, value in {
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "PYNPUT_BACKEND": "dummy",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }.items():
        os.environ.setdefault(key, value)


def pinned_commits(runtime_root):
    if runtime_root:
        with open(os.path.join(runtime_root, "manifest.json"), encoding="utf-8") as manifest:
            return json.load(manifest)["source_revisions"]

    commits = {}
    for name in SIMULATOR_COMMITS:
        info = metadata.distribution(name).read_text("direct_url.json") or "{}"
        commits[name] = json.loads(info).get("vcs_info", {}).get("commit_id")
    return commits


def check_simulator_versions():
    """Check the pinned simulator contract after the simulator environment starts."""
    runtime_root = os.environ.get("ALPHABRAIN_ROBOCASA_RUNTIME")
    commits = pinned_commits(runtime_root)
    versions = {}
    for name, pinned in SIMULATOR_COMMITS.items():
        commit = commits.get(name)
        allowed = ROBOCASA_COMMITS_BY_VERSION.values() if name == "robocasa" else (pinned,)
        if commit not in allowed:
            raise ValueError(f"Unsupported {name} commit {commit}. Expected one of {tuple(allowed)}")
        version = importlib.import_module(name).__version__ if runtime_root else metadata.version(name)
        if name == "robocasa" and ROBOCASA_COMMITS_BY_VERSION.get(version) != commit:
            raise ValueError(f"RoboCasa version {version} does not match commit {commit}")
        versions[name] = {"version": version, "commit": commit}
    if metadata.version("mujoco") != "3.3.1":
        raise ValueError("MuJoCo must be 3.3.1")
    versions["mujoco"] = metadata.version("mujoco")
    versions["gymnasium"] = metadata.version("gymnasium")
    return versions


def environment_contract(environment):
    """Fixed simulation and controller settings."""
    import robosuite.macros as macros

    inner = environment.unwrapped.env
    if (type(inner.robots[0].robot_model).__name__ != "PandaOmron"
            or inner.control_freq != 20 or inner.model_timestep != .002
            or macros.SIMULATION_TIMESTEP != .002 or not inner.ignore_done
            or list(inner.obj_registries) != ["objaverse", "lightwheel"]
            or inner.obj_instance_split != "target" or inner.randomize_cameras):
        raise ValueError("RoboCasa scene differs from the frozen physical/camera protocol")
    controller = inner.robots[0].composite_controller_config["body_parts"]["right"]
    if (controller["type"] != "OSC_POSE" or controller["input_type"] != "delta"
            or controller["input_ref_frame"] != "base"):
        raise ValueError("RoboCasa requires OSC_POSE delta commands in the base frame")


def native_state(_environment, observation):
    """Pack the published RoboCasa Gym proprioception as state16."""
    import numpy as np

    values = []
    for key, width in (("base_position", 3), ("base_rotation", 4),
                       ("end_effector_position_relative", 3), ("end_effector_rotation_relative", 4),
                       ("gripper_qpos", 2)):
        value = np.asarray(observation["state." + key], dtype=np.float64)
        if value.shape != (width,):
            raise ValueError(f"Invalid RoboCasa state field {key}: {value.shape}")
        values.append(value)
    state = np.concatenate(values)
    if (state.shape != (16,) or not np.isfinite(state).all()
            or np.linalg.norm(state[3:7]) == 0 or np.linalg.norm(state[10:14]) == 0):
        raise ValueError("RoboCasa simulator returned an invalid native state")
    return state


def policy_observation(observation, *, state, initial_state, yaw_start, yaw, mount, task):
    """Convert RoboCasa's raw observation to the V2 example payload."""
    import numpy as np

    instruction = observation["annotation.human.task_description"]
    if not isinstance(instruction, str) or not instruction.strip() or instruction.strip() == task:
        raise ValueError("RoboCasa requires a scene-specific natural-language instruction")
    result = {"state": {"state": state, "initial_state": initial_state,
                        "yaw_start": yaw_start, "yaw": yaw, "base_valid": True, "mount": mount},
              "instruction": instruction, "images": []}
    for key in CAMERA_KEYS:
        camera = key.removeprefix("observation.images.")
        image = np.asarray(observation["video." + camera])
        if image.shape != (256, 256, 3) or image.dtype != np.uint8:
            raise ValueError(f"Invalid RoboCasa RGB camera {camera}: {image.shape} {image.dtype}")
        # The RoboCasa Gym wrapper already flips vertically, like the dataset.
        result["images"].append(np.ascontiguousarray(image))
    return result


def base_yaw(quaternion_xyzw):
    x, y, z, w = quaternion_xyzw
    norm = x*x + y*y + z*z + w*w
    return math.atan2(2 * (w*z + x*y), norm - 2 * (y*y + z*z))


def sampling_seed(scene_seed, query=0, training_seed=42):
    import numpy as np
    return int(np.random.SeedSequence([int(scene_seed), int(query), int(training_seed)]).generate_state(1)[0])


def camera_mount(environment, camera_name="robot0_agentview_left"):
    """Read the fixed camera mount from the loaded MuJoCo model."""
    import numpy as np

    inner = environment.unwrapped.env
    model = inner.sim.model
    camera_id = model.camera_name2id(camera_name)
    body_id = int(model.cam_bodyid[camera_id])
    parent_name = model.body_id2name(body_id)
    if parent_name != "mobilebase0_support":
        raise ValueError(f"{camera_name} must be mounted on mobilebase0_support, got {parent_name}")
    return {"position": np.asarray(model.cam_pos[camera_id], dtype=np.float64),
            "quaternion_wxyz": np.asarray(model.cam_quat[camera_id], dtype=np.float64),
            "width": 256, "height": 256, "fovy_degrees": float(model.cam_fovy[camera_id])}

