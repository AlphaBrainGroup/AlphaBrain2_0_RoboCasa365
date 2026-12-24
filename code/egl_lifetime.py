"""Guarded lifecycle repair for the pinned RoboSuite EGL runtime.

Call install() in each simulation process before constructing an environment.
No runtime files are modified. Every rendered camera is checked before pixels
can be returned; diagnostics() exposes a bounded recent history for the census.
"""
from collections import deque
import gc
import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path
import time


PATCH_VERSION = "egl-lifetime-3"
DEFAULT_SHININESS = 0.5
SOURCE_SHA256 = {
    "robosuite.environments.base": "5a8265704f91c4f7ac1a9cf07f8f532ba9df28b8d13eb5c08255acd2c9ca1c40",
    "robosuite.utils.binding_utils": "c8463cddb558f22247b1c8f202443ddeabe1469e5433b5b9d0eb7b938f32f480",
    "robosuite.renderers.context.egl_context": "72ff1e153da85b85a35ebd0350c4693d3b89ffd5e1f13ff49813b7a3ad4c51c6",
}
_STATE = None


def _address(context):
    if not context:
        return None
    value = getattr(context, "address", None)
    if value is None:
        raise RuntimeError("EGL context has no address; unsupported runtime binding")
    return int(value) or None


def _verify_sources(modules):
    hashes = {}
    for name, expected in SOURCE_SHA256.items():
        path = inspect.getsourcefile(modules[name])
        if not path:
            raise RuntimeError(f"Cannot verify runtime source: {name}")
        actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Refusing EGL repair: {name} source SHA256 {actual}, expected {expected}")
        hashes[name] = actual
    return hashes


def _patch_classes(base, binding, egl_module, gl, hashes):
    """Internal dependency seam for CPU tests; install() always checks hashes."""
    global _STATE
    egl = egl_module.EGL
    state = {"version": PATCH_VERSION, "source_sha256": hashes, "renders": 0, "render_checks": 0,
             "rebindings": 0, "freed_renderers": 0, "freed_sims": 0,
             "material_models_checked": 0, "material_models_repaired": 0,
             "material_repair_count": 0, "material_repairs": [],
             "failures": 0, "last_error": None, "history": deque(maxlen=128),
             "quarantined": [], "egl_module": egl_module, "gl": gl,
             "base_class": base.MujocoEnv}
    original_initialize = base.MujocoEnv._initialize_sim

    def fail(message):
        state["failures"] += 1
        state["last_error"] = str(message)
        raise RuntimeError("EGL lifetime check failed: " + str(message))

    def current():
        return _address(egl.eglGetCurrentContext())

    def check_current(expected, phase):
        actual = current()
        if expected is None or actual != expected:
            fail(f"{phase}: expected context {expected}, current {actual}")
        return actual

    def bind(gl_ctx, phase):
        expected = _address(getattr(gl_ctx, "_context", None))
        if expected is None:
            fail(f"{phase}: context has already been destroyed")
        gl_ctx.make_current()
        check_current(expected, phase)
        return expected

    def gl_error(phase, event):
        error = int(gl.glGetError())
        event["gl_error"] = error
        event["gl_error_phase"] = phase
        if error != 0:
            fail(f"{phase}: OpenGL error 0x{error:x}")
        return error

    def egl_free(self):
        context = getattr(self, "_context", None)
        own = _address(context)
        if own is None:
            return
        was_current = current() == own
        if was_current:
            if not egl.eglMakeCurrent(egl_module.EGL_DISPLAY, egl.EGL_NO_SURFACE,
                                      egl.EGL_NO_SURFACE, egl.EGL_NO_CONTEXT):
                fail(f"free: could not unbind owned context {own}")
        if not egl.eglDestroyContext(egl_module.EGL_DISPLAY, context):
            fail(f"free: could not destroy owned context {own}")
        self._context = None
        # Releasing a thread while a different context is current unbinds that
        # live context. Only release the binding we actually owned above.
        if was_current:
            egl.eglReleaseThread()

    def renderer_free(self):
        if getattr(self, "_egl_lifetime_freed", False) or getattr(self, "_egl_lifetime_freeing", False):
            return
        self._egl_lifetime_freeing = True
        previous = None
        own = None
        try:
            previous = egl.eglGetCurrentContext()
            gl_ctx = getattr(self, "gl_ctx", None)
            con = getattr(self, "con", None)
            own = _address(getattr(gl_ctx, "_context", None))
            if con is not None:
                if own is None:
                    fail("free: MjrContext exists without its owning EGL context")
                bind(gl_ctx, "before_mjr_free")
                # On an exception retain both con and its owning GL context.
                # Dropping con later under a foreign context can delete that
                # context's same-numbered GL objects through its native __del__.
                con.free()
                self.con = None
            if gl_ctx is not None:
                gl_ctx.free()
                self.gl_ctx = None
            for name in ("scn", "cam", "vopt", "pert"):
                if hasattr(self, name):
                    setattr(self, name, None)
            self._egl_lifetime_freed = True
            state["freed_renderers"] += 1
        except Exception as exc:
            state["last_error"] = "renderer cleanup: " + repr(exc)
            state["failures"] += 1
            raise
        finally:
            try:
                # A foreign current context stays usable after old-object GC.
                # Never restore the owned context after it has been destroyed.
                if _address(previous) is not None and _address(previous) != own:
                    if current() != _address(previous):
                        if not egl.eglMakeCurrent(egl_module.EGL_DISPLAY, egl.EGL_NO_SURFACE,
                                                 egl.EGL_NO_SURFACE, previous):
                            fail("free: failed to restore the previous EGL context")
                        check_current(_address(previous), "restore_previous")
                elif _address(previous) is None and current() == own and own is not None:
                    # Cleanup failed before destroying its context. Return the
                    # thread to its original unbound state before propagating.
                    if not egl.eglMakeCurrent(egl_module.EGL_DISPLAY, egl.EGL_NO_SURFACE,
                                             egl.EGL_NO_SURFACE, egl.EGL_NO_CONTEXT):
                        fail("free: failed to restore an unbound EGL thread")
            finally:
                self._egl_lifetime_freeing = False

    def renderer_del(self):
        try:
            renderer_free(self)
        except Exception:
            # Explicit sim.free fails loudly. A Python finalizer cannot safely
            # propagate; retain failed native resources rather than letting
            # their later destructors run under another environment's context.
            state["quarantined"].append(self)

    def sim_free(self):
        if getattr(self, "_egl_lifetime_freed", False):
            return
        renderer = getattr(self, "_render_context_offscreen", None)
        if renderer is not None:
            renderer.free()
        self._render_context_offscreen = None
        self.data = None
        self.model = None
        self._egl_lifetime_freed = True
        state["freed_sims"] += 1
        gc.collect()

    def initialize(self, *args, **kwargs):
        old_sim = getattr(self, "sim", None)
        if old_sim is not None:
            old_sim.free()
            self.sim = None
        result = original_initialize(self, *args, **kwargs)
        sim = self.sim
        # The pinned initializer compiles MjModel/MjData; _reset_internal later
        # creates MjrContext. Correct invalid visual coefficients before that
        # first GL upload/render, without changing XML assets or physics.
        if getattr(sim, "_render_context_offscreen", None) is not None:
            fail("material check must run before an offscreen render context exists")
        model = sim.model
        values = model.mat_shininess
        state["material_models_checked"] += 1
        state["material_repairs"] = []
        proposed = []
        for index in range(len(values)):
            value = float(values[index])
            if not math.isfinite(value):
                fail(f"material {index}: non-finite shininess {value!r}")
            if value < 0 or value > 1:
                name = binding.mujoco.mj_id2name(model._model, binding.mujoco.mjtObj.mjOBJ_MATERIAL, index)
                proposed.append({"index": index, "name": name,
                                 "old_value": value, "new_value": DEFAULT_SHININESS})
        # Validate the whole vector before mutating any entry; a nonfinite
        # value aborts initialization and is never replaced with a guess.
        for item in proposed:
            values[item["index"]] = item["new_value"]
        if proposed:
            state["material_repairs"] = proposed
            state["material_repair_count"] += len(proposed)
            state["material_models_repaired"] += 1
            print(json.dumps({"event": "material_shininess_repaired", "patch_version": PATCH_VERSION,
                              "policy": "invalid_to_mujoco_default", "default_shininess": DEFAULT_SHININESS,
                              "model_initialize": state["material_models_checked"],
                              "repairs": proposed}, allow_nan=False), flush=True)
        return result

    def render(self, width=None, height=None, *, camera_name=None, depth=False,
               mode="offscreen", device_id=-1, segmentation=False):
        # This is the pinned MjSim.render body, with current-context guards
        # inside its original non-reentrant render lock.
        camera_id = None if camera_name is None else self.model.camera_name2id(camera_name)
        if mode != "offscreen":
            raise ValueError("only offscreen supported for now")
        with binding._MjSim_render_lock:
            state["render_checks"] += 1
            renderer = getattr(self, "_render_context_offscreen", None)
            if renderer is None or getattr(renderer, "_egl_lifetime_freed", False):
                fail("render: no live offscreen renderer")
            before = current()
            expected = _address(getattr(renderer.gl_ctx, "_context", None))
            event = {"monotonic_ns": time.monotonic_ns(), "expected_context": expected,
                     "before_context": before, "after_context": None, "gl_error": None,
                     "ok": False}
            state["history"].append(event)
            try:
                bind(renderer.gl_ctx, "before_render")
                if before != expected:
                    state["rebindings"] += 1
                gl_error("before_render", event)
                renderer.render(width=width, height=height, camera_id=camera_id, segmentation=segmentation)
                check_current(expected, "after_render")
                gl_error("after_render", event)
                pixels = renderer.read_pixels(width, height, depth=depth, segmentation=segmentation)
                event["after_context"] = check_current(expected, "after_read_pixels")
                gl_error("after_read_pixels", event)
                event["ok"] = True
                state["renders"] += 1
                return pixels
            except Exception as exc:
                state["failures"] += 1
                state["last_error"] = "render: " + repr(exc)
                event["error"] = repr(exc)
                event["after_context"] = current()
                raise

    egl_module.EGLGLContext.free = egl_free
    binding.MjRenderContext.free = renderer_free
    binding.MjRenderContext.__del__ = renderer_del
    binding.MjSim.free = sim_free
    binding.MjSim.render = render
    base.MujocoEnv._initialize_sim = initialize
    base.MujocoEnv._egl_lifetime_version = PATCH_VERSION
    _STATE = state
    return state


def install():
    """Verify the exact audited sources, then install once in this process."""
    modules = {name: importlib.import_module(name) for name in SOURCE_SHA256}
    hashes = _verify_sources(modules)
    base = modules["robosuite.environments.base"]
    if _STATE is not None:
        if (_STATE["base_class"] is not base.MujocoEnv
                or getattr(base.MujocoEnv, "_egl_lifetime_version", None) != PATCH_VERSION):
            raise RuntimeError("EGL repair state differs from the active runtime")
        return {"version": PATCH_VERSION, "source_sha256": hashes, "already_installed": True}
    from OpenGL import GL
    _patch_classes(base, modules["robosuite.utils.binding_utils"],
                   modules["robosuite.renderers.context.egl_context"], GL, hashes)
    return {"version": PATCH_VERSION, "source_sha256": hashes, "already_installed": False}


def diagnostics(env=None):
    """JSON-safe current/owned context addresses, GL error and bounded history.

    glGetError consumes the current GL error flag; call only outside env.step.
    A missing/mismatched context is reported, never repaired by this observer.
    """
    if _STATE is None:
        raise RuntimeError("EGL lifetime repair has not been installed")
    state = _STATE
    egl = state["egl_module"].EGL
    current = _address(egl.eglGetCurrentContext())
    renderer = None
    if env is not None:
        inner = getattr(env, "unwrapped", env)
        if not hasattr(inner, "sim"):
            inner = getattr(inner, "env", inner)
        renderer = getattr(getattr(inner, "sim", None), "_render_context_offscreen", None)
    expected = _address(getattr(getattr(renderer, "gl_ctx", None), "_context", None))
    error = int(state["gl"].glGetError()) if current is not None else None
    matches = current is not None and current == expected if env is not None else current is not None
    valid = matches and error == 0 and state["failures"] == 0 and not state["quarantined"]
    return {"patch_version": PATCH_VERSION, "valid": bool(valid), "render_checks": state["render_checks"],
            "version": PATCH_VERSION, "current_context": current, "expected_context": expected,
            "context_matches": current is not None and current == expected if env is not None else None,
            "gl_error": error, "renders": state["renders"], "rebindings": state["rebindings"],
            "freed_renderers": state["freed_renderers"], "freed_sims": state["freed_sims"],
            "material_repair_count": state["material_repair_count"],
            "material_models_checked": state["material_models_checked"],
            "material_models_repaired": state["material_models_repaired"],
            "material_repairs": list(state["material_repairs"]),
            "failures": state["failures"], "last_error": state["last_error"],
            "quarantined_contexts": len(state["quarantined"]), "recent_renders": list(state["history"])}
