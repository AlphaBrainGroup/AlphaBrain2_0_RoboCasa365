"""RoboCasa365 rollout measurements."""
import hashlib
import json
import os
import time
from pathlib import Path

from scripts.v2.eval.benchmarks import robocasa as base
from target50_video import EpisodeVideo, FRAME_STRIDE
from egl_init_gate import initialization_slot

prepare_worker = base.prepare_worker


def episodes(config):
    if config["max_steps"] is not None:
        raise ValueError("Timing runs must execute complete episodes")
    return [{**scene, "group": "all" if config.get("interleave") else scene["task"]}
            for scene in config["scenes"]]


def summarize(records):
    result = base.summarize(records)
    return {**result, "total_steps": sum(r["steps"] for r in records),
            "total_queries": sum(r["queries"] for r in records),
            "videos": {r["episode_id"]: r["video"] for r in records if r.get("video")},
            "video_errors": {r["episode_id"]: r["video_error"] for r in records if r.get("video_error")},
            "timing_protocol": "robocasa365_multitask_pretrain"}


def retry_episode(record):
    return bool(record.get("video_error"))


class Environment(base.Environment):
    def __init__(self, config, context):
        super().__init__(config, context)
        local = Path(os.environ.get("RC_MEASUREMENT_LOCAL_OUTPUT", context.output))
        local.mkdir(parents=True, exist_ok=True)
        self.progress_path = local / f"progress-worker-{context.index}.json"
        self.total_steps = 0
        self.step_events = None
        self.last_progress = 0
        self.record_episodes = set(config.get("record_video_episodes", ()))
        self.video_directory = Path(config["video_directory"]) if "video_directory" in config else context.output / "videos"
        self.video = None
        self.video_error = None
        if config.get("trace_steps"):
            self.step_events = (local / f"step-events-worker-{context.index}.csv").open("w", buffering=1)
        original = self.client.infer

        def timed_infer(payload):
            start = time.monotonic()
            response = original(payload)
            self.query_seconds.append(time.monotonic() - start)
            if len(self.query_seconds) == 1 or len(self.query_seconds) % 10 == 0:
                self._progress("executing")
            return response

        self.client.infer = timed_infer

    def _progress(self, phase):
        updated = time.monotonic()
        data = {"task": self.current["task"], "episode_id": self.current["episode_id"],
                "phase": phase, "queries": len(self.query_seconds),
                "elapsed_s": updated - self.episode_start,
                "worker": self.context.index, "port": self.context.port,
                "render_gpu": self.context.render_gpu, "pid": os.getpid(),
                "updated_unix": time.time(), "updated_monotonic": updated}
        data["total_steps"] = self.total_steps
        temporary = self.progress_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data) + "\n")
        temporary.replace(self.progress_path)

    def _create_episode(self, episode):
        start = time.monotonic()
        # Creation/reset produces the first rendered observation. Release the
        # node-local slot before any policy query or environment action step.
        with initialization_slot(self.context.render_gpu, progress=self._progress):
            if self.config.get("object_registry_protocol") == "task_default":
                from full_target50_runtime import create_episode
                env, observation, state = create_episode(self, episode)
            else:
                env, observation, state = super()._create_episode(episode)
        self.object_registries = list(env.unwrapped.env.obj_registries)
        metadata = env.unwrapped.env.get_ep_meta()
        self.layout_id = int(metadata["layout_id"])
        self.style_id = int(metadata["style_id"])
        if self.video is not None:
            self._video_frame(observation)
        if self.step_events is not None or self.video is not None:
            original_step = env.step
            steps = 0

            def measured_step(action):
                nonlocal steps
                result = original_step(action)
                steps += 1
                if self.step_events is not None:
                    self.total_steps += 1
                    self.step_events.write(f"{time.monotonic_ns()},{self.total_steps}\n")
                    if self.total_steps % 5 == 0:
                        self.step_events.flush()
                    if time.monotonic() - self.last_progress >= 1:
                        self.last_progress = time.monotonic()
                        self._progress("executing")
                if self.video is not None and (steps % FRAME_STRIDE == 0 or result[2] or result[3] or result[4]["success"]):
                    self._video_frame(result[0])
                return result

            env.step = measured_step
        self.reset_seconds = time.monotonic() - start
        self.initial_state_sha256 = hashlib.sha256(state.tobytes()).hexdigest()
        if self.config.get("record_scene_identity"):
            inner = env.unwrapped.env
            scene = hashlib.sha256(inner.model.get_xml().encode("utf-8"))
            scene.update(inner.sim.get_state().flatten().tobytes())
            scene.update(observation["annotation.human.task_description"].encode("utf-8"))
            self.initial_scene_sha256 = scene.hexdigest()
        self._progress("reset_complete")
        return env, observation, state

    def _video_frame(self, observation):
        try:
            self.video.frame(observation)
        except Exception as error:
            self.video_error = f"{type(error).__name__}: {error}"
            self._finish_video(False)

    def _finish_video(self, publish):
        if self.video is None:
            return None
        writer, self.video = self.video, None
        try:
            return writer.finish(publish)
        except Exception as error:
            if self.video_error is None:
                self.video_error = f"{type(error).__name__}: {error}"
            return None

    def run(self, episode):
        self.current = episode
        self.query_seconds = []
        self.video_error = None
        if episode["episode_id"] in self.record_episodes:
            try:
                self.video = EpisodeVideo(self.video_directory, episode["episode_id"])
            except Exception as error:
                self.video_error = f"{type(error).__name__}: {error}"
        self.episode_start = time.monotonic()
        self._progress("resetting")
        print("EPISODE_START", episode["episode_id"], "gpu", self.context.render_gpu, flush=True)
        try:
            result = super().run(episode)
        except BaseException:
            self._finish_video(False)
            self._progress("error")
            raise
        video = self._finish_video(True)
        if video is not None:
            result["video"] = video
        if self.video_error is not None:
            result["video_error"] = self.video_error
            print("EPISODE_VIDEO_ERROR", episode["episode_id"], self.video_error, flush=True)
        self._progress("complete")
        print("EPISODE_COMPLETE", episode["episode_id"], result, flush=True)
        return {**result, "reset_seconds": self.reset_seconds,
                "inference_seconds": sum(self.query_seconds),
                "object_registries": self.object_registries,
                "scene_split": self.config["scene_split"],
                "layout_id": self.layout_id, "style_id": self.style_id,
                "initial_state_sha256": self.initial_state_sha256,
                **({"initial_scene_sha256": self.initial_scene_sha256}
                   if self.config.get("record_scene_identity") else {})}

    def close(self):
        self._finish_video(False)
        if self.step_events is not None:
            self.step_events.close()
        super().close()
