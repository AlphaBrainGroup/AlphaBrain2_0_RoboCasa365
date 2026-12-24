"""Record the first trial of a few Target50 tasks from the existing observations."""

import os
from pathlib import Path
from shutil import which
import subprocess


TASKS = ("CoffeeSetupMug", "CloseToasterOvenDoor", "ArrangeBreadBasket")
CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
FPS = 5
FRAME_STRIDE = 4  # Target50 runs at 20 Hz.


def recording_cases(scenes):
    requested = os.environ.get("EVAL_VIDEO_TASKS")
    if requested == "all":
        return [scene for scene in scenes if scene["trial"] == 0]
    tasks = set(TASKS) if requested is None else {task.strip() for task in requested.split(",") if task.strip()}
    if requested is not None:
        unknown = tasks - {scene["task"] for scene in scenes}
        if unknown:
            raise ValueError(f"Unknown EVAL_VIDEO_TASKS: {sorted(unknown)}")
    return [scene for scene in scenes if scene["trial"] == 0 and scene["task"] in tasks]


def ffmpeg_path():
    binary = which("ffmpeg")
    if binary:
        return binary
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


class EpisodeVideo:
    def __init__(self, directory, episode_id):
        self.path = Path(directory) / f"{episode_id}.mp4"
        self.partial = self.path.with_suffix(f".{os.getpid()}.part.mp4")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.process = None

    def frame(self, observation):
        import numpy as np

        rgb = np.concatenate([observation["video." + key] for key in CAMERAS], axis=1)
        if self.process is None:
            if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
                raise ValueError("Expected uint8 RGB camera frames")
            height, width = rgb.shape[:2]
            self.process = subprocess.Popen(
                [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", "-threads", "1",
                 "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
                 "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
                 "-preset", "veryfast", "-threads", "1", "-pix_fmt", "yuv420p", "-movflags",
                 "+faststart", str(self.partial)],
                stdin=subprocess.PIPE,
            )
        self.process.stdin.write(rgb.tobytes())

    def finish(self, publish):
        if self.process is None:
            return None
        process, self.process = self.process, None
        try:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                code = process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise RuntimeError("FFmpeg did not finish recording within 30 seconds") from None
            if publish:
                if code or not self.partial.is_file() or not self.partial.stat().st_size:
                    raise RuntimeError(f"FFmpeg failed to write {self.path.name} (exit {code})")
                self.partial.replace(self.path)
                return str(self.path)
        finally:
            self.partial.unlink(missing_ok=True)
