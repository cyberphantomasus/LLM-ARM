"""Offscreen rendering of the simulation to an MP4 file."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import mujoco

from llm_arm.sim.env import ArmEnv


class VideoRecorder:
    """Records a scene camera at a fixed rate of *simulated* time.

    The recorder is a step callback, so frames only exist while the physics runs:
    the time an LLM spends thinking between tool calls doesn't show up in the video.
    """

    def __init__(
        self,
        env: ArmEnv,
        path: str | Path,
        *,
        camera: str = "angled",
        width: int = 640,
        height: int = 480,
        fps: int = 30,
    ) -> None:
        self.env = env
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.camera = camera
        self.frames_written = 0
        self._period = 1.0 / fps
        self._renderer = mujoco.Renderer(env.model, height=height, width=width)
        self._writer = imageio.get_writer(
            self.path,
            fps=fps,
            codec="libx264",
            quality=7,
            macro_block_size=16,
            ffmpeg_log_level="error",
        )
        self._next_time = env.time
        self._closed = False
        env.add_step_callback(self._on_step)
        self.capture()

    def _on_step(self, env: ArmEnv) -> None:
        if env.time >= self._next_time - 1e-9:
            self.capture()

    def capture(self) -> None:
        """Write the current view as the next frame."""
        self._renderer.update_scene(self.env.data, camera=self.camera)
        self._writer.append_data(self._renderer.render())
        self.frames_written += 1
        self._next_time += self._period
        if self._next_time <= self.env.time:  # time jumped (e.g. a reset): resynchronise
            self._next_time = self.env.time + self._period

    def close(self) -> int:
        """Finish the file and release the renderer; returns the number of frames written."""
        if not self._closed:
            self._closed = True
            self.env.remove_step_callback(self._on_step)
            self._writer.close()
            self._renderer.close()
        return self.frames_written

    def __enter__(self) -> VideoRecorder:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
