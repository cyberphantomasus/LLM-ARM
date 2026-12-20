"""The live camera view: frames at a fixed rate of simulated time, paced to the wall clock."""

from __future__ import annotations

import io
import time
from collections.abc import Callable

import numpy as np
from PIL import Image

from llm_arm.sim.env import ArmEnv

_IDLE_S = 0.1  # a pause between physics steps longer than this is idle time, not lag


def encode_jpeg(pixels: np.ndarray, quality: int = 85) -> bytes:
    """An RGB image (height x width x 3, uint8) as JPEG bytes."""
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


class LiveView:
    """A step callback that calls ``capture()`` every ``1/fps`` s of simulated time.

    With ``realtime`` set (the default) it also sleeps before each frame until the wall clock
    has caught up, so the arm moves at real speed, as in ``llm-arm-server --viewer``:

    - a frame more than one period late is skipped, so slow rendering costs frames rather
      than speed;
    - time the physics spends idle (waiting for the model) is not made up afterwards.

    Without ``realtime`` every frame is captured and nothing waits.
    """

    def __init__(
        self,
        env: ArmEnv,
        capture: Callable[[], None],
        *,
        fps: int = 25,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.env = env
        self.capture = capture
        self.realtime = True
        self._period = 1.0 / fps
        self._clock = clock
        self._sleep = sleep
        self.resync()
        env.add_step_callback(self._on_step)

    def resync(self) -> None:
        """Start afresh from the current simulated time, e.g. after ``env.reset()``."""
        self._next = self.env.time
        self._last_wall = self._clock()
        self._offset = self._last_wall - self.env.time

    def close(self) -> None:
        self.env.remove_step_callback(self._on_step)

    def _on_step(self, env: ArmEnv) -> None:
        if not self.realtime:
            if self._frame_due(env):
                self.capture()
            return
        now = self._clock()
        if now - self._last_wall > _IDLE_S:  # the physics waited (for the model): go on from here
            self._offset = now - env.time
        self._last_wall = now
        if not self._frame_due(env):
            return
        lag = now - (env.time + self._offset)
        if lag < 0:
            self._sleep(-lag)
        if lag < self._period:  # on time, or late by less than a frame
            self.capture()
        self._last_wall = self._clock()  # the sleep and the render were not idle time

    def _frame_due(self, env: ArmEnv) -> bool:
        if env.time < self._next - 1e-9:
            return False
        self._next += self._period
        if self._next <= env.time:
            self._next = env.time + self._period
        return True
