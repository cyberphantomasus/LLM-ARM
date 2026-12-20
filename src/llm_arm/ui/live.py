"""The live camera view: frames at a fixed rate of simulated time, paced to the wall clock."""

from __future__ import annotations

import io
import time
from collections.abc import Callable

import numpy as np
from PIL import Image

from llm_arm.sim.env import ArmEnv

_LATE_S = 0.1  # further behind the wall clock than this, the view stops trying to catch up


def encode_jpeg(pixels: np.ndarray, quality: int = 85) -> bytes:
    """An RGB image (height x width x 3, uint8) as JPEG bytes."""
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


class LiveView:
    """A step callback that calls ``capture()`` every ``1/fps`` s of simulated time.

    With ``realtime`` set (the default) it also sleeps before each frame until the wall clock
    has caught up, so the arm moves at real speed, as in ``llm-arm-server --viewer``. Time
    the physics spends idle (waiting for the model) is skipped, not made up afterwards.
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
        self._offset = self._clock() - self.env.time

    def close(self) -> None:
        self.env.remove_step_callback(self._on_step)

    def _on_step(self, env: ArmEnv) -> None:
        if env.time < self._next - 1e-9:
            return
        if self.realtime:
            now = self._clock()
            due = env.time + self._offset
            if due > now:
                self._sleep(due - now)
            elif now - due > _LATE_S:
                self._offset = now - env.time
        self.capture()
        self._next += self._period
        if self._next <= env.time:  # rendering fell behind: the next frame is a period away
            self._next = env.time + self._period
