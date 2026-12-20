import io

import numpy as np
import pytest
from PIL import Image

from llm_arm.ui.live import LiveView, encode_jpeg


class FakeClock:
    """Wall time that only passes when someone sleeps (or a test moves it on)."""

    def __init__(self) -> None:
        self.now = 100.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def _steps(env, seconds):
    return round(seconds / env.model.opt.timestep)


def _view(env, clock, frames, **kwargs):
    return LiveView(env, lambda: frames.append(env.time), clock=clock, sleep=clock.sleep, **kwargs)


def test_frames_follow_simulated_time(env):
    clock, frames = FakeClock(), []
    _view(env, clock, frames, fps=10)
    env.step(_steps(env, 1.0))
    assert 10 <= len(frames) <= 11
    assert np.allclose(np.diff(frames), 0.1, atol=1.5 * env.model.opt.timestep)
    assert sum(clock.slept) == pytest.approx(1.0, abs=0.1)


def test_no_catch_up_burst_after_idle(env):
    clock, frames = FakeClock(), []
    _view(env, clock, frames, fps=10)
    env.step(_steps(env, 0.5))
    clock.now += 5.0  # the model thinks for 5 s while the physics waits
    clock.slept.clear()
    before = len(frames)
    env.step(_steps(env, 0.5))
    assert 4 <= len(frames) - before <= 6
    # Frames stay a tenth of a second apart in wall time, instead of rushing to catch up.
    assert sum(clock.slept) == pytest.approx(0.45, abs=0.1)


def test_slow_rendering_drops_frames_not_speed(env):
    clock, frames = FakeClock(), []

    def slow_capture():
        frames.append(env.time)
        clock.now += 0.06  # longer than the 0.04 s between frames at 25 fps

    LiveView(env, slow_capture, fps=25, clock=clock, sleep=clock.sleep)
    start = clock.now
    env.step(_steps(env, 2.0))
    assert clock.now - start == pytest.approx(2.0, abs=0.12)  # the arm keeps real speed
    assert 25 <= len(frames) <= 40  # by showing fewer frames than the 50 asked for


def test_realtime_off_never_sleeps(env):
    clock, frames = FakeClock(), []
    view = _view(env, clock, frames, fps=10)
    view.realtime = False
    env.step(_steps(env, 0.5))
    assert clock.slept == []
    assert 5 <= len(frames) <= 6


def test_resync_after_reset(env):
    clock, frames = FakeClock(), []
    view = _view(env, clock, frames, fps=10)
    env.step(_steps(env, 1.0))
    frames.clear()
    env.reset()  # simulated time starts again from zero
    view.resync()
    env.step(_steps(env, 0.2))
    assert len(frames) >= 2


def test_close_stops_the_frames(env):
    clock, frames = FakeClock(), []
    view = _view(env, clock, frames, fps=10)
    view.close()
    env.step(_steps(env, 0.5))
    assert frames == []


def test_encode_jpeg():
    pixels = np.zeros((30, 40, 3), np.uint8)
    pixels[:, :20] = (255, 0, 0)
    data = encode_jpeg(pixels)
    assert data[:2] == b"\xff\xd8"
    image = Image.open(io.BytesIO(data))
    assert image.format == "JPEG" and image.size == (40, 30)
    red, green, _ = image.getpixel((5, 15))
    assert red > 200 and green < 60
