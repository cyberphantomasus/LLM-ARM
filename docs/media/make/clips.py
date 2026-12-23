"""The README's two clips of the arm at work.

demo    a model's own run from results/: its tool calls replayed in the simulator, beside its log
tasks   all 20 benchmark tasks at once, solved by the scripted oracle

Uses fonts that come with Windows.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import anyio
import film
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import llm_arm.sim.recorder
from llm_arm.benchmark.runner import SETTLE_S, run_episode
from llm_arm.benchmark.tasks import TASKS, get_task
from llm_arm.server.skills import RobotSkills
from llm_arm.sim.env import CUBE_NAMES, ArmEnv

NIGHT, PANEL, LINE = (9, 13, 27), (17, 23, 42), (43, 53, 84)
WHITE, TEXT, MUTED = (255, 255, 255), (222, 229, 243), (139, 151, 179)
BLUE, GREEN, AMBER, RED = (122, 173, 255), (74, 214, 120), (245, 184, 76), (255, 107, 97)
TIERS = {"easy": BLUE, "medium": AMBER, "hard": RED}


def font(name: str, size: float, weight: str | None = None) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(name, size)
    if weight:
        f.set_variation_by_name(weight)
    return f


class Camera:
    """Stands in for the MP4 recorder: keeps a smooth frame every `period` of simulated time."""

    period = 0.25

    def __init__(self, env, path=None, *, camera="angled", width=640, height=480, fps=30):
        env.model.vis.global_.offwidth, env.model.vis.global_.offheight = 2 * width, 2 * height
        self.env, self.camera, self.size, self.frames = env, camera, (width, height), []
        self.renderer = mujoco.Renderer(env.model, height=2 * height, width=2 * width)
        self.start = env.time
        env.add_step_callback(self.on_step)
        self.on_step(env)

    def on_step(self, env):
        if env.time - self.start >= len(self.frames) * self.period - 1e-9:
            self.renderer.update_scene(env.data, camera=self.camera)
            image = Image.fromarray(self.renderer.render())
            self.frames.append(np.asarray(image.resize(self.size, Image.BOX)))

    def close(self):
        self.env.remove_step_callback(self.on_step)
        self.renderer.close()


def disc(image, x, y, r, colour, tick=False):
    """An anti-aliased disc centred at (x, y), with a tick on it if asked."""
    n, c = 8, 8 * (r + 1)
    big = Image.new("RGBA", (round(2 * c), round(2 * c)), (*colour, 0))
    d = ImageDraw.Draw(big)
    d.ellipse([c - n * r, c - n * r, c + n * r, c + n * r], fill=(*colour, 255))
    if tick:
        at = [(-0.45, 0.02), (-0.10, 0.38), (0.48, -0.34)]
        d.line(
            [(c + n * r * a, c + n * r * b) for a, b in at],
            fill=(6, 22, 12, 255),
            width=round(0.26 * n * r),
            joint="curve",
        )
    small = big.resize((round(2 * r + 2), round(2 * r + 2)), Image.LANCZOS)
    image.paste(small, (round(x - r - 1), round(y - r - 1)), small)


def rounded(size, radius):
    """An anti-aliased rounded-rectangle mask."""
    big = Image.new("L", (4 * size[0], 4 * size[1]))
    ImageDraw.Draw(big).rounded_rectangle([0, 0, big.width - 1, big.height - 1], 4 * radius, 255)
    return big.resize(size, Image.LANCZOS)


# ------------------------------------------------------------------------------------- demo


def replay(episode, period, size):
    """Play an episode's tool calls again. Returns the frames and when each call began and ended."""
    task = get_task(episode["task"])
    env = ArmEnv()
    env.reset(task.initial)
    initial = {name: env.object_state(name).pos.copy() for name in CUBE_NAMES}
    Camera.period = period
    camera = Camera(env, width=size[0], height=size[1])
    skills, start, times = RobotSkills(env), env.time, []
    for call in episode["tool_calls"]:
        began = env.time - start
        skill = getattr(skills, "scene" if call["name"] == "get_scene" else call["name"])
        message = skill(**call["arguments"]).get("message")
        assert message == json.loads(call["result"]).get("message"), "the replay went differently"
        times.append((began, env.time - start))
    env.step(round(SETTLE_S / env.model.opt.timestep))
    camera.close()
    verdict = task.check(env, initial)
    assert (verdict.success, verdict.reason) == (episode["success"], episode["reason"])
    return camera.frames, times


def short(call):
    """The tool's own words, without the coordinates."""
    result = json.loads(call["result"])
    message = result.get("message")
    if message is None:
        spots = [
            f"{o['color']} ({o['position'][0]:.2f}, {o['position'][1]:.2f})"
            for o in result["objects"]
        ]
        return ",  ".join(spots)
    if "stopped" in message:
        return message[message.index("It stopped") + 3 :].capitalize()
    return message.split(" at (")[0].rstrip(".") + "."


def demo(path, speed=4.0, fps=15, hold=2.4):
    episode = json.loads(Path(path).read_text(encoding="utf-8"))
    frames, times = replay(episode, speed / fps, (704, 528))
    w, h, pad = 1280, 576, 24
    left = w - 704 - 3 * pad
    mono, bold = font("CascadiaMono.ttf", 18.5), font("CascadiaMono.ttf", 18.5, "SemiBold")
    small, ui = font("segoeui.ttf", 16), font("seguisb.ttf", 17)
    mask, panel_mask = rounded((704, 528), 14), rounded((left, 528), 14)

    def wrap(text, face, width):
        lines, line = [], ""
        for word in text.split():
            if line and face.getlength(f"{line} {word}") > width:
                lines, line = [*lines, line], word
            else:
                line = f"{line} {word}".strip()
        return [*lines, line]

    def draw_log(t):
        """The panel at simulated time `t`; None: the run is over."""
        panel = Image.new("RGB", (left, 528), PANEL)
        d = ImageDraw.Draw(panel)
        for i, c in enumerate(((255, 95, 87), (254, 188, 46), (40, 200, 64))):
            disc(panel, 24 + 22 * i, 21, 6, c)
        title = f"{episode['model']}  ·  {episode['task']}"
        d.text((left / 2, 21), title, MUTED, font=ui, anchor="mm")
        d.line([0, 42, left, 42], fill=LINE)
        x, y = 20, 56
        d.text((x, y), "›", BLUE, font=bold)
        d.text((x + 20, y), episode["instruction"], WHITE, font=bold)
        y += 36
        for call, (began, ended) in zip(episode["tool_calls"], times, strict=True):
            if t is not None and t < began:
                break
            args = ", ".join(
                v if isinstance(v, str) else f"{k}={v}" for k, v in call["arguments"].items()
            )
            running = t is not None and t < ended
            d.text((x, y), call["name"], BLUE, font=bold)
            d.text((x + bold.getlength(call["name"]), y), f"({args})", TEXT, font=mono)
            y += 22
            if running:
                d.text((x + 20, y), "…", MUTED, font=small)
                break
            colour = AMBER if "It stopped" in call["result"] else MUTED
            for line in wrap(short(call), small, left - 50):
                d.text((x + 20, y), line, colour, font=small)
                y += 19
            y += 3
        if t is None:
            y = 528 - 58
            d.rounded_rectangle([14, y - 8, left - 14, 528 - 14], 10, fill=(18, 50, 38))
            disc(panel, 38, y + 18, 12, GREEN, tick=True)
            d.text((60, y + 18), episode["final_message"], WHITE, font=ui, anchor="lm")
        return panel

    base = Image.new("RGB", (w, h), NIGHT)
    images = []
    over = times[-1][1]
    for k in range(len(frames) + round(hold * fps)):
        t = k * speed / fps
        page = base.copy()
        page.paste(draw_log(t if t < over + 0.6 else None), (pad, pad), panel_mask)
        view = Image.fromarray(frames[min(k, len(frames) - 1)])
        d = ImageDraw.Draw(view)
        label = f"{speed:g}× speed"
        d.text((704 - 16, 528 - 14), label, (200, 212, 235), font=ui, anchor="rs")
        page.paste(view, (left + 2 * pad, pad), mask)
        images.append(page)
    return images, fps


# ------------------------------------------------------------------------------------- tasks


def film_task(task_id, period, size):
    """Film one task's oracle solution, with the benchmark's own episode runner."""
    cameras = []

    class Kept(Camera):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            cameras.append(self)

    Camera.period = period
    llm_arm.sim.recorder.VideoRecorder = Kept
    play = partial(
        run_episode,
        get_task(task_id),
        model="oracle",
        video_path=Path("unused.mp4"),
        width=size[0],
        height=size[1],
    )
    episode = anyio.run(play)
    return cameras[0].frames, episode.success


def tasks(speed=5.0, fps=15, hold=1.6, tile=(248, 186), gap=10, cols=5, jobs=5):
    names = [task.id for task in TASKS]
    with ProcessPoolExecutor(jobs) as pool:
        filmed = pool.map(partial(film_task, period=speed / fps, size=tile), names)
        films = dict(zip(names, filmed, strict=True))
    rows = -(-len(TASKS) // cols)
    w, h = cols * tile[0] + (cols + 1) * gap, rows * tile[1] + (rows + 1) * gap
    mask, label = rounded(tile, 10), font("CascadiaMono.ttf", 15.5, "SemiBold")
    shade = np.linspace(0, 1, 44)[:, None, None] ** 1.2 * 0.85
    images = []
    longest = max(len(f) for f, _ in films.values())
    for k in range(longest + round(hold * fps)):
        page = Image.new("RGB", (w, h), NIGHT)
        for i, task in enumerate(TASKS):
            frames, solved = films[task.id]
            view = frames[min(k, len(frames) - 1)].astype(float)
            view[-44:] = view[-44:] * (1 - shade) + np.array(NIGHT) * shade
            view = Image.fromarray(view.astype(np.uint8))
            d = ImageDraw.Draw(view)
            disc(view, 15, tile[1] - 15, 5, TIERS[task.tier])
            d.text((26, tile[1] - 15.5), task.id, WHITE, font=label, anchor="lm")
            x, y = gap + i % cols * (tile[0] + gap), gap + i // cols * (tile[1] + gap)
            if k >= len(frames) and solved:
                big = view.resize((2 * tile[0], 2 * tile[1]), Image.LANCZOS)
                db = ImageDraw.Draw(big)
                db.rounded_rectangle(
                    [1, 1, big.width - 2, big.height - 2], 20, outline=GREEN, width=5
                )
                disc(big, big.width - 40, 40, 23, GREEN, tick=True)
                view = big.resize(tile, Image.LANCZOS)
            page.paste(view, (x, y), mask)
        images.append(page)
    return images, fps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["demo", "tasks"])
    parser.add_argument("out", type=Path, help="the .webp to write")
    parser.add_argument("--episode", type=Path, default=Path("results/qwen2.5_3b/clear_table.json"))
    args = parser.parse_args()
    images, fps = demo(args.episode) if args.what == "demo" else tasks()
    film.save(images, args.out, fps, quality=70)
