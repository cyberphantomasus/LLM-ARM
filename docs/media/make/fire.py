"""Dragon fire: soft particles thrown from the mouth, plus sparks. Everything repeats every loop."""

import numpy as np
from meshes import smoothstep, unit
from PIL import Image
from stage import F, blur, noise2

SPRITE = 128


def _sprites(count=10, seed=3):
    """Wispy blobs: noise shaped by a soft disc."""
    y, x = np.mgrid[-1 : 1 : SPRITE * 1j, -1 : 1 : SPRITE * 1j]
    out = []
    for i in range(count):
        warp = noise2((SPRITE, SPRITE), 44, seed + 7 * i, 4, 0.55) - 0.5
        warp2 = noise2((SPRITE, SPRITE), 40, seed + 7 * i + 3, 4, 0.55) - 0.5
        r = np.hypot(x + 0.9 * warp, y + 0.9 * warp2)
        n = noise2((SPRITE, SPRITE), 30, seed + 7 * i + 5, 4, 0.6)
        edge = np.clip(1 - np.hypot(x, y), 0, 1) ** 0.6
        a = smoothstep(1 - r, 0.10, 0.70) * (0.06 + 2.6 * np.clip(n - 0.40, 0, 1)) * edge
        out.append((a / a.mean() * 0.22).astype(F))
    return out


class Fire:
    """`mouth(t)` returns (position, direction, velocity); `level(t)` how hard it blows (0 to 1)."""

    def __init__(
        self,
        loop,
        start,
        stop,
        mouth,
        level,
        *,
        rate=720,
        speed=3.7,
        seed=11,
        sparks=240,
        drifting=60,
    ):
        self.loop = loop
        rng = np.random.default_rng(seed)
        n = int(rate * (stop - start))
        born = np.sort(rng.uniform(start, stop, n))
        force = np.array([level(b) for b in born])
        keep = force > 0.02
        self.born, force = born[keep], force[keep]
        n = len(self.born)
        self.force = force**0.5
        self.life = rng.uniform(0.50, 0.98, n)
        at = [mouth(b) for b in self.born]
        pos, aim, vel = (np.array([a[k] for a in at]) for k in range(3))
        self.pos = pos
        jitter = rng.normal(size=(n, 3)) * 0.070
        self.vel = (
            unit(aim + jitter)
            * (speed * (0.35 + 0.65 * force) * rng.uniform(0.80, 1.12, n))[:, None]
            + 0.8 * vel
        )
        self.kind = rng.integers(0, 10, n)
        self.turn = rng.integers(0, 4, n)
        self.phase = rng.uniform(0, 2 * np.pi, (n, 3))
        self.big = rng.uniform(0.75, 1.30, n)
        self.sprites = [[np.rot90(s, k) for k in range(4)] for s in _sprites()]
        self._scaled = {}
        # Sparks thrown off by the jet, and a few embers always adrift.
        pick = rng.integers(0, n, sparks)
        self.s_born = self.born[pick] + rng.uniform(0.02, 0.30, sparks)
        self.s_life = rng.uniform(0.9, 2.6, sparks)
        self.s_pos = self.pos[pick]
        self.s_vel = (
            self.vel[pick] * rng.uniform(0.7, 1.15, (sparks, 1))
            + rng.normal(size=(sparks, 3)) * 0.42
        )
        self.s_phase = rng.uniform(0, 2 * np.pi, (sparks, 3))
        self.s_heat = rng.uniform(0.5, 1.6, sparks)
        self.d_pos = np.stack(
            [
                rng.uniform(-0.5, 1.3, drifting),
                rng.uniform(-1.8, 1.8, drifting),
                rng.uniform(-0.1, 0.9, drifting),
            ],
            -1,
        )
        self.d_phase = rng.uniform(0, 1, drifting)
        self.d_heat = rng.uniform(0.15, 0.8, drifting)

    def _where(self, age, pos, vel, phase, drag, rise):
        """Position after `age` seconds: thrown, slowed by drag, lifted by heat, stirred."""
        p = pos + vel * ((1 - np.exp(-drag * age)) / drag)[:, None]
        p[:, 2] += 0.5 * rise * age**2
        stir = 0.15 * age[:, None] ** 1.2
        for k, (freq, w) in enumerate(((5.5, 3.0), (11.0, 5.2))):
            q = p[:, [1, 2, 0]] * freq + phase * 0.35 + w * age[:, None] + k
            p = p + stir / (k + 1) * np.sin(q)
        return p

    def alive(self, t):
        age = np.mod(t - self.born, self.loop)
        on = age < self.life
        return on, age

    def light_at(self, t):
        """Centre and strength of the light the flames give."""
        on, age = self.alive(t)
        if not on.any():
            return None
        x = age[on] / self.life[on]
        w = (1 - x) ** 1.5 * smoothstep(x, 0, 0.05) * self.force[on]
        p = self._where(age[on], self.pos[on], self.vel[on], self.phase[on], 2.3, 1.5)
        flicker = 1 + 0.16 * np.sin(2 * np.pi * 9 * t) * np.sin(2 * np.pi * 5.5 * t + 1)
        return (p * w[:, None]).sum(0) / w.sum(), w.sum() / 150.0 * flicker

    def _stamp(self, kind, turn, size):
        size = max(4, int(round(size / 4)) * 4) if size > 12 else max(3, int(round(size)))
        key = kind, turn, size
        if key not in self._scaled:
            im = Image.fromarray(np.ascontiguousarray(self.sprites[kind][turn]), mode="F")
            self._scaled[key] = np.asarray(
                im.resize((size, size), Image.BILINEAR if size > SPRITE else Image.BOX)
            ).astype(F)
        return self._scaled[key]

    def draw(self, stage, depth, t):
        """(glow, smoke) at half the stage's resolution."""
        h, w = stage.h // 2, stage.w // 2
        glow, smoke = np.zeros((h, w, 3), F), np.zeros((h, w), F)
        z_scene = depth[::2, ::2]
        focal = stage.h / (2 * stage.tan) / 2
        on, age = self.alive(t)
        if on.any():
            age, x = age[on], (age / self.life)[on]
            p = self._where(age, self.pos[on], self.vel[on], self.phase[on], 2.3, 1.5)
            px, py, pz = stage.project(p)
            radius = (0.015 + 0.150 * age**0.9) * self.big[on]
            size = 2 * radius * focal / pz
            order = np.argsort(-pz)
            kinds, turns = self.kind[on], self.turn[on]
            heat = (1 - x) ** 1.25 * smoothstep(x, 0.0, 0.04)
            colour = _flame(x)
            power = 0.34 * self.force[on] * heat * (0.055 / (radius + 0.026)) ** 1.25
            soot = 0.16 * smoothstep(x, 0.35, 0.75) * (1 - smoothstep(x, 0.80, 1.0))
            for i in order:
                s = self._stamp(kinds[i], turns[i], size[i])
                n = len(s)
                x0, y0 = int(px[i] / 2 - n / 2), int(py[i] / 2 - n / 2)
                a, b = max(x0, 0), max(y0, 0)
                c, d = min(x0 + n, w), min(y0 + n, h)
                if a >= c or b >= d:
                    continue
                part = s[b - y0 : d - y0, a - x0 : c - x0]
                soft = np.clip((z_scene[b:d, a:c] - pz[i]) / (0.6 * radius[i]) + 0.5, 0, 1)
                part = part * soft
                glow[b:d, a:c] += (part * power[i])[..., None] * colour[i]
                smoke[b:d, a:c] += part * soot[i]
        self._sparks(stage, z_scene, glow, t)
        return glow, smoke

    def _sparks(self, stage, z_scene, glow, t):
        """Sparks as short streaks, and drifting embers that fade in and out twice per loop."""
        h, w = z_scene.shape
        layer = np.zeros((h, w), F)

        def splat(p, bright):
            px, py, pz = stage.project(p)
            px, py = px / 2 - 0.5, py / 2 - 0.5
            xi, yi = np.floor(px).astype(int), np.floor(py).astype(int)
            ok = (xi >= 0) & (xi < w - 1) & (yi >= 0) & (yi < h - 1)
            xi, yi, fx, fy, pz, bright = (
                xi[ok],
                yi[ok],
                (px - np.floor(px))[ok],
                (py - np.floor(py))[ok],
                pz[ok],
                bright[ok],
            )
            bright = bright * (pz < z_scene[yi, xi])
            for dx, dy, k in (
                (0, 0, (1 - fx) * (1 - fy)),
                (1, 0, fx * (1 - fy)),
                (0, 1, (1 - fx) * fy),
                (1, 1, fx * fy),
            ):
                np.add.at(layer, (yi + dy, xi + dx), (bright * k).astype(F))

        age = np.mod(t - self.s_born, self.loop)
        on = age < self.s_life
        if on.any():
            a, steps = age[on], 14
            x = a / self.s_life[on]
            fade = (
                (1 - x) ** 1.2
                * (0.75 + 0.25 * np.sin(30 * a + self.s_phase[on][:, 0]))
                * self.s_heat[on]
            )
            for k in range(steps):
                p = self._where(
                    np.maximum(a - 0.022 * k / steps, 0),
                    self.s_pos[on],
                    self.s_vel[on],
                    self.s_phase[on],
                    1.5,
                    -0.25,
                )
                splat(p, fade * (1 - k / steps) * 0.95)
        c = np.mod(2 * t / self.loop + self.d_phase, 1)
        p = self.d_pos + np.stack(
            [
                0.05 * np.sin(2 * np.pi * (c + self.d_phase)),
                0.12 * np.sin(2 * np.pi * c + 9 * self.d_phase),
                0.50 * c,
            ],
            -1,
        )
        splat(p, self.d_heat * np.sin(np.pi * c) ** 2 * 2.2)
        soft = blur(layer, 0.8) * 1.6 + 0.4 * layer
        glow += soft[..., None] * np.array([1.0, 0.40, 0.09], F)


def _flame(x):
    """Colour of a flame particle over its life: white-hot, yellow, orange, red."""
    stops = np.array([0.0, 0.12, 0.35, 0.65, 1.0])
    rgb = np.array(
        [
            (1.0, 0.74, 0.38), (1.0, 0.52, 0.14), (1.0, 0.30, 0.045), (0.90, 0.14, 0.016),
            (0.5, 0.04, 0.006),
        ]
    )  # fmt: skip
    return np.stack([np.interp(x, stops, rgb[:, k]) for k in range(3)], -1).astype(F)


def add_fire(img, glow, smoke, shine=0.0):
    """Composite half-resolution flames and smoke over the full-resolution picture."""
    up = lambda a: np.repeat(np.repeat(a, 2, 0), 2, 1)  # noqa: E731
    veil = up(np.exp(-0.55 * smoke))[..., None]
    grey = np.array([0.030, 0.034, 0.042], F) + F(shine) * np.array([0.10, 0.045, 0.015], F)
    return (img * veil + grey * (1 - veil) + up(glow) * F(2.1)).astype(F)
