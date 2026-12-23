"""The README's animated banner: the dragon circles the arm and breathes fire. Loops seamlessly."""

import film
import numpy as np
from fire import Fire, add_fire
from meshes import smoothstep, unit
from stage import Look, Stage, bloom, develop, make_sky

W, H = 1280, 600
LOOP = 8.0
BANK = 0.30
SWING, LAG, DUCK_AT, DUCK_FOR = 0.85, 0.90, 0.03, 0.17
MOON_DIR = np.array([0.55, -0.30, -0.42])  # the way moonlight travels: from behind, right and above
KEY_DIR = np.array([-0.80, 0.52, -0.62])  # a soft light from the front left


class Flight:
    """A closed path around the arm. angle 0 is nearest the camera; it flies left to right there."""

    def __init__(self, dragon, rx=1.36, ry=1.32, centre=(0.10, 0.0)):
        self.dragon = dragon
        a = np.linspace(-np.pi, 3 * np.pi, 8001)
        self.a = a
        p = np.stack([centre[0] + rx * np.cos(a), centre[1] + ry * np.sin(a), self.height(a)], -1)
        self.p = p
        self.s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        self.lap = np.interp(np.pi, a, self.s) - self.s[0]

    @staticmethod
    def height(a):
        return 0.94 - 0.13 * np.cos(a) + 0.04 * np.sin(2 * a + 0.6)

    def at(self, s):
        s = np.mod(s - self.s[0], self.lap) + self.s[0]
        return np.stack([np.interp(s, self.s, self.p[:, k]) for k in range(3)], -1)

    def pose(self, t):
        """Spine, up vectors and the rest of the dragon's pose at time t."""
        d = self.dragon
        k = d.scale
        u = d.u
        turn = 2 * np.pi * t / LOOP
        # The head leads; the body follows the same path.
        head = (turn / (2 * np.pi) + 0.5) * self.lap
        spine = self.at(head - u * k + 0.5 * k)
        beat = 2 * np.pi * 7 * t / LOOP
        raise_neck = 0.085 * (1 - np.cos(np.pi * np.clip(1 - u / 0.27, 0, 1))) / 2
        heave = -0.026 * np.sin(beat - 0.6) * np.exp(-(((u - 0.4) / 0.35) ** 2))
        tail = np.clip((u - 0.6) / 0.74, 0, 1) ** 1.3
        wave = 0.060 * tail * np.sin(beat - 5.2 * (u - 0.6) - 0.6)
        sway = 0.070 * tail * np.sin(2 * np.pi * 3 * t / LOOP - 4.0 * u)
        tangent = unit(np.gradient(spine, axis=0))
        side = unit(np.cross((0, 0, 1.0), tangent))
        spine = (
            spine
            + (raise_neck + heave + wave)[:, None] * k * np.array([0, 0, 1.0])
            + (sway * k)[:, None] * side
        )
        # Bank into the turn.
        inward = unit(np.array([0.05, 0.0, 0.0]) - spine * [1, 1, 0])
        up = unit(np.array([0, 0, 1.0]) + BANK * inward)
        rate = np.cos(beat)
        flap = np.radians(16 + 33 * np.sin(beat))
        pose = {
            "flap": flap,
            "fold": 0.06 + 0.40 * smoothstep(rate, 0.0, 1.0),
            "droop": np.radians(-15) * np.cos(beat - 0.35),
            "billow": 0.35 - 0.75 * rate,
            "twist": np.radians(7) * -rate,
            "leg_swing": 0.10 * np.sin(beat - 1.0),
        }
        f = fire_level(t)
        pose["jaw"] = 0.07 + 0.42 * smoothstep(f, 0.0, 0.5) + 0.02 * np.sin(beat)
        pose["head"] = (
            0.10 * np.sin(2 * np.pi * 2 * t / LOOP),
            0.05 * np.sin(beat - 1.2) - 0.24 * f,
            0.0,
        )
        return spine, up, pose


def fire_level(t):
    """0 to 1: how hard it is breathing fire."""
    x = np.mod(t / LOOP + 0.5, 1) - 0.5
    return float(smoothstep(x, -0.170, -0.140) * (1 - smoothstep(x, -0.015, 0.035)))


def arm_pose(t):
    """The robot watches the dragon go round, cube in hand, and ducks when it swoops past."""
    w = 2 * np.pi * t / LOOP
    x = np.mod(t / LOOP + 0.5, 1) - 0.5
    duck = np.exp(-(((x + DUCK_AT) / DUCK_FOR) ** 2))
    q1 = SWING * np.sin(w - LAG)
    watch = np.array(
        [q1, -0.30, 0.0, -1.95, 0.0, 3.25 + 0.10 * np.sin(2 * w), 0.785 + 0.35 * np.sin(w)]
    )
    low = np.array([0.6 * q1, -1.05, 0.0, -2.80, 0.0, 2.95, 0.785 + 0.35 * np.sin(w)])
    return watch * (1 - duck) + low * duck


def build(ss):
    st = Stage(W, H, ss)
    st.look((4.80, 0.0, 0.46), (0.0, 0.0, 0.680), 19.8)
    _, y, _ = st.project(st.eye + np.array([-1000.0, 0, 0]))
    moon = 0.632 * st.w, 0.300 * st.h
    look = Look(st, make_sky(st.w, st.h, int(y), moon, 0.155 * st.h), moon)
    flight = Flight(st.dragon)

    def mouth(t):
        spine, up, pose = flight.pose(t)
        st.dragon.pose(spine, up, **pose, head_only=True)
        p, d = st.dragon.mouth.copy(), st.dragon.mouth_dir.copy()
        ahead = flight.at((t + 0.02) / LOOP * flight.lap) - flight.at(t / LOOP * flight.lap)
        return p, d, ahead / 0.02

    fire = Fire(LOOP, -1.42, 0.30, mouth, fire_level)
    return st, look, flight, fire


def still(st, look, flight, fire, t):
    spine, up, pose = flight.pose(t)
    st.set_arm(arm_pose(t), 0.04, hold="red_cube")
    st.set_dragon(spine, up, **pose)
    passes = st.buffers()
    moon = st.shade(direction=MOON_DIR, spread=0.02, samples=2)
    key = st.shade(direction=KEY_DIR, spread=0.06, samples=3)
    lights = [
        {
            "shade": moon,
            "dir": MOON_DIR,
            "colour": np.array([0.50, 0.72, 1.15]) * 1.15,
            "through": 1.6,
        },
        {
            "shade": key,
            "dir": KEY_DIR,
            "colour": np.array([0.62, 0.76, 1.0]) * 0.27,
            "through": 0.5,
        },
    ]
    burn = fire.light_at(t)
    strength = 0.0
    if burn:
        at, strength = burn
        shade = st.shade(
            pos=at + np.array([0.05, 0, 0.03]),
            direction=np.array([-0.05, 0.05, 0.15]) - at,
            spread=0.05,
            samples=2,
            cutoff=64,
        )
        lights.append(
            {
                "shade": shade,
                "pos": at,
                "soft": 0.10,
                "colour": np.array([1.0, 0.36, 0.075]) * 1.9 * strength,
                "through": 1.0,
            }
        )
    img = look.light(passes, lights, glow=1.6 * fire_level(t), eye_glow=3.0)
    glow, smoke = fire.draw(st, passes[4], t)
    img = add_fire(img, glow, smoke, strength)
    return develop(bloom(img), st.ss, 1.0)


if __name__ == "__main__":
    film.main("flight")
