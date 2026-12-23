"""The second scene: a dragon asleep around a tower of cubes, and a robot that wants one."""

import film
import numpy as np
from fire import Fire, add_fire
from flight import KEY_DIR, MOON_DIR
from meshes import smoothstep
from stage import Look, Stage, bloom, develop, make_sky

from llm_arm.kinematics import IKSolver
from llm_arm.kinematics.rotations import top_down_quat
from llm_arm.sim.env import ArmEnv

W, H, LOOP = 1280, 520, 8.0
TOWER = np.array([0.52, 0.08])  # where the cubes stand; the dragon lies around them
RADIUS, SCALE, HEAD_AT = 0.215, 0.92, np.radians(-48)


def ease(t, keys):
    """Smooth moves between (time, value) keys, repeating every loop."""
    times, values = zip(*keys, strict=True)
    i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
    x = (t - times[i]) / (times[i + 1] - times[i])
    return values[i] + (values[i + 1] - values[i]) * float(smoothstep(x, 0.0, 1.0))


def hand_height(t):
    return ease(
        t,
        [
            (0, 0.350), (1.1, 0.262), (1.5, 0.262), (2.6, 0.190), (3.0, 0.190), (3.5, 0.168),
            (3.95, 0.168), (4.4, 0.470), (5.6, 0.500), (8, 0.350),
        ],
    )  # fmt: skip


def awake(t):
    return ease(t, [(0, 0.0), (3.55, 0.0), (4.0, 1.0), (5.3, 1.0), (6.7, 0.0), (8, 0.0)])


def eye_open(t):
    return ease(t, [(0, 0.0), (3.45, 0.0), (3.6, 1.0), (6.0, 1.0), (6.5, 0.0), (8, 0.0)])


def fire_level(t):
    return 0.55 * float(smoothstep(t, 4.05, 4.15) * (1 - smoothstep(t, 4.45, 4.75)))


class Sleeper:
    """The dragon's pose at time t."""

    def __init__(self, dragon):
        self.dragon, self.h, self.w = dragon, dragon.h.copy(), dragon.w.copy()

    def pose(self, t):
        d, k = self.dragon, self.dragon.scale
        u, wake = d.u, awake(t)
        breath = np.sin(2 * np.pi * 2 * t / LOOP - 0.8)
        chest = np.exp(-(((u - 0.46) / 0.17) ** 2))
        swell = 1 + 0.045 * breath * chest
        d.h, d.w = self.h * swell, self.w * swell
        s = u * k
        r = RADIUS + 0.035 * smoothstep(u, 0.8, 1.34) + 0.02 * (1 - smoothstep(u, 0.0, 0.25))
        angle = HEAD_AT - np.concatenate([[0], np.cumsum(np.diff(s) / r[1:])])
        z = np.maximum(d.h * k * 0.93, 0.020)
        z = (
            z
            + 0.030 * (1 - smoothstep(u, 0.0, 0.10))
            + wake * 0.150 * (1 - smoothstep(u, 0.0, 0.32))
        )
        spine = np.stack([TOWER[0] + r * np.cos(angle), TOWER[1] + r * np.sin(angle), z], -1)
        spine[:, 0] -= wake * 0.05 * (1 - smoothstep(u, 0.0, 0.25))
        up = np.tile([0.0, 0, 1.0], (len(u), 1))
        fire = fire_level(t)
        pose = {
            "flap": np.radians(38 + 14 * wake) + 0.03 * breath,
            "fold": 1.1,
            "tuck": 1.0 - 0.16 * wake,
            "droop": np.radians(-26),
            "billow": -0.2,
            "jaw": 0.03 + 0.10 * wake + 0.55 * smoothstep(fire, 0.0, 0.3),
            "head": (-0.22 * wake, -0.06 + 0.86 * wake, 0.0),
        }
        return spine, up, pose


def build(ss):
    st = Stage(W, H, ss, dragon_scale=SCALE, title=False)
    st.look((2.95, -0.20, 0.42), (0.30, 0.04, 0.330), 18.6)
    _, y, _ = st.project(st.eye + np.array([-1000.0, 0, 0]))
    moon = 0.80 * st.w, 0.25 * st.h
    look = Look(st, make_sky(st.w, st.h, int(y), moon, 0.135 * st.h, seed=11), moon)
    sleeper = Sleeper(st.dragon)

    def mouth(t):
        spine, up, pose = sleeper.pose(t)
        st.dragon.pose(spine, up, **pose, head_only=True)
        return st.dragon.mouth.copy(), st.dragon.mouth_dir.copy(), np.zeros(3)

    fire = Fire(LOOP, 4.0, 4.8, mouth, fire_level, rate=620, speed=3.0, sparks=130, drifting=50)
    env = ArmEnv()
    ik, q, arm = IKSolver(env.model), env.arm_qpos(), []
    for t in np.arange(0, LOOP, 0.05):
        found = ik.solve(np.array([*TOWER, hand_height(t)]), top_down_quat(np.pi / 2), q_init=q)
        assert found.success, t
        q = found.q
        arm.append(q)
    return st, look, sleeper, fire, np.array(arm)


def still(st, look, sleeper, fire, arm, t):
    spine, up, pose = sleeper.pose(t)
    i = t / 0.05
    a, b = arm[int(i) % len(arm)], arm[(int(i) + 1) % len(arm)]
    st.set_arm(a + (b - a) * (i - int(i)), 0.078)
    for k, name in enumerate(("red_cube", "green_cube", "blue_cube")):
        st.set_cube(name, (*TOWER, 0.02 + 0.04 * k), (0.12, -0.10, 0.05)[k])
    st.set_dragon(spine, up, **pose)
    passes = st.buffers()
    lights = [
        {
            "shade": st.shade(direction=MOON_DIR, spread=0.02, samples=2),
            "dir": MOON_DIR,
            "colour": np.array([0.62, 0.76, 1.0]) * 1.05,
        },
        {
            "shade": st.shade(direction=KEY_DIR, spread=0.06, samples=3),
            "dir": KEY_DIR,
            "colour": np.array([0.62, 0.76, 1.0]) * 0.50,
        },
    ]
    burn = fire.light_at(t)
    strength = 0.0
    if burn:
        at, strength = burn
        shade = st.shade(
            pos=at, direction=np.array([0.3, 0.05, 0.0]) - at, spread=0.04, samples=2, cutoff=80
        )
        lights.append(
            {
                "shade": shade,
                "pos": at,
                "soft": 0.06,
                "colour": np.array([1.0, 0.36, 0.075]) * 1.3 * strength,
                "through": 1.0,
            }
        )
    img = look.light(
        passes, lights, glow=1.6 * fire_level(t), eye_glow=4.0 * eye_open(t), eye_open=eye_open(t)
    )
    glow, smoke = fire.draw(st, passes[4], t)
    return develop(bloom(add_fire(img, glow, smoke, strength)), st.ss, 1.0)


if __name__ == "__main__":
    film.main("hoard")
