"""The dragon: procedural geometry, posed by numpy.

Everything is built around a spine that runs from the back of the skull (u = 0) to the tip of the
tail (u = LENGTH). Lengths are in dragon units; `Dragon(scale)` converts them to metres.
"""

import numpy as np
from meshes import (
    carve,
    cells,
    grid_faces,
    grid_normals,
    merge,
    mirror,
    place,
    sd_chain,
    sd_ellipsoid,
    sd_loft,
    sdf_normals,
    sdf_occlusion,
    smax,
    smin,
    smoothstep,
    spline,
    table,
    tube,
    unit,
)

LENGTH = 1.34
HUMERUS, FOREARM = 0.215, 0.285
SHOULDER = 0.34  # where the wings join the spine
HEAD_SIZE = 0.215  # skull length

# Half-width and half-height of the body along the spine.
_U = [0.00, 0.08, 0.17, 0.25, 0.32, 0.40, 0.50, 0.58, 0.66, 0.75, 0.90, 1.05, 1.20, 1.34]
_W = [
    0.031, 0.028, 0.030, 0.040, 0.058, 0.063, 0.052, 0.043, 0.045, 0.034, 0.022, 0.014, 0.008,
    0.003,
]  # fmt: skip
_H = [
    0.034, 0.031, 0.035, 0.049, 0.070, 0.078, 0.062, 0.048, 0.048, 0.036, 0.024, 0.015, 0.008,
    0.003,
]  # fmt: skip

# Colour ramps (sRGB). A vertex's texture u picks the colour, its v the brightness.
RAMPS = {
    "skin": [
        (0, (14, 5, 9)),
        (0.2, (58, 9, 18)),
        (0.4, (140, 16, 24)),
        (0.55, (196, 34, 26)),
        (0.7, (226, 88, 34)),
        (0.85, (236, 164, 88)),
        (1, (244, 218, 164)),
    ],
    "bone": [(0, (22, 18, 20)), (0.35, (66, 53, 48)), (0.7, (172, 146, 112)), (1, (246, 236, 212))],
    "wing": [(0, (26, 5, 11)), (0.4, (112, 15, 22)), (0.7, (182, 44, 24)), (1, (238, 122, 46))],
    "eye": [(0, (0, 0, 0)), (0.35, (200, 60, 0)), (0.7, (255, 170, 20)), (1, (255, 240, 170))],
    "flesh": [(0, (40, 4, 8)), (0.5, (130, 22, 26)), (1, (210, 70, 60))],
}


def ramp_image(name, size=256):
    pos, col = zip(*RAMPS[name], strict=True)
    x = np.linspace(0, 1, size)
    rgb = np.stack([np.interp(x, pos, [c[k] for c in col]) for k in range(3)], -1)
    shade = np.linspace(0, 1, size)[:, None, None]
    return np.round(rgb[None] * shade).astype(np.uint8)


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


# --- head -----------------------------------------------------------------------------------

_XS = [-0.05, 0.05, 0.18, 0.30, 0.42, 0.55, 0.70, 0.84, 0.94, 1.00]
_HEAD_W = [0.100, 0.154, 0.180, 0.170, 0.140, 0.117, 0.104, 0.105, 0.088, 0.034]
_HEAD_TOP = [0.115, 0.180, 0.212, 0.200, 0.156, 0.122, 0.102, 0.116, 0.098, 0.042]
_HEAD_BOT = [-0.06, -0.06, -0.045, -0.035, -0.03, -0.03, -0.03, -0.034, -0.03, 0.0]
_JX = [0.00, 0.10, 0.25, 0.40, 0.60, 0.78, 0.90, 0.95]
_JAW_W = [0.10, 0.134, 0.128, 0.106, 0.090, 0.088, 0.066, 0.025]
_JAW_TOP = [-0.05, -0.05, -0.05, -0.05, -0.046, -0.042, -0.042, -0.05]
_JAW_BOT = [-0.13, -0.178, -0.172, -0.146, -0.126, -0.134, -0.112, -0.066]
_JAW_PIVOT = np.array([0.06, 0.0, -0.04])
_EYE = np.array([0.345, 0.126, 0.106])


def _both(p):
    q = p.copy()
    q[:, 1] = np.abs(q[:, 1])
    return q


def _skull(p):
    q = _both(p)
    d = sd_loft(p, _XS, _HEAD_W, _HEAD_TOP, _HEAD_BOT, 2.5)
    brow = [
        (0.47, 0.092, 0.132, 0.018), (0.37, 0.130, 0.176, 0.031), (0.23, 0.160, 0.206, 0.036),
        (0.07, 0.186, 0.244, 0.022), (-0.03, 0.200, 0.275, 0.008),
    ]  # fmt: skip
    d = smin(d, sd_chain(q, brow), 0.035)
    ridge = [(0.36, 0, 0.180, 0.020), (0.60, 0, 0.120, 0.018), (0.84, 0, 0.116, 0.022)]
    d = smin(d, sd_chain(q, ridge), 0.04)
    d = smin(d, sd_ellipsoid(q, (0.13, 0.125, -0.01), (0.15, 0.062, 0.095)), 0.05)
    d = smin(d, sd_ellipsoid(q, (0.905, 0.058, 0.072), (0.052, 0.038, 0.038)), 0.03)
    lip = [(x, w * 0.97, -0.014, 0.014) for x, w in zip(_XS[3:-1], _HEAD_W[3:-1], strict=True)]
    d = smin(d, sd_chain(q, lip), 0.02)
    d = smax(d, -sd_ellipsoid(q, (0.350, 0.164, 0.104), (0.068, 0.052, 0.038)), 0.018)
    return smax(d, -sd_ellipsoid(q, (0.948, 0.076, 0.082), (0.030, 0.019, 0.017)), 0.01)


def _jaw(p):
    q = _both(p)
    d = sd_loft(p, _JX, _JAW_W, _JAW_TOP, _JAW_BOT, 2.6)
    line = [
        (0.02, 0.110, -0.075, 0.034), (0.20, 0.112, -0.095, 0.022),
        (0.45, 0.080, -0.080, 0.014), (0.86, 0.056, -0.066, 0.014),
    ]  # fmt: skip
    return smin(d, sd_chain(q, line), 0.03)


def _pebbled(sdf, size, depth):
    """sdf with small rounded scales pressed into it."""

    def f(p):
        d = sdf(p)
        near = np.abs(d) < 0.03
        bump, _ = cells(p[near], size)
        d[near] += depth * (bump - 0.45)
        return d

    return f


def _head_skin(sdf, lo, hi, step, belly_low, belly_high):
    rough = _pebbled(sdf, 0.036, 0.011)
    v, f = carve(rough, lo, hi, step)
    n = sdf_normals(rough, v)
    open_ = sdf_occlusion(sdf, v, n, 0.10)
    bump, tag = cells(v, 0.036)
    light = smoothstep(-v[:, 2], belly_low, belly_high) * smoothstep(-n[:, 2], -0.35, 0.5)
    hue = 0.42 + 0.13 * (tag - 0.5) + 0.16 * (0.6 - bump) - 0.20 * np.clip(n[:, 2], 0, 1)
    hue = hue * (1 - light) + (0.80 + 0.12 * (0.5 - bump)) * light
    shade = (0.30 + 0.70 * open_) * (1 - 0.42 * smoothstep(bump, 0.5, 0.9))
    return v, n, f, np.stack([np.clip(hue, 0.02, 0.98), np.clip(shade, 0.05, 1)], -1)


def _spike(points, r0, r1, rings=0, sides=10, n=24, tip=0.55):
    """A horn: dark at the root, pale at the point, with growth rings."""
    c = spline(points, n)
    s = np.linspace(0, 1, n)
    r = r0 + (r1 - r0) * s**0.9
    if rings:
        r = r * (1 + 0.07 * np.sin(2 * np.pi * rings * s) * (1 - s))
    hue = 0.25 + tip * s**1.3
    shade = 0.75 + 0.25 * s
    if rings:
        shade = shade * (0.82 + 0.18 * np.sin(2 * np.pi * rings * s + 0.8))
    up = (
        (0, 0, 1)
        if abs(points[-1][2] - points[0][2]) < abs(points[-1][0] - points[0][0])
        else (1, 0, 0)
    )
    return tube(c, r, up=up, sides=sides, uv=(hue, shade))


def _tooth(base, tip, r):
    base, tip = np.asarray(base, float), np.asarray(tip, float)
    s = np.linspace(0, 1, 6)[:, None]
    c = base + (tip - base) * s
    return tube(c, r * (1 - s[:, 0] ** 1.4) + 0.0006, up=(1, 0, 0), sides=7, uv=(0.93, 1.0))


def build_head():
    """Parts of the head and of the lower jaw, in units of the skull's length."""
    head = {"skin": [], "bone": [], "eye": [], "flesh": []}
    jaw = {"skin": [], "bone": [], "flesh": []}
    head["skin"].append(
        _head_skin(_skull, (-0.12, -0.28, -0.15), (1.06, 0.28, 0.33), 0.0085, 0.0, 0.05)
    )
    jaw["skin"].append(
        _head_skin(_jaw, (-0.08, -0.19, -0.22), (1.02, 0.19, 0.02), 0.0085, 0.06, 0.12)
    )

    horns = [
        _spike(
            [
                (0.12, 0.100, 0.170), (-0.06, 0.150, 0.275), (-0.28, 0.205, 0.330),
                (-0.52, 0.222, 0.340), (-0.76, 0.200, 0.405),
            ],
            0.054,
            0.005,
            rings=11,
            sides=16,
            n=90,
        ),
        _spike(
            [(0.06, 0.150, 0.060), (-0.10, 0.232, 0.080), (-0.30, 0.285, 0.125)],
            0.034,
            0.003,
            rings=5,
            n=40,
        ),
        _spike(
            [(0.08, 0.140, -0.050), (-0.06, 0.212, -0.090), (-0.22, 0.250, -0.095)],
            0.028,
            0.003,
            rings=4,
            n=36,
        ),
        _spike(
            [(0.04, 0.186, 0.240), (-0.05, 0.215, 0.285), (-0.17, 0.245, 0.315)], 0.021, 0.002, n=24
        ),
        _spike(
            [(0.20, 0.168, 0.205), (0.13, 0.196, 0.250), (0.05, 0.215, 0.282)], 0.017, 0.002, n=20
        ),
    ]  # fmt: skip
    head["bone"] += [part for h in horns for part in (h, mirror(h))]
    head["bone"].append(
        _spike([(0.87, 0, 0.095), (0.845, 0, 0.160), (0.795, 0, 0.215)], 0.028, 0.002)
    )
    for x, z, h in ((0.24, 0.200, 0.075), (0.12, 0.200, 0.095), (0.0, 0.165, 0.110)):
        head["bone"].append(
            _spike(
                [(x, 0, z - 0.02), (x - 0.03, 0, z + 0.6 * h), (x - 0.09, 0, z + h)], 0.022, 0.002
            )
        )

    upper = [
        (0.945, 0.050), (0.895, 0.086), (0.835, 0.044), (0.775, 0.050), (0.715, 0.062),
        (0.655, 0.046), (0.595, 0.040), (0.535, 0.036), (0.475, 0.030), (0.42, 0.026),
    ]  # fmt: skip
    for x, h in upper:
        w = np.interp(x, _XS, _HEAD_W) - 0.010
        t = _tooth((x, w, -0.012), (x - 0.10 * h, w + 0.10 * h, -0.020 - h), 0.010 + 0.10 * h)
        head["bone"] += [t, mirror(t)]
    lower = [
        (0.915, 0.048), (0.862, 0.078), (0.80, 0.040), (0.74, 0.046), (0.68, 0.050),
        (0.62, 0.040), (0.56, 0.036), (0.50, 0.030), (0.44, 0.026),
    ]  # fmt: skip
    for x, h in lower:
        w = np.interp(x, _JX, _JAW_W) - 0.010
        t = _tooth((x, w, -0.056), (x - 0.12 * h, w + 0.05 * h, -0.044 + h), 0.009 + 0.10 * h)
        jaw["bone"] += [t, mirror(t)]
    chin = _spike([(0.82, 0, -0.100), (0.80, 0, -0.150), (0.745, 0, -0.200)], 0.021, 0.002)
    cheek = _spike(
        [(0.24, 0.085, -0.135), (0.18, 0.108, -0.190), (0.09, 0.125, -0.235)], 0.021, 0.002
    )
    mid = _spike(
        [(0.48, 0.058, -0.110), (0.43, 0.072, -0.150), (0.365, 0.082, -0.180)], 0.015, 0.002
    )
    jaw["bone"] += [chin, cheek, mirror(cheek), mid, mirror(mid)]

    # Eyes: a ball with a slit pupil that looks out and a little forward.
    look = unit(np.array([0.50, 0.85, 0.12]))
    across = unit(np.cross((0, 0, 1), look))
    a = np.linspace(0.02, np.pi - 0.02, 28)
    ball = tube(np.stack([np.cos(a)] * 3, -1) * look * -1, np.sin(a), sides=32, uv=(0.5, 1.0))
    v, n, f, _ = ball
    r = np.sqrt(np.clip(1 - (v @ look) ** 2, 0, 1))
    slit = smoothstep(np.abs(v @ across), 0.10, 0.20)
    iris = np.where(v @ look > 0, 0.95 - 0.45 * smoothstep(r, 0.15, 0.9), 0.3) * slit
    ball = (v * 0.042 + _EYE, n, f, np.stack([np.clip(iris, 0.0, 0.98), np.ones(len(v))], -1))
    head["eye"] += [ball, mirror(ball)]

    # Palate, floor of the mouth and tongue.
    x = np.linspace(0.05, 0.90, 30)
    for target, z, lift, w in (
        (head, -0.030, 1, table(_XS, _HEAD_W, x)),
        (jaw, -0.052, -1, table(_JX, _JAW_W, x)),
    ):
        c = np.stack([x, 0 * x, np.full_like(x, z)], -1)
        fade = np.sqrt(np.clip(1 - ((x - 0.475) / 0.43) ** 6, 0.01, 1))
        target["flesh"].append(
            tube(c, np.stack([(w - 0.022) * fade, 0.010 * fade], -1), sides=16, uv=(0.45, 0.9))
        )
        del lift
    c = spline([(0.20, 0, -0.050), (0.45, 0, -0.030), (0.66, 0, -0.022), (0.84, 0, -0.034)], 24)
    s = np.linspace(0, 1, 24)
    jaw["flesh"].append(
        tube(
            c,
            np.stack([0.036 * (1 - 0.65 * s**2), 0.012 * (1 - 0.6 * s)], -1),
            sides=12,
            uv=(0.8, 1.0),
        )
    )
    return ({k: merge(v) for k, v in head.items()}, {k: merge(v) for k, v in jaw.items()})


# --- body -----------------------------------------------------------------------------------


def _limb(points, radii, n, sides, hue=0.40):
    """A scaly tube through points, for legs and wing arms."""
    c = spline(points, n)
    r = np.interp(np.linspace(0, len(points) - 1, n), range(len(points)), radii)
    a, b = unit(c[0] - c[1]), unit(c[-1] - c[-2])
    c = np.vstack(
        [
            c[0] + a * r[0] * 0.75,
            c[0] + a * r[0] * 0.5,
            c,
            c[-1] + b * r[-1] * 0.5,
            c[-1] + b * r[-1] * 0.75,
        ]
    )
    r = np.concatenate([[r[0] * 0.08, r[0] * 0.75], r, [r[-1] * 0.75, r[-1] * 0.08]])
    n += 4
    v, _, f, _ = tube(c, r, up=(1, 0.2, 0.1), sides=sides)
    bump, tag = cells(v, 0.011)
    centre = np.repeat(c, sides, axis=0)
    v = v + unit(v - centre) * (0.0022 * (0.5 - bump))[:, None]
    n_ = grid_normals(v.reshape(n, sides, 3), True).reshape(-1, 3)
    if ((v - centre) * n_).sum() < 0:
        n_ = -n_
    h = np.clip(hue + 0.12 * (tag - 0.5) + 0.12 * (0.5 - bump), 0.02, 0.98)
    return v, n_, f, np.stack([h, 1 - 0.55 * smoothstep(bump, 0.45, 0.85)], -1)


def _foot(at, forward, down, size):
    """Three toes in front and one behind, each with a claw."""
    skin, bone = [], []
    at, forward, down = (
        np.asarray(at, float),
        unit(np.asarray(forward, float)),
        unit(np.asarray(down, float)),
    )
    side = np.cross(down, forward)
    for spread, length in ((-0.55, 0.9), (0.0, 1.0), (0.55, 0.9), (np.pi, 0.6)):
        d = np.cos(spread) * forward + np.sin(spread) * side
        k = at + size * length * (0.55 * d + 0.10 * down)
        tip = at + size * length * (0.95 * d + 0.42 * down)
        skin.append(_limb([at, k, tip], [0.20 * size, 0.17 * size, 0.12 * size], 12, 10))
        s = np.linspace(0, 1, 9)
        c = spline(
            [tip, tip + size * (0.26 * d + 0.18 * down), tip + size * (0.34 * d + 0.50 * down)], 9
        )
        bone.append(
            tube(
                c,
                0.11 * size * (1 - s**1.5) + 0.0003,
                up=side,
                sides=8,
                uv=(0.2 + 0.5 * s, 0.9 + 0 * s),
            )
        )
    return skin, bone


def build_legs():
    """Left legs, as (spine position, {material: part}) in the local frame there."""
    out = []
    pts = [
        (0.03, 0.020, -0.005), (0.015, 0.052, -0.040), (-0.030, 0.070, -0.085),
        (-0.105, 0.062, -0.090), (-0.150, 0.058, -0.118),
    ]  # fmt: skip
    skin, bone = _foot(pts[-1], (-0.75, 0.05, -0.55), (0.35, 0, -0.95), 0.048)
    skin.append(_limb(pts, [0.034, 0.037, 0.021, 0.0125, 0.0115], 60, 26))
    out.append((0.62, {"skin": merge(skin), "bone": merge(bone)}))
    pts = [
        (0.02, 0.030, -0.020), (-0.005, 0.066, -0.052), (-0.035, 0.080, -0.092),
        (0.030, 0.076, -0.122), (0.052, 0.072, -0.138),
    ]  # fmt: skip
    skin, bone = _foot(pts[-1], (0.62, 0.05, -0.62), (-0.55, 0, -0.85), 0.042)
    skin.append(_limb(pts, [0.028, 0.030, 0.018, 0.0115, 0.0105], 60, 24))
    out.append((0.375, {"skin": merge(skin), "bone": merge(bone)}))
    return out


class Dragon:
    """`pose()` returns {material: (vertices, normals)}; `faces` and `uv` never change."""

    def __init__(self, scale=1.5, around=128, per_row=6):
        self.scale = scale
        self.head, self.jaw = build_head()
        self.legs = build_legs()
        self.arms = build_arms()
        self._build_body(around, per_row)
        self.faces, self.uv = {}, {}

    # The body's rings follow the rows of scales, so scales keep their shape as it tapers.
    def _build_body(self, around, per_row, columns=16):
        u = np.linspace(0, LENGTH, 6001)
        r = np.sqrt(table(_U, _W, u) * table(_U, _H, u))
        size = np.maximum(2 * np.pi * r / columns, 0.0042)
        rows = np.concatenate([[0], np.cumsum((u[1:] - u[:-1]) / (0.62 * size[1:]))])
        n = int(rows[-1] * per_row)
        v = np.linspace(0, rows[-1], n)
        self.u = np.interp(v, rows, u)
        self.w, self.h = table(_U, _W, self.u), table(_U, _H, self.u)
        ang = np.linspace(0, 2 * np.pi, around, endpoint=False)
        self.ang = ang
        vv, cc = np.meshgrid(v, ang / (2 * np.pi) * columns, indexing="ij")

        # Overlapping scales: at each point the one nearest the head is on top.
        rv, rc = 1.25, 0.64
        lift, rim, tag = np.zeros_like(vv), np.ones_like(vv), np.zeros_like(vv)
        done = np.zeros(vv.shape, bool)
        first = np.ceil(vv - rv)
        for k in range(4):
            j = first + k
            odd = np.mod(j, 2) * 0.5
            c = np.round(cc - odd) + odd
            dc, dv = cc - c, (vv - j) / rv
            d = np.sqrt(dv**2 + (dc / rc) ** 2)
            new = (d < 1) & ~done
            lift[new] = (
                0.55 * (dv + 1) - 0.35 * (dc / rc) ** 2 + 0.25 * np.exp(-((dc / 0.13) ** 2))
            )[new]
            rim[new] = smoothstep(d, 0.74, 1.0)[new]
            tag[new] = np.mod(np.sin(j * 12.9898 + np.mod(c, columns) * 78.233) * 43758.5453, 1)[
                new
            ]
            done |= new
        # Broad plates along the belly.
        plate = np.mod(vv / 2.6, 1)
        p_lift = 0.35 + 0.75 * plate
        p_rim = np.maximum(smoothstep(plate, 0.88, 1.0), 1 - smoothstep(plate, 0.0, 0.08))
        off = np.abs(ang - np.pi)
        belly = 1 - smoothstep(off, 0.62, 0.74)
        lift = lift * (1 - belly) + p_lift * belly
        rim = rim * (1 - belly) + 0.8 * p_rim * belly
        fine = smoothstep(self.u, LENGTH - 0.10, LENGTH)[:, None]
        self.lift = 1 + (0.105 * lift - 0.03) * (1 - fine)
        back = 0.5 + 0.5 * np.cos(ang)
        bands = 0.5 + 0.5 * np.sin(self.u * 46)[:, None]
        hue = 0.45 + 0.13 * (tag - 0.5) + 0.10 * lift - (0.10 + 0.12 * bands) * back**2
        flank = 1 - smoothstep(off, 0.74, 1.35)
        hue = hue + 0.14 * flank * (1 - belly)
        hue = hue * (1 - belly) + (0.88 + 0.06 * plate) * belly
        shade = (1 - 0.72 * rim) * (0.80 + 0.20 * (1 - back))
        self._body_uv = np.stack([np.clip(hue, 0.02, 0.98), np.clip(shade, 0.05, 1)], -1).reshape(
            -1, 2
        )

    def _frame(self, u):
        i = np.clip(np.searchsorted(self.u, u), 0, len(self.u) - 1)
        return self._rot[i], self._pos[i]

    def pose(
        self,
        spine,
        up,
        *,
        flap=0.0,
        fold=0.1,
        droop=0.0,
        billow=0.5,
        twist=0.0,
        jaw=0.0,
        head=(0.0, 0.0, 0.0),
        leg_swing=0.0,
        tuck=0.0,
        head_only=False,
    ):
        """spine: (len(self.u), 3) world points, metres, from skull to tail tip. up: matching
        directions. Angles in radians; head is (yaw, pitch, roll). tuck: 1 lays the folded wings
        along the back."""
        s = self.scale
        forward = -unit(np.gradient(spine, self.u, axis=0))
        up = unit(up - (up * forward).sum(-1, keepdims=True) * forward)
        left = np.cross(up, forward)
        self._rot, self._pos = np.stack([forward, left, up], -1), spine
        out = {k: [] for k in RAMPS}

        # Head and jaw.
        r0, p0 = self._frame(0.0)
        r_head = r0 @ rot_z(head[0]) @ rot_y(-head[1]) @ rot_x(head[2])
        k = s * HEAD_SIZE
        base = p0 - forward[0] * 0.02 * s
        for mat, part in self.head.items():
            out[mat].append(place(part, r_head, base, k))
        r_jaw = r_head @ rot_y(jaw)
        at = base + r_head @ (_JAW_PIVOT * k) - r_jaw @ (_JAW_PIVOT * k)
        for mat, part in self.jaw.items():
            out[mat].append(place(part, r_jaw, at, k))
        self.mouth = base + r_head @ rot_y(jaw * 0.5) @ (np.array([0.80, 0, -0.045]) * k)
        self.mouth_dir = r_head @ rot_y(jaw * 0.5) @ np.array([1.0, 0, 0])
        self.head_pos = base + r_head @ (np.array([0.4, 0, 0.05]) * k)

        if head_only:
            return None

        ring = (self.h[:, None] * np.cos(self.ang) * self.lift)[..., None] * up[:, None] + (
            self.w[:, None] * np.sin(self.ang) * self.lift
        )[..., None] * left[:, None]
        p = spine[:, None] + s * ring
        n = grid_normals(p, True)
        f = grid_faces(*p.shape[:2], True)
        if (ring * n).sum() < 0:
            n, f = -n, f[:, ::-1]
        out["skin"].append((p.reshape(-1, 3), n.reshape(-1, 3), f, self._body_uv))

        for u, parts in self.legs:
            r, at = self._frame(u)
            r = r @ rot_y(leg_swing if u > 0.5 else -0.6 * leg_swing)
            for mat, part in parts.items():
                for q in (part, mirror(part)):
                    out[mat].append(place(q, r, at, s))

        self._spikes(out, s)
        r, at = self._frame(SHOULDER)
        for mat, part in self._wing(flap, fold, droop, billow, twist, tuck):
            for q in (part, mirror(part)):
                out[mat].append(self._along(q, SHOULDER, s) if tuck else place(q, r, at, s))

        result = {}
        for mat, parts in out.items():
            v, n, f, t = merge(parts)
            result[mat] = (v, n)
            if mat not in self.faces:
                self.faces[mat], self.uv[mat] = f, t
        return result

    def _along(self, part, u0, s):
        """Like place() at u0, but the part follows the bends of the spine behind it."""
        v, n, f, t = part
        u = u0 - v[:, 0]
        behind = np.minimum(v[:, 0], 0.0)
        u = np.where(v[:, 0] < 0, u, u0)
        at = np.stack([np.interp(u, self.u, self._pos[:, k]) for k in range(3)], -1)
        rot = np.stack(
            [
                np.stack([np.interp(u, self.u, self._rot[:, i, j]) for j in range(3)], -1)
                for i in range(3)
            ],
            1,
        )
        local = np.stack([v[:, 0] - behind, v[:, 1], v[:, 2]], -1)
        return (
            at + s * np.einsum("nij,nj->ni", rot, local),
            unit(np.einsum("nij,nj->ni", rot, n)),
            f,
            t,
        )

    def _spikes(self, out, s):
        count = 40
        us = np.linspace(0.012, LENGTH - 0.10, count)
        tall = table(
            [0, 0.12, 0.28, 0.42, 0.62, 0.85, 1.1, 1.34],
            [0.026, 0.034, 0.046, 0.044, 0.036, 0.028, 0.018, 0.008],
            us,
        )
        q = np.linspace(0, 1, 9)
        for i, (u, h) in enumerate(zip(us, tall, strict=True)):
            h = h * (1.0 if i % 2 == 0 else 0.72)
            r, at = self._frame(u)
            top = np.interp(u, self.u, self.h)
            c = np.stack([-0.95 * h * q**1.7, 0 * q, top - 0.006 + h * q], -1)
            rad = np.stack(
                [0.13 * h * (1 - q) ** 0.8 + 0.0003, 0.42 * h * (1 - q) ** 0.9 + 0.0004], -1
            )
            part = tube(c, rad, up=(1, 0, 0), sides=10, uv=(0.16 + 0.62 * q**1.3, 0.75 + 0.25 * q))
            out["bone"].append(place(part, r, at, s))
        # The blade at the end of the tail.
        r, at = self._frame(LENGTH - 0.012)
        q = np.linspace(0, 1, 26)
        c = np.stack([-0.155 * q, 0 * q, 0 * q], -1)
        half = table(
            [0, 0.12, 0.34, 0.42, 0.62, 0.85, 1.0],
            [0.004, 0.007, 0.040, 0.041, 0.024, 0.008, 0.0004],
            q,
            0.03,
        )
        blade = tube(
            c,
            np.stack([half, 0.0055 * (1 - q) + 0.0004], -1),
            sides=16,
            uv=(0.18 + 0.5 * q, 0.9 + 0.1 * q),
        )
        out["bone"].append(place(blade, r, at, s))
        fin = tube(
            c,
            np.stack([0.0050 * (1 - q) + 0.0004, 0.62 * half], -1),
            sides=16,
            uv=(0.18 + 0.5 * q, 0.9 + 0.1 * q),
        )
        out["bone"].append(place(fin, r, at, s))

    def _wing(self, flap, fold, droop, billow, twist, tuck=0.0):
        """The left wing: x forward, y out, z up from the spine at the shoulder."""
        root = np.array([0.0, 0.036, 0.048])
        inner = rot_x(flap) @ rot_y(twist)
        outer = rot_x(flap + droop) @ rot_y(1.5 * twist)

        def away(angle):  # angle from straight out, positive toward the tail
            return np.array([-np.sin(angle), np.cos(angle), 0.0])

        elbow = root + inner @ (HUMERUS * away((0.36 + 0.45 * fold) * (1 - tuck) + 1.34 * tuck))
        wrist = elbow + inner @ (FOREARM * away(-(0.50 + 0.45 * fold) * (1 - tuck) - 1.28 * tuck))
        b = np.linspace(0, 1, 44)[:, None]
        fingers = []
        lengths = (0.62, 0.61, 0.53, 0.43)
        for i, (angle, length) in enumerate(zip((0.10, 0.60, 1.08, 1.62), lengths, strict=True)):
            a = (angle + fold * (0.95 + 0.10 * i)) * (1 - tuck) + (1.53 + 0.075 * i) * tuck
            d, perp = away(a), away(a + np.pi / 2)
            line = (
                d * length * b
                + perp * (0.10 * length) * b**2
                + np.array([0, 0, 1.0]) * (0.10 * billow - 0.05) * length * b**2
            )
            fingers.append(wrist + line @ outer.T)
        parts = []
        lift = outer @ np.array([0, 0, 1.0])
        for f0, f1 in zip(fingers[:-1], fingers[1:], strict=True):
            parts.append(self._membrane(f0, f1, lift, billow, scallop=0.20))
        # From the last finger along the arm to the flank.
        a = np.linspace(0, 1, 40)[:, None]
        arm_len = np.array(
            [
                0,
                np.linalg.norm(wrist - elbow),
                np.linalg.norm(wrist - elbow) + np.linalg.norm(elbow - root),
            ]
        )
        arm = np.stack(
            [
                np.interp(a[:, 0] * arm_len[-1], arm_len, [wrist[k], elbow[k], root[k]])
                for k in range(3)
            ],
            -1,
        )
        hip = np.array([-0.300, 0.034, 0.016])
        tail_edge = fingers[-1][-1] + (hip - fingers[-1][-1]) * a
        tail_edge = tail_edge + (arm - tail_edge) * (0.26 * 4 * a * (1 - a))
        b2 = np.linspace(0, 1, 44)[None, :, None]
        first = fingers[-1][None]
        grid = arm[:, None] * (1 - b2) + tail_edge[:, None] * b2
        grid = grid + (first - grid[:1]) * (1 - a[:, None]) ** 3  # meet the finger exactly
        puff = np.sin(np.pi * a[:, None]) * np.sin(np.pi * np.clip(b2 * 0.85, 0, 1))
        grid = grid + inner @ np.array([0, 0, 1.0]) * 0.055 * billow * puff
        parts.append(self._sheet(grid, a, b2[0]))
        out = [("wing", merge(parts))]

        skin = [
            place(self.arms[0], _aim(elbow - root, inner[:, 2]), root),
            place(self.arms[1], _aim(wrist - elbow, inner[:, 2]), elbow),
        ]
        ball = np.linspace(-1, 1, 9)
        for c, r in ((elbow, 0.0175), (wrist, 0.0145)):
            pts = c + ball[:, None] * r * np.array([0, 1.0, 0])
            skin.append(
                tube(pts, r * np.sqrt(np.clip(1 - ball**2, 0.0004, 1)), sides=12, uv=(0.40, 0.95))
            )
        for line in fingers:
            q = np.linspace(0, 1, len(line))
            skin.append(
                tube(
                    line,
                    0.0098 * (1 - q) ** 0.8 + 0.0016,
                    up=lift,
                    sides=9,
                    uv=(0.36 - 0.14 * q, 0.9 + 0 * q),
                )
            )
        out.append(("skin", merge(skin)))
        q = np.linspace(0, 1, 12)
        thumb = spline(
            [
                wrist,
                wrist + inner @ np.array([0.040, 0.012, 0.012]),
                wrist + inner @ np.array([0.066, 0.016, -0.012]),
            ],
            12,
        )
        bone = [
            tube(thumb, 0.0095 * (1 - q**1.4) + 0.0004, sides=9, uv=(0.2 + 0.6 * q, 0.9 + 0 * q))
        ]
        for line in fingers:  # a small claw at each fingertip
            d = unit(line[-1] - line[-4])
            tip = line[-1] + d * 0.026 * q[:, None]
            bone.append(
                tube(
                    tip,
                    0.0030 * (1 - q**1.4) + 0.0003,
                    up=lift,
                    sides=6,
                    uv=(0.3 + 0.5 * q, 0.9 + 0 * q),
                )
            )
        out.append(("bone", merge(bone)))
        return out

    def _membrane(self, f0, f1, lift, billow, scallop):
        a = np.linspace(0, 1, 30)[:, None]
        n = len(f0)
        reach = 1 - scallop * 4 * a * (1 - a)
        b = np.linspace(0, 1, n)[None] * reach
        i = np.clip(b * (n - 1), 0, n - 1.001)
        k = i.astype(int)
        t = (i - k)[..., None]
        p0 = f0[k] * (1 - t) + f0[k + 1] * t
        p1 = f1[k] * (1 - t) + f1[k + 1] * t
        grid = p0 * (1 - a[..., None]) + p1 * a[..., None]
        puff = np.sin(np.pi * a) * b**1.1
        return self._sheet(
            grid + lift * (0.050 * billow * puff)[..., None], a, np.linspace(0, 1, n)[:, None]
        )

    def _sheet(self, grid, a, b):
        """A two-sided membrane from a (rows, cols, 3) grid."""
        rows, cols = grid.shape[:2]
        n = grid_normals(grid, False)
        f = grid_faces(rows, cols, False)
        aa, bb = np.broadcast_arrays(np.asarray(a).reshape(-1, 1), np.asarray(b).reshape(1, -1))
        wob = 0.035 * np.sin(11 * bb + 3 * aa) + 0.02 * np.sin(23 * bb)
        veins = np.zeros((rows, cols))
        for c in (0.25, 0.5, 0.75):
            veins += np.exp(-(((aa - c + wob) / 0.022) ** 2)) * (0.9 - 0.5 * bb)
        veins += (
            0.6
            * np.exp(-(((np.mod(bb * 5 + 0.7 * np.sin(5 * aa), 1) - 0.5) / 0.05) ** 2))
            * (1 - bb)
        )
        edge = 4 * aa * (1 - aa)
        hue = 0.34 + 0.36 * edge * (0.35 + 0.65 * bb) - 0.22 * np.clip(veins, 0, 1)
        shade = (0.55 + 0.45 * smoothstep(edge, 0.0, 0.5)) * (1 - 0.25 * smoothstep(bb, 0.93, 1.0))
        t = np.stack([np.clip(hue, 0.02, 0.98), shade], -1).reshape(-1, 2)
        p, n = grid.reshape(-1, 3), n.reshape(-1, 3)
        eps = 0.0009
        return merge([(p + n * eps, n, f, t), (p - n * eps, -n, f[:, ::-1], t)])


def _aim(direction, up):
    """Rotation taking +y to direction and +z as near to up as it can."""
    y = unit(direction)
    x = unit(np.cross(y, up))
    return np.stack([x, y, np.cross(x, y)], -1)


def build_arms():
    """The two bones of a wing's arm, each along +y from the origin."""
    q = np.linspace(-0.03, 1, 7)[:, None]
    upper = _limb(q * [0, HUMERUS, 0], [0.024, 0.030, 0.029, 0.024, 0.020, 0.0175, 0.017], 70, 26)
    lower = _limb(q * [0, FOREARM, 0], [0.017, 0.021, 0.0215, 0.018, 0.0145, 0.0125, 0.012], 80, 22)
    return upper, lower
