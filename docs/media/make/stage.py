"""The set for the README pictures: the project's own scene, the dragon, a title and a night sky.

MuJoCo draws the geometry and the shadows, one light per pass. The passes are then lit per pixel in
linear colour here, which allows firelight, translucent wings, haze and glow.
"""

from pathlib import Path

import mujoco
import numpy as np
from dragon import Dragon, ramp_image
from meshes import carve, sdf_normals, smax, smoothstep, unit
from PIL import Image

from llm_arm.sim.env import SCENE_XML

F = np.float32
SRGB = np.arange(256) / 255.0
LINEAR = np.where(SRGB <= 0.04045, SRGB / 12.92, ((SRGB + 0.055) / 1.055) ** 2.4).astype(F)
NEAR, FAR = 0.15, 90.0

# How each kind of surface answers light: roughness and specular strength.
SURFACES = {
    "other": (0.40, 0.45),
    "skin": (0.38, 0.60),
    "bone": (0.30, 0.70),
    "wing": (0.55, 0.30),
    "eye": (0.12, 1.00),
    "flesh": (0.25, 0.80),
    "robot": (0.28, 0.60),
    "letters": (0.26, 1.00),
    "table": (0.36, 0.55),
    "floor": (0.30, 0.60),
}
KIND = {name: i for i, name in enumerate(SURFACES)}
BUILT_IN = 0.3  # ambient light MuJoCo adds when a pass has no lights
KIND_STEP = 24  # a surface's id is stored in the blue channel as id * KIND_STEP

# --- title letters --------------------------------------------------------------------------

LETTERS = {
    "L": ([[(0, 0), (0.62, 0), (0.56, 0.21), (0.24, 0.21), (0.24, 1), (0, 1)]], [], 0.62),
    "M": (
        [
            [
                (0, 0), (0.22, 0), (0.22, 0.60), (0.45, 0.27), (0.68, 0.60), (0.68, 0),
                (0.90, 0), (0.90, 1), (0.70, 1), (0.45, 0.62), (0.20, 1), (0, 1),
            ]
        ],
        [],
        0.90,
    ),
    "A": (
        [
            [
                (0, 0), (0.24, 0), (0.315, 0.22), (0.585, 0.22), (0.66, 0), (0.90, 0),
                (0.575, 1), (0.325, 1),
            ]
        ],
        [[(0.378, 0.41), (0.522, 0.41), (0.45, 0.69)]],
        0.90,
    ),
    "R": (
        [
            [
                (0, 0), (0.23, 0), (0.23, 0.33), (0.36, 0.33), (0.53, 0), (0.80, 0),
                (0.595, 0.385), (0.75, 0.53), (0.75, 0.85), (0.60, 1), (0, 1),
            ]
        ],
        [[(0.23, 0.53), (0.45, 0.53), (0.52, 0.60), (0.52, 0.75), (0.45, 0.82), (0.23, 0.82)]],
        0.80,
    ),
}  # fmt: skip


def _polygon(p, corners):
    """Signed distance to a polygon in the plane."""
    v = np.asarray(corners, float)
    d = np.full(len(p), np.inf)
    s = np.ones(len(p))
    for i in range(len(v)):
        a, b = v[i], v[i - 1]
        e, w = b - a, p - a
        t = np.clip((w @ e) / (e @ e), 0, 1)
        d = np.minimum(d, ((w - t[:, None] * e) ** 2).sum(-1))
        c1, c2 = p[:, 1] >= a[1], p[:, 1] < b[1]
        c3 = e[0] * w[:, 1] > e[1] * w[:, 0]
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        s = np.where(flip, -s, s)
    return s * np.sqrt(d)


def letter_mesh(char, depth, bevel=0.028):
    """A solid letter of height 1, standing in the y-z plane and facing +x."""
    solid, holes, width = LETTERS[char]

    def sdf(p):
        q = p[:, 1:]
        d = np.min([_polygon(q, c) for c in solid], axis=0)
        for c in holes:
            d = np.maximum(d, -_polygon(q, c))
        side = np.abs(p[:, 0]) - depth / 2
        return np.maximum(smax(d, side, 1e-6), (d + side + bevel) * 0.7071)

    pad = 0.03
    step = 0.0125
    v, f = carve(sdf, (-depth / 2 - pad, -pad, -pad), (depth / 2 + pad, width + pad, 1 + pad), step)
    return v, sdf_normals(sdf, v, 2e-3), f, width


# --- noise and sky --------------------------------------------------------------------------


def noise2(shape, cell, seed, octaves=5, gain=0.5):
    """Fractal noise in about [0, 1]; cell is the size of the largest features in pixels."""
    rng = np.random.default_rng(seed)
    h, w = shape
    cy, cx = (cell, cell) if np.isscalar(cell) else cell
    total, weight, amp = np.zeros(shape, F), 0.0, 1.0
    for _ in range(octaves):
        gh, gw = max(2, int(np.ceil(h / cy)) + 3), max(2, int(np.ceil(w / cx)) + 3)
        g = Image.fromarray(rng.random((gh, gw)).astype(F), mode="F")
        big = g.resize((int(gw * cx) + 1, int(gh * cy) + 1), Image.BICUBIC)
        a = np.asarray(big)
        oy, ox = int(cy), int(cx)
        total += amp * a[oy : oy + h, ox : ox + w]
        weight += amp
        amp *= gain
        cy, cx = max(cy / 2, 1.01), max(cx / 2, 1.01)
    return total / weight


def _box(a, r):
    """Running mean over 2r + 1 columns."""
    if r < 1:
        return a
    c = np.cumsum(np.pad(a, ((0, 0), (r + 1, r)), mode="edge"), axis=1, dtype=np.float64)
    return ((c[:, 2 * r + 1 :] - c[:, : -2 * r - 1]) / (2 * r + 1)).astype(F)


def blur(img, sigma):
    """Gaussian blur of a float image, (h, w) or (h, w, 3), as three box blurs each way."""
    if img.ndim == 3:
        return np.stack([blur(img[..., k], sigma) for k in range(img.shape[2])], -1)
    ideal = np.sqrt(4 * sigma * sigma + 1)
    lo = int((ideal - 1) // 2)
    wl = 2 * lo + 1
    m = round((12 * sigma**2 - 3 * wl**2 - 12 * wl - 9) / (-4 * wl - 4))
    a = img.astype(F)
    for _ in range(2):
        for i in range(3):
            a = _box(a, lo if i < m else lo + 1)
        a = np.ascontiguousarray(a.T)
    return a


MARIA = (  # the moon's dark plains: centre, radius, depth, in moon radii (x right, y down)
    (-0.42, -0.30, 0.34, 1.0), (-0.52, 0.10, 0.30, 0.85), (-0.12, -0.52, 0.24, 0.8),
    (0.22, -0.34, 0.24, 1.0), (0.40, -0.08, 0.22, 0.95), (0.62, 0.06, 0.15, 0.7),
    (0.70, -0.32, 0.12, 0.8), (-0.22, 0.34, 0.17, 0.6), (0.02, -0.02, 0.18, 0.45),
)  # fmt: skip


def moon_face(u, v, seed):
    """Brightness of the moon at (u, v), given in moon radii from its centre."""
    size = u.shape
    pixels = 1 / max(u[0, 1] - u[0, 0], 1e-6)
    warp = [noise2(size, 0.55 * pixels, seed + i, 5, 0.55) - 0.5 for i in (1, 2)]
    x, y = u + 0.55 * warp[0], v + 0.55 * warp[1]
    sea = np.zeros(size, F)
    for cx, cy, r, d in MARIA:
        sea = np.maximum(sea, d * (1 - smoothstep(np.hypot(x - cx, y - cy) / r, 0.70, 1.25)))
    grain = noise2(size, 0.16 * pixels, seed + 3, 5, 0.6) - 0.5
    face = 0.98 - 0.62 * sea + 0.42 * grain
    rng = np.random.default_rng(seed)
    for _ in range(90):
        cx, cy = rng.uniform(-0.95, 0.95, 2)
        r = 0.012 + 0.035 * rng.random() ** 3
        d = np.hypot(u - cx, v - cy) / r
        face += 0.07 * np.exp(-(((d - 1) / 0.28) ** 2)) - 0.09 * np.exp(-((d / 0.75) ** 2))
    for cx, cy, r in (
        (-0.10, 0.70, 0.05),
        (-0.34, -0.02, 0.035),
        (0.48, 0.42, 0.03),
    ):  # young craters with rays
        d, a = np.hypot(u - cx, v - cy), np.arctan2(v - cy, u - cx)
        rays = np.clip(np.cos(9 * a + 2 * np.sin(4 * a)), 0, 1) ** 2
        face += (0.10 + 0.16 * rays) * np.exp(-d / (5 * r)) - 0.12 * np.exp(-((d / (0.6 * r)) ** 2))
    return np.clip(face, 0.2, 1.25)


def make_sky(w, h, horizon, moon, moon_r, seed=7):
    """Night sky in linear colour. horizon and moon are in pixels."""
    k = h / 1120.0  # feature sizes are tuned at this height
    yy, xx = np.mgrid[0:h, 0:w].astype(F)
    up = np.clip((horizon - yy) / horizon, 0, 1)[..., None]
    low, mid, top = (
        np.array([0.050, 0.082, 0.135]),
        np.array([0.016, 0.030, 0.070]),
        np.array([0.004, 0.008, 0.026]),
    )
    sky = low * (1 - up) ** 2.2 + mid * (1 - (2 * up - 1) ** 2).clip(0, 1) * 0.8 + top * up
    dist = np.hypot(xx - moon[0], yy - moon[1])
    # Stars.
    rng = np.random.default_rng(seed)
    stars = np.zeros((h, w), F)
    for _ in range(900):
        x, y = rng.uniform(4, w - 5), rng.uniform(4, horizon * 0.96)
        b = rng.pareto(1.6) * 0.10 + 0.05
        s = (0.9 + 0.5 * min(b, 1.0)) * max(k, 0.6)
        x0, y0 = int(x), int(y)
        r = slice(max(y0 - 4, 0), y0 + 5), slice(max(x0 - 4, 0), x0 + 5)
        stars[r] += min(b, 1.8) * np.exp(-((xx[r] - x) ** 2 + (yy[r] - y) ** 2) / (2 * s * s))
    sky = (
        sky
        + stars[..., None]
        * np.array([0.80, 0.90, 1.0])
        * np.clip(dist / (moon_r * 5) - 0.25, 0, 1)[..., None]
    )
    # Moon and its glow.
    halo = 0.30 * np.exp(-np.maximum(dist - moon_r, 0) / (0.55 * moon_r)) + 0.12 * np.exp(
        -dist / (3.2 * moon_r)
    )
    cloud = noise2((h, w), (90 * k, 420 * k), seed + 1, 6, 0.55)
    wisps = np.clip((cloud - 0.47) * 4.2, 0, 1) * np.clip(
        1.1 - np.abs(yy - horizon * 0.52) / (horizon * 0.60), 0, 1
    )
    wisps *= smoothstep(dist / moon_r, 1.0, 1.9)
    lit = 0.045 + 0.55 * np.exp(-dist / (2.4 * moon_r))
    sky = (
        sky * (1 - 0.55 * wisps[..., None])
        + wisps[..., None] * lit[..., None] * np.array([0.42, 0.55, 0.80]) * 0.55
    )
    sky = sky + halo[..., None] * np.array([0.50, 0.68, 1.0]) * 0.55
    limb = np.sqrt(np.clip(1 - (dist / moon_r) ** 2, 0, 1))
    disc = np.clip((moon_r - dist) / 1.5 + 0.5, 0, 1)
    ys, xs = (slice(max(int(c - moon_r) - 3, 0), int(c + moon_r) + 4) for c in (moon[1], moon[0]))
    face = np.zeros((h, w), F)
    face[ys, xs] = moon_face((xx[ys, xs] - moon[0]) / moon_r, (yy[ys, xs] - moon[1]) / moon_r, seed)
    face *= 0.72 + 0.28 * limb
    sky = (
        sky * (1 - disc[..., None]) + (disc * face)[..., None] * np.array([0.93, 1.00, 1.10]) * 0.60
    )
    # Mountains, far to near.
    for layer, (base, tall, cell, tone, mist) in enumerate(
        (
            (0.030, 0.30, 640, (0.030, 0.050, 0.090), 0.85),
            (0.015, 0.21, 460, (0.014, 0.025, 0.050), 0.60),
            (0.000, 0.12, 300, (0.005, 0.010, 0.022), 0.40),
        )
    ):
        r = noise2((8, w), (8, cell * k), seed + 20 + layer, 7, 0.52)[4]
        ridge = 1 - np.abs(2 * r - 1) * 1.6
        ridge = np.clip(ridge, 0, 1) ** 1.5
        edge = np.clip(np.abs(np.arange(w) / w - 0.5) * 2, 0, 1)
        height = horizon * (base + tall * ridge * (0.45 + 0.65 * edge**1.2))
        crest = horizon - height
        inside = np.clip(yy - crest[None] + 0.5, 0, 1)
        depth = np.clip((yy - crest[None]) / (0.24 * horizon), 0, 1)
        slope = np.gradient(blur(np.tile(height, (3, 1)), 9 * k)[1])
        toward = np.clip((moon[0] - np.arange(w)) / (0.18 * w), -1, 1)
        rough = noise2((h, w), (110 * k, 90 * k), seed + 40 + layer, 6, 0.62)
        snow = np.clip(0.45 - slope * toward * 0.9, 0, 1)[None] * np.clip(
            0.75 - depth * 2.2 + (rough - 0.5) * 5.0, 0, 1
        )
        col = np.array(tone) * (1 + 3.4 * snow[..., None])
        col = col * (1 - 0.30 * mist) + low * 0.30 * mist
        sky = sky * (1 - inside[..., None]) + col * inside[..., None]
    band = np.exp(-np.maximum(horizon - yy, 0) / (0.050 * h))[..., None] * 0.80
    return (sky * (1 - band) + low * 1.15 * band).astype(F)


# --- the stage ------------------------------------------------------------------------------


class Stage:
    def __init__(
        self,
        width,
        height,
        supersample=2,
        *,
        dragon_scale=1.0,
        title=True,
        table_half_width=2.4,
        cap=0.42,
        letters_x=0.02,
        gap=0.42,
    ):
        self.w, self.h = width * supersample, height * supersample
        self.ss = supersample
        spec = mujoco.MjSpec.from_file(str(Path(SCENE_XML)))
        spec.visual.global_.offwidth, spec.visual.global_.offheight = self.w, self.h
        spec.visual.quality.shadowsize = 8192
        spec.visual.quality.offsamples = 0
        spec.visual.map.shadowclip = 2.7
        spec.material("table").rgba = [0.40, 0.29, 0.22, 1]
        if table_half_width:
            top = spec.geom("table_top")
            top.size, top.pos = [0.85, table_half_width, 0.025], [0.25, 0, -0.025]
            for i in range(1, 5):
                g = spec.geom(f"table_leg_{i}")
                g.pos = [g.pos[0], np.sign(g.pos[1]) * (table_half_width - 0.06), g.pos[2]]
        self.letters = []
        if title:
            spec.add_material(name="letters", rgba=[0.74, 0.75, 0.80, 1])
            self._add_word(spec, "LLM", cap, letters_x, right_edge=-gap)
            self._add_word(spec, "ARM", cap, letters_x, left_edge=gap)
        self.dragon = Dragon(dragon_scale) if dragon_scale else None
        if self.dragon:
            u = self.dragon.u * dragon_scale
            line = np.stack([-u, 0 * u, 0 * u], -1)
            first = self.dragon.pose(line, np.tile([0.0, 0, 1], (len(u), 1)))
            for mat, (v, n) in first.items():
                tex = spec.add_texture(
                    name=f"dragon_{mat}",
                    type=mujoco.mjtTexture.mjTEXTURE_2D,
                    width=256,
                    height=256,
                    nchannel=3,
                )
                tex.data = ramp_image(mat).tobytes()
                spec.add_material(name=f"dragon_{mat}").textures[
                    mujoco.mjtTextureRole.mjTEXROLE_RGB
                ] = tex.name
                f = self.dragon.faces[mat]
                spec.add_mesh(
                    name=f"dragon_{mat}",
                    uservert=v.ravel(),
                    usernormal=n.ravel(),
                    userface=f.ravel(),
                    userfacenormal=f.ravel(),
                    usertexcoord=self.dragon.uv[mat].ravel(),
                    userfacetexcoord=f.ravel(),
                    inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
                )
                spec.worldbody.add_geom(
                    name=f"dragon_{mat}",
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname=f"dragon_{mat}",
                    material=f"dragon_{mat}",
                    contype=0,
                    conaffinity=0,
                )
        self.model = m = spec.compile()
        self.data = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, self.data, m.key("home").id)
        mujoco.mj_forward(m, self.data)
        self.gl = mujoco.GLContext(self.w, self.h)
        self.gl.make_current()
        self.con = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_100)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
        self.con.readDepthMap = mujoco.mjtDepthMap.mjDEPTH_ZEROFAR
        self.scene = mujoco.MjvScene(m, maxgeom=2000)
        self.opt = mujoco.MjvOption()
        self.rect = mujoco.MjrRect(0, 0, self.w, self.h)
        self._slots = {}
        if self.dragon:
            for mat, (v, _) in first.items():
                g, mesh = m.geom(f"dragon_{mat}").id, m.mesh(f"dragon_{mat}").id
                assert m.mesh_vertnum[mesh] == len(v) and m.mesh_normalnum[mesh] == len(v)
                self._slots[mat] = (g, mesh, m.mesh_vertadr[mesh], m.mesh_normaladr[mesh], len(v))
        self._kind = [self._surface(i) for i in range(m.ngeom)]

    def _add_word(self, spec, word, cap, x, left_edge=None, right_edge=None):
        space, depth = 0.115, 0.34
        parts = [letter_mesh(c, depth) for c in word]
        total = sum(p[3] for p in parts) + space * (len(word) - 1)
        y = left_edge if left_edge is not None else right_edge - total * cap
        for i, (v, n, f, width) in enumerate(parts):
            name = f"letter_{word}_{i}"
            p = v * cap + np.array([x, y, 0.0])
            spec.add_mesh(
                name=name,
                uservert=p.ravel(),
                usernormal=n.ravel(),
                userface=f.ravel(),
                userfacenormal=f.ravel(),
                inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
            )
            spec.worldbody.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=name,
                material="letters",
                contype=0,
                conaffinity=0,
            )
            y += (width + space) * cap

    def _surface(self, geom):
        m = self.model
        name = m.geom(geom).name
        if name.startswith("dragon_"):
            return name[7:]
        if name.startswith("letter_"):
            return "letters"
        if name in ("floor",):
            return "floor"
        if name.startswith("table"):
            return "table"
        root = m.body(m.body_rootid[m.geom_bodyid[geom]]).name
        return "robot" if root == "link0" else "other"

    # ---------------------------------------------------------------- posing

    def set_arm(self, q, width=0.04, hold=None):
        """Joint angles, finger opening, and a cube to carry between the fingertips."""
        m, d = self.model, self.data
        for i, a in enumerate(q):
            d.qpos[m.joint(f"joint{i + 1}").qposadr[0]] = a
        for f in ("finger_joint1", "finger_joint2"):
            d.qpos[m.joint(f).qposadr[0]] = width / 2
        mujoco.mj_kinematics(m, d)
        hand = m.body("hand").id
        rot = d.xmat[hand].reshape(3, 3)
        tcp = d.xpos[hand] + rot @ np.array([0, 0, 0.1034])
        if hold:
            adr = m.joint(hold).qposadr[0]
            d.qpos[adr : adr + 3] = tcp
            mujoco.mju_mat2Quat(d.qpos[adr + 3 : adr + 7], rot.ravel())
        mujoco.mj_kinematics(m, d)
        return tcp

    def set_cube(self, name, pos, yaw=0.0):
        adr = self.model.joint(name).qposadr[0]
        self.data.qpos[adr : adr + 7] = [*pos, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_kinematics(self.model, self.data)

    def set_dragon(self, spine, up, **pose):
        m, d = self.model, self.data
        for mat, (v, n) in self.dragon.pose(spine, up, **pose).items():
            g, mesh, va, na, count = self._slots[mat]
            r, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            m.mesh_vert[va : va + count] = (v - p) @ r
            m.mesh_normal[na : na + count] = n @ r
            mujoco.mjr_uploadMesh(m, self.con, mesh)

    def look(self, pos, target, fovy, shift=(0.0, 0.0)):
        """Camera position, target and vertical field of view (degrees)."""
        self.eye = np.asarray(pos, float)
        self.fwd = unit(np.asarray(target, float) - self.eye)
        self.right = unit(np.cross(self.fwd, (0, 0, 1)))
        self.upv = np.cross(self.right, self.fwd)
        self.tan = np.tan(np.radians(fovy) / 2)
        # MuJoCo centres the endless lake under the camera of the scene before, so make one now.
        self._begin()

    def project(self, p):
        """Pixel x, y and depth of world points."""
        q = np.asarray(p, float) - self.eye
        z = q @ self.fwd
        s = self.h / (2 * self.tan) / np.maximum(z, 1e-3)
        return self.w / 2 + (q @ self.right) * s, self.h / 2 - (q @ self.upv) * s, z

    # ---------------------------------------------------------------- passes

    def _begin(self):
        cam = mujoco.MjvCamera()
        mujoco.mjv_updateScene(
            self.model, self.data, self.opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, self.scene
        )
        top = NEAR * self.tan
        for c in self.scene.camera:
            c.pos, c.forward, c.up = self.eye, self.fwd, self.upv
            c.frustum_near, c.frustum_far = NEAR, FAR
            c.frustum_center, c.frustum_width = 0.0, top * self.w / self.h
            c.frustum_bottom, c.frustum_top = -top, top
        fl = self.scene.flags
        fl[:] = 0
        fl[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 1
        self._geoms = []
        for i in range(self.scene.ngeom):
            g = self.scene.geoms[i]
            kind = self._kind[g.objid] if g.objtype == mujoco.mjtObj.mjOBJ_GEOM else "other"
            self._geoms.append((g, kind, np.array(g.rgba), g.matid, g.texid))
            g.reflectance = g.specular = g.shininess = 0.0

    def _dress(self, how):
        for g, kind, rgba, mat, tex in self._geoms:
            if how == "albedo":
                g.rgba, g.matid, g.texid, g.emission = rgba, mat, tex, 1 - BUILT_IN
            elif how == "surface":
                g.rgba, g.matid, g.texid, g.emission = (
                    (*SURFACES[kind], KIND[kind] * KIND_STEP / 255, 1.0),
                    -1,
                    -1,
                    1 - BUILT_IN,
                )
            else:
                g.rgba, g.matid, g.texid, g.emission = (1, 1, 1, 1), -1, -1, 0.0

    def _light(
        self,
        i,
        *,
        pos=(0, 0, 0),
        direction=(0, 0, -1),
        colour=(1, 1, 1),
        spot=False,
        shadow=False,
        cutoff=70,
    ):
        li = self.scene.lights[i]
        li.type = (
            mujoco.mjtLightType.mjLIGHT_SPOT if spot else mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        )
        li.pos, li.dir = pos, unit(np.asarray(direction, float))
        li.diffuse, li.ambient, li.specular = colour, (0, 0, 0), (0, 0, 0)
        li.attenuation, li.cutoff, li.exponent = (1, 0, 0), cutoff, 0.0
        li.castshadow, li.headlight, li.texid = shadow, 0, -1

    def _draw(self, lights, shadow=False, depth=False):
        self.scene.nlight = lights
        self.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(shadow)
        mujoco.mjr_render(self.rect, self.scene, self.con)
        rgb = np.empty((self.h, self.w, 3), np.uint8)
        z = np.empty((self.h, self.w), F) if depth else None
        mujoco.mjr_readPixels(rgb, z, self.rect, self.con)
        return (rgb[::-1], z[::-1]) if depth else rgb[::-1]

    def buffers(self):
        """Geometry passes: colour, surface, normals and depth."""
        self.gl.make_current()
        self._begin()
        self._dress("albedo")
        albedo, z = self._draw(0, depth=True)
        self._dress("surface")
        surface = self._draw(0)
        self._dress("white")
        axes = np.eye(3)
        for i in range(3):
            self._light(i, direction=-axes[i], colour=axes[i])
        plus = self._draw(3)
        for i in range(3):
            self._light(i, direction=axes[i], colour=axes[i])
        minus = self._draw(3)
        sky = z <= 0
        zfar, znear = np.float64(FAR), np.float64(NEAR)
        c = 0.5 * (zfar + znear) / (zfar - znear) - 0.5
        dd = zfar * znear / (zfar - znear)
        depth = (dd / (np.maximum(z, 1e-9) + c)).astype(F)
        return albedo, surface, plus, minus, depth, sky

    def shade(self, *, pos=None, direction=(0, 0, -1), spread=0.0, samples=1, cutoff=75):
        """White surfaces lit by one shadow-casting light, averaged over a small area light."""
        self._dress("white")
        total = np.zeros((self.h, self.w), F)
        d = unit(np.asarray(direction, float))
        a = unit(np.cross(d, (0.3, 0.9, 0.2)))
        b = np.cross(d, a)
        for i in range(samples):
            r = spread * np.sqrt((i + 0.5) / samples) if samples > 1 else 0.0
            t = i * 2.399963
            off = r * (np.cos(t) * a + np.sin(t) * b)
            if pos is None:
                self._light(
                    0,
                    pos=-d * 6 + off * 6 + np.array([0.2, 0, 0.4]),
                    direction=d - off,
                    shadow=True,
                )
            else:
                self._light(
                    0, pos=np.asarray(pos) + off, direction=d, spot=True, shadow=True, cutoff=cutoff
                )
            total += self._draw(1, shadow=True)[..., 0]
        return total / (255.0 * samples)

    def close(self):
        self.con.free()
        self.gl.free()


# --- lighting -------------------------------------------------------------------------------


def occlusion(depth, sky, normal, points, focal, radius=0.16, strength=1.5):
    """Screen-space ambient occlusion at half resolution; 1 is open."""
    p, n = points[::2, ::2], normal[::2, ::2]
    far = sky[::2, ::2]
    p = np.where(far[..., None], np.float32(1e4), p)
    occ = np.zeros(p.shape[:2], F)
    reach = 0.75 * radius * focal / 2 / 4.6
    count = 16
    for i in range(count):
        r = reach * ((i + 0.6) / count) ** 0.8
        t = i * 2.399963
        dx, dy = int(round(r * np.cos(t))), int(round(r * np.sin(t)))
        v = np.roll(p, (-dy, -dx), (0, 1)) - p
        d2 = np.einsum("ijk,ijk->ij", v, v) + 1e-8
        d = np.sqrt(d2)
        c = np.einsum("ijk,ijk->ij", v, n) / d
        occ += np.clip(c - 0.12, 0, 1) * np.clip(1 - d2 / (radius * radius), 0, 1)
    ao = np.clip(1 - strength * occ / count * 2.0, 0.05, 1)
    ao = blur(ao, 2.2)
    return np.repeat(np.repeat(ao, 2, 0), 2, 1)


def _hash_noise(x, y):
    """Smooth value noise in [0, 1] at points (x, y)."""
    xi, yi = np.floor(x), np.floor(y)
    fx, fy = x - xi, y - yi
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)

    def h(a, b):
        v = np.sin(a * 127.1 + b * 311.7) * 43758.547
        return v - np.floor(v)

    top = h(xi, yi) * (1 - fx) + h(xi + 1, yi) * fx
    low = h(xi, yi + 1) * (1 - fx) + h(xi + 1, yi + 1) * fx
    return (top * (1 - fy) + low * fy).astype(F)


def _planks(p):
    """Brightness of the table's boards at world points."""
    x, y = p[:, 0].astype(np.float64), p[:, 1].astype(np.float64)
    board = np.floor(x / 0.135)
    seam = np.abs(np.mod(x / 0.135, 1) - 0.5) * 2
    tone = 0.80 + 0.40 * _hash_noise(board * 7.3 + 0.5, 0 * y + 3.5)
    grain = _hash_noise(x * 95 + 3 * _hash_noise(x * 9, y * 2.2), y * 4.0 + board * 17)
    fine = _hash_noise(x * 260, y * 9.0 + board * 5)
    return tone * (0.66 + 0.42 * grain + 0.14 * fine) * (1 - 0.65 * smoothstep(seam, 0.955, 1.0))


class Look:
    """Turns a stage's passes into a picture in linear colour."""

    def __init__(
        self, stage, sky, moon, *, ambient=(0.048, 0.078, 0.145), bounce=(0.040, 0.036, 0.040)
    ):
        self.stage, self.sky = stage, sky
        self.ambient, self.bounce = np.array(ambient, F), np.array(bounce, F)
        self.low = sky[-1, 0]
        h, w = stage.h, stage.w
        x = (np.arange(w, dtype=F) + 0.5 - w / 2) * (2 * stage.tan / h)
        y = (h / 2 - np.arange(h, dtype=F) - 0.5) * (2 * stage.tan / h)
        self.rays = (
            stage.fwd + x[None, :, None] * stage.right + y[:, None, None] * stage.upv
        ).astype(F)
        self.moon_dir = unit(self.rays[int(moon[1]), int(moon[0])].astype(float)).astype(F)

    def _lake(self, p, view):
        """The floor as still water: sky, dark shore and a path of moonlight."""
        d = np.linalg.norm(p - self.stage.eye.astype(F), axis=-1)
        x, y = p[:, 0].astype(np.float64), p[:, 1].astype(np.float64)
        calm = 1 / (1 + (d / 14) ** 1.2)
        a = _hash_noise(x * 2.2, y * 1.1) - 0.5 + 0.6 * (_hash_noise(x * 5.1 + 9, y * 2.3) - 0.5)
        b = (
            _hash_noise(x * 2.0 + 40, y * 1.3 + 7)
            - 0.5
            + 0.6 * (_hash_noise(x * 4.7 + 3, y * 2.9 + 5) - 0.5)
        )
        n = unit(
            np.stack(
                [0.085 * a * calm + 0.02 * a, 0.060 * b * calm + 0.012 * b, np.ones_like(d)], -1
            )
        ).astype(F)
        v = -view
        r = v - 2 * np.einsum("ij,ij->i", v, n)[:, None] * n
        r[:, 2] = np.abs(r[:, 2])
        e = r[:, 2:3]
        sky = np.array([0.012, 0.022, 0.044], F) + np.array([0.030, 0.052, 0.090], F) * smoothstep(
            e, 0.02, 0.16
        )
        k = np.einsum("ij,j->i", r, self.moon_dir) - 1
        across = (
            r[:, 1]
            - self.moon_dir[1]
            * np.linalg.norm(r[:, :2], axis=-1)
            / np.linalg.norm(self.moon_dir[:2])
        ) / 0.050
        path = np.exp(-(across**2)) * np.exp(-np.maximum(self.moon_dir[2] - r[:, 2], 0) / 0.055)
        glint = 1.5 * np.exp(k * 1400) + 0.30 * path + 0.05 * np.exp(k * 40)
        return sky + glint[:, None] * np.array([0.60, 0.80, 1.10], F)

    def light(self, passes, lights, *, glow=0.0, eye_glow=3.0, eye_open=1.0):
        """lights: dicts with 'shade' (h, w), 'colour', and either 'dir', or 'pos' and 'soft'."""
        albedo, surface, plus, minus, depth, sky = passes
        st = self.stage
        pts = self.rays * depth[..., None] + st.eye.astype(F)
        n = plus.astype(F) - minus.astype(F)
        n /= np.maximum(np.sqrt(np.einsum("ijk,ijk->ij", n, n)), 1.0)[..., None]
        ao = occlusion(depth, sky, n, pts, st.h / (2 * st.tan))

        idx = np.flatnonzero(~sky)
        alb = LINEAR[albedo.reshape(-1, 3)[idx]] * F(0.86)
        sur = surface.reshape(-1, 3)[idx]
        kind = (sur[:, 2].astype(int) + KIND_STEP // 2) // KIND_STEP
        rough, spec = sur[:, 0].astype(F) / 255, sur[:, 1].astype(F) / 255
        nn, pp, aa = n.reshape(-1, 3)[idx], pts.reshape(-1, 3)[idx], ao.ravel()[idx]
        view = -self.rays.reshape(-1, 3)[idx]
        view /= np.linalg.norm(view, axis=-1, keepdims=True)
        wing, table, floor = kind == KIND["wing"], kind == KIND["table"], kind == KIND["floor"]
        flat = np.zeros(sky.size, bool)
        flat[idx] = table | (kind == KIND["letters"])
        flat = flat.reshape(sky.shape)
        share = np.maximum(blur(flat, 2.4), 1e-3)
        if table.any():
            alb[table] *= _planks(pp[table])[:, None]
        power = 2 / np.maximum(rough**4, 1e-3)
        gloss = (power + 8) / 25 * spec
        ndv = np.clip(np.einsum("ij,ij->i", nn, view), 0, 1)
        fres = 0.04 + 0.96 * (1 - ndv) ** 5

        up = (nn[:, 2:3] * 0.5 + 0.5).astype(F)
        out = alb * (self.ambient * up + self.bounce * (1 - up)) * aa[:, None]
        out[wing] *= 2.2
        out[(kind == KIND["skin"]) | (kind == KIND["bone"])] *= 3.4
        out += (fres * spec * aa * (0.30 + 0.70 * up[:, 0]))[:, None] * np.array(
            [0.10, 0.155, 0.26], F
        )
        for li in lights:
            grain = li["shade"]  # shadow maps are noisy on large flat faces: average it out there
            s = np.where(flat, blur(grain * flat, 2.4) / share, grain).ravel()[idx]
            colour = np.asarray(li["colour"], F)
            if "pos" in li:
                to = np.asarray(li["pos"], F) - pp
                d2 = np.einsum("ij,ij->i", to, to)
                to /= np.sqrt(d2)[:, None]
                fall = 1 / (d2 + F(li["soft"]))
            else:
                to = np.broadcast_to(np.asarray(-unit(np.asarray(li["dir"], float)), F), pp.shape)
                fall = np.ones(len(idx), F)
            half = to + view
            half /= np.maximum(np.linalg.norm(half, axis=-1, keepdims=True), 1e-6)
            ndh = np.clip(np.einsum("ij,ij->i", nn, half), 0, 1)
            shine = ndh**power * gloss * (0.05 + 0.95 * fres) * 1.6
            out += (alb + shine[:, None]) * (s * fall)[:, None] * colour
            if wing.any():  # light from behind glows red through the membranes
                back = np.clip(-np.einsum("ij,ij->i", nn[wing], to[wing]), 0, 1) * fall[wing]
                through = alb[wing] ** 0.7 * np.array([1.5, 0.62, 0.34], F)
                out[wing] += (
                    through
                    * back[:, None]
                    * (0.35 * colour + 0.65 * colour.mean())
                    * li.get("through", 0.5)
                )
        eye, mouth = kind == KIND["eye"], kind == KIND["flesh"]
        lid = out[eye] * np.array(
            [0.30, 0.06, 0.05], F
        )  # a closed eye is as dark as the skin around it
        out[eye] = lid + (out[eye] - lid) * F(eye_open) + alb[eye] * F(eye_glow)
        out[mouth] += glow * np.array([1.0, 0.30, 0.045], F)
        if floor.any():
            out[floor] = self._lake(pp[floor], view[floor]) * (0.35 + 0.65 * aa[floor, None])
        z = depth.ravel()[idx]
        fog = (1 - np.exp(-np.maximum(z - 6.0, 0) * 0.028))[:, None]
        img = self.sky.copy()
        img.reshape(-1, 3)[idx] = out * (1 - fog) + self.low * fog
        return img


def bloom(img, threshold=0.75, strength=0.30, scale=1.0):
    img = img.astype(F, copy=False)  # PIL reads the bytes as float32
    h, w = img.shape[:2]
    small = img[: h // 4 * 4, : w // 4 * 4].reshape(h // 4, 4, w // 4, 4, 3).mean((1, 3))
    lum = small.max(-1, keepdims=True)
    hot = small * np.clip((lum - threshold) / np.maximum(lum, 1e-4), 0, 1)
    total = np.zeros_like(hot)
    for r, k in ((2.5, 0.5), (8, 0.32), (26, 0.22)):
        total += k * blur(hot, r * scale)
    big = np.stack(
        [
            np.asarray(Image.fromarray(total[..., c], mode="F").resize((w, h), Image.BILINEAR))
            for c in range(3)
        ],
        -1,
    )
    return img + strength * big


def develop(img, ss, exposure=1.0, vignette=0.35):
    """Filmic curve, vignette, and averaging down to the final size."""
    h, w = img.shape[:2]
    x = np.maximum(img * exposure, 0)
    x = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    x = np.clip(x, 0, 1).reshape(h // ss, ss, w // ss, ss, 3).mean((1, 3))
    yy, xx = np.mgrid[-1 : 1 : (h // ss) * 1j, -1 : 1 : (w // ss) * 1j]
    x *= (1 - vignette * np.clip((xx**2 * 0.75 + yy**2 * 0.55) - 0.25, 0, 1))[..., None]
    y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-6) ** (1 / 2.4) - 0.055)
    return Image.fromarray(np.round(np.clip(y, 0, 1) * 255).astype(np.uint8))
