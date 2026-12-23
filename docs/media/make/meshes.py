"""Mesh tools for the README pictures: tubes, and solids carved from distance functions.

A part is (vertices, normals, faces, uv), all numpy arrays, one row per vertex or face.
"""

import numpy as np


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def smoothstep(x, lo=0.0, hi=1.0):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def table(knots, values, x, blur=0.02):
    """Smooth curve through (knots, values), evaluated at x."""
    knots, values = np.asarray(knots, float), np.asarray(values, float)
    lo, hi = knots[0], knots[-1]
    dense = np.linspace(lo - 0.25 * (hi - lo), hi + 0.25 * (hi - lo), 1201)
    y = np.interp(dense, knots, values)
    step = dense[1] - dense[0]
    half = max(1, int(3 * blur / step))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) * step / blur) ** 2)
    y = np.convolve(np.pad(y, half, mode="edge"), kernel / kernel.sum(), mode="valid")
    return np.interp(x, dense, y)


def spline(points, n):
    """Catmull-Rom curve through the points, n samples."""
    p = np.asarray(points, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    s = np.linspace(0, len(p) - 3 - 1e-9, n)
    i = s.astype(int)
    t = (s - i)[:, None]
    a, b, c, d = p[i], p[i + 1], p[i + 2], p[i + 3]
    return 0.5 * (
        2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3
    )


# --- grids and tubes ------------------------------------------------------------------------


def grid_faces(rows, cols, wrap):
    i = np.arange(rows - 1)[:, None]
    j = np.arange(cols if wrap else cols - 1)[None, :]
    k = (j + 1) % cols
    a, b = i * cols + j, i * cols + k
    c, d = (i + 1) * cols + k, (i + 1) * cols + j
    return np.concatenate(
        [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]
    ).astype(np.int32)


def grid_normals(p, wrap):
    """Normals of a (rows, cols, 3) grid, matching grid_faces' winding."""
    du = np.gradient(p, axis=0)
    dv = np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1) if wrap else np.gradient(p, axis=1)
    return unit(np.cross(dv, du))


def tube(curve, radius, up=(0, 0, 1), sides=10, uv=(0.5, 1.0)):
    """A tube along a curve. radius is (n,) or (n, 2): half-width across, half-height along up."""
    curve = np.asarray(curve, float)
    radius = np.asarray(radius, float)
    if radius.ndim == 1:
        radius = np.stack([radius, radius], -1)
    tangent = unit(np.gradient(curve, axis=0))
    up = np.asarray(up, float)
    up = np.broadcast_to(up, curve.shape)
    u = unit(up - (up * tangent).sum(-1, keepdims=True) * tangent)
    side = np.cross(u, tangent)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    p = (
        curve[:, None]
        + radius[:, None, :1] * np.cos(ang)[None, :, None] * side[:, None]
        + radius[:, None, 1:] * np.sin(ang)[None, :, None] * u[:, None]
    )
    n = grid_normals(p, True)
    f = grid_faces(len(curve), sides, True)
    if ((p - curve[:, None]) * n).sum() < 0:
        n, f = -n, f[:, ::-1]
    p, n = p.reshape(-1, 3), n.reshape(-1, 3)
    if np.ndim(uv[0]) or np.ndim(uv[1]):
        t = np.stack([np.repeat(np.broadcast_to(c, len(curve)), sides) for c in uv], -1)
    else:
        t = np.tile(np.asarray(uv, float), (len(p), 1))
    return p, n, f, t


def merge(parts):
    v, n, f, t, base = [], [], [], [], 0
    for pv, pn, pf, pt in parts:
        v.append(pv)
        n.append(pn)
        f.append(pf + base)
        t.append(pt)
        base += len(pv)
    return np.concatenate(v), np.concatenate(n), np.concatenate(f), np.concatenate(t)


def mirror(part):
    """The part reflected in the y = 0 plane."""
    v, n, f, t = part
    flip = np.array([1.0, -1.0, 1.0])
    return v * flip, n * flip, f[:, ::-1], t


def place(part, rot, pos, scale=1.0):
    v, n, f, t = part
    return v * scale @ rot.T + pos, n @ rot.T, f, t


# --- distance functions ---------------------------------------------------------------------


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k):
    return -smin(-a, -b, k)


def sd_ellipsoid(p, center, radii):
    q = p - np.asarray(center)
    r = np.asarray(radii, float)
    k0 = np.linalg.norm(q / r, axis=-1)
    k1 = np.linalg.norm(q / r**2, axis=-1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def sd_chain(p, points):
    """Union of tapered capsules through points (x, y, z, radius)."""
    d = np.full(p.shape[:-1], np.inf)
    pts = np.asarray(points, float)
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        ab = b[:3] - a[:3]
        t = np.clip(((p - a[:3]) @ ab) / (ab @ ab), 0, 1)
        d = np.minimum(
            d, np.linalg.norm(p - a[:3] - t[..., None] * ab, axis=-1) - (a[3] + t * (b[3] - a[3]))
        )
    return d


def sd_loft(p, xs, width, top, bottom, power=2.4, blur=0.03):
    """A solid along x whose cross-section is a superellipse of the given profile."""
    x = np.clip(p[..., 0], xs[0], xs[-1])
    w = table(xs, width, x, blur)
    hi, lo = table(xs, top, x, blur), table(xs, bottom, x, blur)
    c, h = (hi + lo) / 2, np.maximum((hi - lo) / 2, 1e-3)
    q = (np.abs(p[..., 1] / w) ** power + np.abs((p[..., 2] - c) / h) ** power) ** (1 / power)
    d = (q - 1) * np.minimum(w, h)
    over = p[..., 0] - x
    return np.where(over == 0, d, np.sqrt(np.maximum(d, 0) ** 2 + over**2) + np.minimum(d, 0))


def cells(p, size, seed=0):
    """Worley noise: distance from each point to the nearest of a jittered grid of seeds, and
    a random number in [0, 1) for that seed."""
    q = p / size
    base = np.floor(q)
    best = np.full(len(p), np.inf)
    tag = np.zeros(len(p))
    for off in np.ndindex(3, 3, 3):
        cell = base + np.array(off) - 1
        h = (
            np.sin(
                cell
                @ np.array([[127.1, 269.5, 113.5], [311.7, 183.3, 271.9], [74.7, 246.1, 124.6]])
                + seed
            )
            * 43758.5453
        )
        h -= np.floor(h)
        d = np.linalg.norm(cell + 0.15 + 0.7 * h - q, axis=-1)
        near = d < best
        best = np.where(near, d, best)
        tag = np.where(near, h[:, 0], tag)
    return best, tag


def carve(sdf, lo, hi, step):
    """Surface-nets mesh of sdf(points) = 0 inside the box lo..hi. Returns (vertices, faces)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / step).astype(int) + 1
    axes = [lo[k] + step * np.arange(n[k]) for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    f = sdf(grid.reshape(-1, 3)).reshape(n)
    corners = list(np.ndindex(2, 2, 2))
    total = np.zeros((*(n - 1), 3))
    count = np.zeros(n - 1)

    def at(c):
        return f[tuple(slice(c[k], n[k] - 1 + c[k]) for k in range(3))]

    for a in corners:
        for b in corners:
            if a < b and sum(abs(x - y) for x, y in zip(a, b, strict=True)) == 1:
                fa, fb = at(a), at(b)
                hit = (fa < 0) != (fb < 0)
                t = np.where(hit, fa / np.where(hit, fa - fb, 1), 0)[..., None]
                total += hit[..., None] * (np.array(a) + t * (np.array(b) - np.array(a)))
                count += hit
    active = count > 0
    index = np.full(n - 1, -1)
    index[active] = np.arange(active.sum())
    where = np.argwhere(active)
    verts = lo + step * (where + total[active] / count[active][:, None])
    faces = []
    for ax in range(3):
        b, c = (ax + 1) % 3, (ax + 2) % 3
        lower = [slice(None)] * 3
        upper = [slice(None)] * 3
        lower[ax], upper[ax] = slice(0, -1), slice(1, None)
        for k in (b, c):
            lower[k] = upper[k] = slice(1, -1)
        inside, outside = f[tuple(lower)] < 0, f[tuple(upper)] < 0
        for flip, sel in ((False, inside & ~outside), (True, ~inside & outside)):
            e = np.argwhere(sel)
            e[:, b] += 1
            e[:, c] += 1
            quad = []
            for db, dc in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
                q = e.copy()
                q[:, b] += db
                q[:, c] += dc
                quad.append(index[tuple(q.T)])
            q = np.stack(quad, -1)
            if flip:
                q = q[:, ::-1]
            faces.append(q[:, [0, 1, 2]])
            faces.append(q[:, [0, 2, 3]])
    return verts, np.concatenate(faces).astype(np.int32)


def sdf_normals(sdf, v, h=1e-3):
    g = np.zeros_like(v)
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        g[:, k] = sdf(v + e) - sdf(v - e)
    return unit(g)


def sdf_occlusion(sdf, v, n, reach):
    """Rough ambient occlusion in [0, 1] (1 = open) from distances sampled along the normal."""
    occ = np.zeros(len(v))
    weight = 0.0
    for k, d in enumerate((0.25, 0.5, 1.0)):
        w = 0.6**k
        occ += w * np.clip(sdf(v + n * d * reach) / (d * reach), 0, 1)
        weight += w
    return occ / weight
