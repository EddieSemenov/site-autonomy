"""Seeded construction-site clutter for the demo. numpy + stdlib only.

Objects are NOT in the robot's map; it has to sense them. Placement rules:
- on the slab, clear of columns and of each other
- not within 1.5 m of a viewpoint or 3 m of the start, so every viewpoint stays inspectable
- about two thirds placed near the route (some on it), the rest anywhere in the zone
- the layout is rejected if Spot (as a 0.33 m half-width, i.e. aligned) could no longer reach every viewpoint
Optional: a fence across the route at 45 degrees with a narrow opening, so Spot has to line up its body.
"""

import math
from collections import deque

import numpy as np

# name, (size x range), (size y range), (height range), rgb
TYPES = [  # name, size x range, size y range, height range, rgb (construction-site colours)
    ("TimberPallets", (1.2, 1.2), (1.0, 1.0), (0.3, 1.2), (0.55, 0.38, 0.20)),
    ("BlockPallet", (1.2, 1.2), (1.0, 1.0), (0.9, 0.9), (0.55, 0.53, 0.50)),
    ("CementBags", (1.2, 1.2), (1.0, 1.0), (0.7, 0.9), (0.42, 0.45, 0.40)),
    ("RebarBundle", (3.0, 4.5), (0.35, 0.45), (0.25, 0.35), (0.40, 0.18, 0.08)),
    ("WaterBarrier", (1.5, 1.5), (0.5, 0.5), (0.8, 0.8), (0.95, 0.35, 0.02)),
    ("WhiteBarrier", (1.5, 1.5), (0.5, 0.5), (0.8, 0.8), (0.85, 0.85, 0.82)),
    ("TrafficCone", (0.35, 0.35), (0.35, 0.35), (0.5, 0.75), (1.00, 0.40, 0.00)),
    ("CableDrum", (1.0, 1.4), (0.6, 0.8), (1.0, 1.4), (0.35, 0.22, 0.12)),
    ("Skip", (3.6, 3.6), (1.8, 1.8), (1.3, 1.3), (0.95, 0.72, 0.02)),
    ("ToolChest", (0.9, 1.1), (0.6, 0.7), (1.0, 1.2), (0.70, 0.06, 0.06)),
    ("ScaffoldBoards", (3.9, 3.9), (0.6, 0.8), (0.3, 0.5), (0.80, 0.62, 0.30)),
    ("BulkBag", (0.9, 1.0), (0.9, 1.0), (0.9, 1.0), (0.90, 0.88, 0.80)),
    ("IBCTank", (1.2, 1.2), (1.0, 1.0), (1.15, 1.15), (0.78, 0.80, 0.82)),
]
FENCE_RGB = (1.0, 0.45, 0.0)  # orange barrier mesh


def _paint(grid, x0, y0, res, x, y, yaw, sx, sy, pad=0.0):
    """Mark an oriented box (plus pad) on a grid; returns False if any part falls off the grid."""
    H, W = grid.shape
    hx, hy = sx / 2 + pad, sy / 2 + pad
    r = math.hypot(hx, hy)
    i0, i1 = int((y - r - y0) / res), int((y + r - y0) / res) + 1
    j0, j1 = int((x - r - x0) / res), int((x + r - x0) / res) + 1
    if i0 < 0 or j0 < 0 or i1 >= H or j1 >= W:
        return False
    ii, jj = np.mgrid[i0:i1, j0:j1]
    X, Y = x0 + jj * res - x, y0 + ii * res - y
    c, s = math.cos(yaw), math.sin(yaw)
    m = (np.abs(c * X + s * Y) <= hx) & (np.abs(-s * X + c * Y) <= hy)
    grid[ii[m], jj[m]] |= True
    return True


def _reachable(blocked, start, goals):
    """4-connected flood fill on a coarse grid."""
    H, W = blocked.shape
    if blocked[start]:
        return False
    seen = np.zeros_like(blocked)
    seen[start] = True
    q = deque([start])
    while q:
        i, j = q.popleft()
        for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (i + a, j + b)
            if 0 <= n[0] < H and 0 <= n[1] < W and not seen[n] and not blocked[n]:
                seen[n] = True
                q.append(n)
    return all(seen[g] for g in goals)


def generate(rng, occ, x0, y0, res, route_xy, vps, n=22, near_frac=0.65, fence=False, fence_gap=1.0):
    """Return a list of dicts: name, x, y, yaw (rad), sx, sy, sz, rgb (site frame, metres)."""
    route_xy = np.asarray(route_xy, dtype=float)
    vps = np.asarray(vps, dtype=float)
    start = route_xy[0]
    c = 2  # check reachability on a 10 cm grid
    H2, W2 = occ.shape[0] // c, occ.shape[1] // c
    to2 = lambda p: (int(round((p[1] - y0) / (res * c))), int(round((p[0] - x0) / (res * c))))
    objs_grid = np.zeros_like(occ)  # clutter footprint (fine grid)

    def passable_ok(extra):
        g = occ | objs_grid | extra
        g2 = g[: H2 * c, : W2 * c].reshape(H2, c, W2, c).any(axis=(1, 3))
        k = int(math.ceil(0.33 / (res * c)))  # aligned half-width
        ii, jj = np.nonzero(g2)
        inf = g2.copy()
        for a in range(-k, k + 1):
            for b in range(-k, k + 1):
                if a * a + b * b <= k * k:
                    inf[np.clip(ii + a, 0, H2 - 1), np.clip(jj + b, 0, W2 - 1)] = True
        return _reachable(inf, to2(start), [to2(v) for v in vps])

    out = []
    if fence:
        # a fence across a straight part of the route, at 45 degrees, with a narrow opening on the route
        for _ in range(200):
            k = rng.randint(len(route_xy) // 10, len(route_xy) * 6 // 10)
            a, b = route_xy[max(k - 2, 0)], route_xy[min(k + 2, len(route_xy) - 1)]
            if np.linalg.norm(b - a) < 1e-6:
                continue
            ra = math.atan2(b[1] - a[1], b[0] - a[0])
            fa = ra + math.radians(45) * rng.choice((1, -1))
            cx, cy = route_xy[k]
            if min(np.hypot(vps[:, 0] - cx, vps[:, 1] - cy)) < 3.0 or math.hypot(cx - start[0], cy - start[1]) < 4.0:
                continue
            placed = None
            for L in (3.0, 2.5, 2.0, 1.6):  # longest panels that fit between the slab edge and columns
                panels, tmp, ok = [], np.zeros_like(occ), True
                for sgn in (1, -1):
                    d = fence_gap / 2 + L / 2
                    px, py = cx + sgn * d * math.cos(fa), cy + sgn * d * math.sin(fa)
                    ok &= _paint(tmp, x0, y0, res, px, py, fa, L, 0.08)
                    panels.append(dict(name=f"Fence_{'A' if sgn > 0 else 'B'}", x=px, y=py, yaw=fa, sx=L, sy=0.08, sz=2.0, rgb=FENCE_RGB))
                if ok and not (tmp & occ).any():
                    placed = (panels, tmp)
                    break
            if placed is None:
                continue
            panels, tmp = placed
            objs_grid |= tmp
            out += panels
            break

    tries = 0
    while len(out) < n + (2 if fence else 0) and tries < 2000:
        tries += 1
        name, sxr, syr, szr, rgb = TYPES[rng.randrange(len(TYPES))]
        sx, sy, sz = rng.uniform(*sxr), rng.uniform(*syr), rng.uniform(*szr)
        if rng.random() < near_frac:
            k = rng.randrange(len(route_xy))
            a, b = route_xy[max(k - 1, 0)], route_xy[min(k + 1, len(route_xy) - 1)]
            ra = math.atan2(b[1] - a[1], b[0] - a[0])
            off = rng.choice((1, -1)) * rng.uniform(0.0, 1.6)  # some sit right on the route
            x, y = route_xy[k][0] - off * math.sin(ra), route_xy[k][1] + off * math.cos(ra)
            yaw = ra + rng.choice((0.0, math.pi / 2)) + rng.uniform(-0.3, 0.3)
        else:
            x, y = rng.uniform(route_xy[:, 0].min() - 1, route_xy[:, 0].max() + 1), rng.uniform(route_xy[:, 1].min() - 1, route_xy[:, 1].max() + 1)
            yaw = rng.uniform(0, math.pi)
        if min(np.hypot(vps[:, 0] - x, vps[:, 1] - y)) < 1.5 + max(sx, sy) / 2 or math.hypot(x - start[0], y - start[1]) < 3.0 + max(sx, sy) / 2:
            continue
        tmp = np.zeros_like(occ)
        if not _paint(tmp, x0, y0, res, x, y, yaw, sx, sy, pad=0.3):
            continue
        if (tmp & (occ | objs_grid)).any():  # overlaps a column, the slab edge or another object (with 0.3 m gap)
            continue
        body = np.zeros_like(occ)
        _paint(body, x0, y0, res, x, y, yaw, sx, sy)
        if not passable_ok(body):
            continue
        objs_grid |= body
        out.append(dict(name=f"{name}_{len(out):02d}", x=x, y=y, yaw=yaw, sx=sx, sy=sy, sz=sz, rgb=rgb))
    return out
