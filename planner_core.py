"""Grid planning helpers shared by the Isaac mission demo. numpy + stdlib only, so Isaac's Python can import it."""

import heapq
import math

import numpy as np

N8 = [(-1, -1, 1.414), (-1, 0, 1), (-1, 1, 1.414), (0, -1, 1), (0, 1, 1), (1, -1, 1.414), (1, 0, 1), (1, 1, 1.414)]


def astar(grid, s, g):
    """8-connected A* on a bool grid (True = blocked). Returns a list of cells or None."""
    H, W = grid.shape
    if grid[g]:
        return None
    h = lambda c: math.hypot(c[0] - g[0], c[1] - g[1])
    q, came, cost = [(h(s), 0.0, s)], {s: None}, {s: 0.0}
    while q:
        _, c, cur = heapq.heappop(q)
        if cur == g:
            break
        if c > cost[cur]:
            continue
        for di, dj, w in N8:
            n = (cur[0] + di, cur[1] + dj)
            if 0 <= n[0] < H and 0 <= n[1] < W and not grid[n] and c + w < cost.get(n, 1e18):
                cost[n] = c + w
                came[n] = cur
                heapq.heappush(q, (c + w + h(n), c + w, n))
    else:
        return None
    p, cur = [], g
    while cur is not None:
        p.append(cur)
        cur = came[cur]
    return p[::-1]


def nearest_free(grid, c, max_r=40):
    """The free cell nearest to c (c itself if free), searching up to max_r cells away."""
    H, W = grid.shape
    i, j = c
    if 0 <= i < H and 0 <= j < W and not grid[i, j]:
        return c
    i0, i1, j0, j1 = max(i - max_r, 0), min(i + max_r + 1, H), max(j - max_r, 0), min(j + max_r + 1, W)
    free = np.argwhere(~grid[i0:i1, j0:j1])
    if len(free) == 0:
        return None
    free += (i0, j0)
    k = int(np.argmin(np.hypot(free[:, 0] - i, free[:, 1] - j)))
    return int(free[k, 0]), int(free[k, 1])


def plan_to(tgt, known, pos, cell, standoff=1.5):
    """Plan to the target's viewpoint, falling back to the other sides of its column.

    Returns (goal_cell, path) or (None, None) if no side is reachable.
    """
    H, W = known.shape
    cx, cy = tgt["col"]
    cands = [tuple(tgt["vp"])] + [
        (cx + standoff * math.cos(math.radians(a)), cy + standoff * math.sin(math.radians(a)))
        for a in (45, 135, 225, 315, 0, 90, 180, 270)
    ]
    for v in cands:
        g = cell(v)
        if 0 <= g[0] < H and 0 <= g[1] < W and not known[g]:
            p = astar(known, pos, g)
            if p is not None:
                return g, p
    return None, None


def disk(radius_cells):
    k = radius_cells
    return [(a, b) for a in range(-k, k + 1) for b in range(-k, k + 1) if a * a + b * b <= k * k]


def mark(known, c, offsets):
    """Mark an obstacle cell plus its inflation disk. Returns True if anything changed."""
    H, W = known.shape
    changed = False
    for a, b in offsets:
        i, j = c[0] + a, c[1] + b
        if 0 <= i < H and 0 <= j < W and not known[i, j]:
            known[i, j] = True
            changed = True
    return changed


def barrier_geom(rng, route_xy, min_len=3.0, max_len=6.0):
    """A barrier dropped across the route between 20% and 80% of the way along.

    Returns (cx, cy, angle_of_long_axis, length) in site coordinates.
    """
    n = len(route_xy)
    k = rng.randint(n // 5, 4 * n // 5)
    a, b = route_xy[max(k - 1, 0)], route_xy[min(k + 1, n - 1)]
    route_ang = math.atan2(b[1] - a[1], b[0] - a[0])
    return float(route_xy[k][0]), float(route_xy[k][1]), route_ang + math.pi / 2, rng.uniform(min_len, max_len)
