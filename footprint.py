"""Footprint-aware collision checks and an SE(2) (x, y, heading) A* planner for Spot. numpy + stdlib only.

Spot is modelled as a rectangle (1.1 x 0.5 m body plus margin) rather than a circle, so the planner
can line the body up with a narrow gap that a safe circle would never fit through, and won't swing
its nose or tail into things when it turns.
"""

import heapq
import math

import numpy as np

HALF_L, HALF_W = 0.70, 0.37  # Spot body 1.1 x 0.5 m, plus 0.15 m margin front/back and 0.12 m each side


def rect_cells(theta, res, hl=HALF_L, hw=HALF_W):
    """Grid offsets (di, dj) covered by a rectangle centred on the origin with heading theta."""
    n = int(math.ceil(math.hypot(hl, hw) / res))
    ii, jj = np.mgrid[-n : n + 1, -n : n + 1]
    x, y = jj * res, ii * res
    c, s = math.cos(theta), math.sin(theta)
    u, v = c * x + s * y, -s * x + c * y
    m = (np.abs(u) <= hl) & (np.abs(v) <= hw)
    return ii[m], jj[m]


class Footprint:
    """Fast oriented-rectangle collision checks on the fine (5 cm) obstacle grid."""

    def __init__(self, res, bins=72):
        self.res, self.bins = res, bins
        self.cells = [rect_cells(2 * math.pi * k / bins, res) for k in range(bins)]

    def overlap(self, obs, ci, cj, theta):
        """Number of obstacle cells under the footprint (a large number if it leaves the grid)."""
        di, dj = self.cells[int(round(theta / (2 * math.pi) * self.bins)) % self.bins]
        ii, jj = ci + di, cj + dj
        H, W = obs.shape
        if ii.min() < 0 or jj.min() < 0 or ii.max() >= H or jj.max() >= W:
            return 10**6
        return int(obs[ii, jj].sum())

    def collides(self, obs, ci, cj, theta):
        di, dj = self.cells[int(round(theta / (2 * math.pi) * self.bins)) % self.bins]
        ii, jj = ci + di, cj + dj
        H, W = obs.shape
        if ii.min() < 0 or jj.min() < 0 or ii.max() >= H or jj.max() >= W:
            return True
        return bool(obs[ii, jj].any())


def plan_se2(obs, x0, y0, res, start, goal_xy, goal_tol=0.2, margin=5.0, nh=16, coarse=2, max_expand=250000):
    """A* over (x, y, heading) with Spot's rectangular footprint, in a local window.

    obs: fine bool grid (True = obstacle, uninflated). start: (x, y, theta) in site metres.
    Moves: 0.2 m forward along the heading (optionally turning one heading step), 0.2 m backward (costed
    double, so it's only used to back out of a tight spot), or turning in place. If Spot starts in contact
    with something (it was just revealed close by), moves out of the start cell are allowed.
    Returns a list of (x, y, theta) poses, or None.
    """
    H, W = obs.shape
    xs = [start[0], goal_xy[0]]
    ys = [start[1], goal_xy[1]]
    j0 = max(int((min(xs) - margin - x0) / res) // coarse * coarse, 0)
    j1 = min(int((max(xs) + margin - x0) / res) // coarse * coarse + coarse, W - W % coarse)
    i0 = max(int((min(ys) - margin - y0) / res) // coarse * coarse, 0)
    i1 = min(int((max(ys) + margin - y0) / res) // coarse * coarse + coarse, H - H % coarse)
    sub = obs[i0:i1, j0:j1]
    h2, w2 = sub.shape[0] // coarse, sub.shape[1] // coarse
    o2 = sub[: h2 * coarse, : w2 * coarse].reshape(h2, coarse, w2, coarse).any(axis=(1, 3))
    r2 = res * coarse
    bx, by = x0 + j0 * res, y0 + i0 * res  # world position of window cell (0, 0)

    # configuration space per heading: obstacles dilated by the rotated footprint
    pad = int(math.ceil(math.hypot(HALF_L, HALF_W) / r2)) + 1
    op = np.pad(o2, pad, constant_values=True)
    cs = np.zeros((nh, h2, w2), bool)
    for k in range(nh):
        di, dj = rect_cells(2 * math.pi * k / nh, r2)
        acc = np.zeros((h2, w2), bool)
        for a, b in zip(di, dj):
            acc |= op[pad + a : pad + a + h2, pad + b : pad + b + w2]
        cs[k] = acc

    # clearance cost: states within ~0.3 m of the c-space boundary cost extra, so paths keep away from
    # obstacles when there is room and only use the tight margin in genuinely narrow gaps
    near = np.zeros_like(cs)
    kc = 3
    for k in range(nh):
        cp = np.pad(cs[k], kc, constant_values=True)
        acc = np.zeros((h2, w2), bool)
        for a in range(-kc, kc + 1):
            for b in range(-kc, kc + 1):
                if a * a + b * b <= kc * kc:
                    acc |= cp[kc + a : kc + a + h2, kc + b : kc + b + w2]
        near[k] = acc & ~cs[k]

    to_cell = lambda x, y: (int(round((y - by) / r2)), int(round((x - bx) / r2)))
    si, sj = to_cell(start[0], start[1])
    sk = int(round(start[2] / (2 * math.pi) * nh)) % nh
    gi, gj = to_cell(*goal_xy)
    if not (0 <= si < h2 and 0 <= sj < w2 and 0 <= gi < h2 and 0 <= gj < w2):
        return None
    tol = max(1, int(round(goal_tol / r2)))
    steps = [(int(round(2 * math.sin(2 * math.pi * k / nh))), int(round(2 * math.cos(2 * math.pi * k / nh)))) for k in range(nh)]
    step_len = [math.hypot(a, b) * r2 for a, b in steps]

    def free(i, j, k):
        return 0 <= i < h2 and 0 <= j < w2 and not cs[k, i, j]

    # if the start pose is in collision (sensor just revealed something close), allow leaving it
    start_state = (si, sj, sk)
    hfun = lambda i, j: math.hypot(i - gi, j - gj) * r2
    q = [(hfun(si, sj), 0.0, start_state)]
    came, cost = {start_state: None}, {start_state: 0.0}
    goal_state, n_exp = None, 0
    while q:
        _, c, cur = heapq.heappop(q)
        if c > cost[cur]:
            continue
        i, j, k = cur
        if abs(i - gi) <= tol and abs(j - gj) <= tol:
            goal_state = cur
            break
        n_exp += 1
        if n_exp > max_expand:
            break
        di, dj = steps[k]
        succ = []
        at_start = cur == start_state
        for sgn, base in ((1, 1.0), (-1, 2.0)):  # forward, backward
            mi, mj = i + sgn * (di // 2), j + sgn * (dj // 2)
            for dk, mult in ((0, 1.0), (1, 1.15), (-1, 1.15)):
                if sgn < 0 and dk != 0:
                    continue
                nk = (k + dk) % nh
                ni, nj = i + sgn * di, j + sgn * dj
                if free(ni, nj, nk) and (free(mi, mj, k) or at_start):
                    succ.append(((ni, nj, nk), step_len[k] * mult * base))
        for dk in (1, -1):  # turn in place
            nk = (k + dk) % nh
            if free(i, j, nk) or at_start:
                succ.append(((i, j, nk), 0.12))
        for n, w in succ:
            nc = c + w * (2.0 if near[n[2], n[0], n[1]] else 1.0)
            if nc < cost.get(n, 1e18):
                cost[n] = nc
                came[n] = cur
                heapq.heappush(q, (nc + hfun(n[0], n[1]), nc, n))
    if goal_state is None:
        return None
    out, cur = [], goal_state
    while cur is not None:
        i, j, k = cur
        out.append((bx + j * r2, by + i * r2, 2 * math.pi * k / nh))
        cur = came[cur]
    out.reverse()
    # collapse turn-in-place runs: keep only the last heading at each position
    clean = []
    for p in out:
        if clean and abs(clean[-1][0] - p[0]) < 1e-9 and abs(clean[-1][1] - p[1]) < 1e-9:
            clean[-1] = p
        else:
            clean.append(p)
    return clean
