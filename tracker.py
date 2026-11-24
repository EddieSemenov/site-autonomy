"""Holonomic path tracker for Spot: follows (x, y, heading) paths using forward, sideways and turn commands.

Unlike pure pursuit, the body heading is commanded separately from the direction of travel, so Spot
can line up with a gap before reaching it and correct sideways drift by strafing instead of steering.
"""

import math

import numpy as np

wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi


class Tracker:
    def __init__(self, lookahead=0.6, vmax=1.0, vy_max=0.4, wmax=0.8, head_ahead=0.4):
        self.L, self.vmax, self.vy_max, self.wmax, self.head_ahead = lookahead, vmax, vy_max, wmax, head_ahead
        self.set_path(np.zeros((1, 3)))

    def set_path(self, poses, strict=None):
        """poses: (N, 3) array of x, y, heading in the robot's world frame.

        strict: optional (N,) bool, True where the heading matters (footprint-planned detours near obstacles):
        there Spot turns to the commanded heading before moving on. Elsewhere it turns while walking.
        """
        self.p = np.asarray(poses, dtype=float).reshape(-1, 3)
        self.strict = np.zeros(len(self.p), bool) if strict is None else np.asarray(strict, bool)
        seg = np.hypot(*np.diff(self.p[:, :2], axis=0).T) if len(self.p) > 1 else np.zeros(0)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])  # arc length
        self.idx = 0

    def step(self, x, y, yaw, vcap=None, lookahead=None, hold_idx=None):
        """Returns (cmd [vx, vy, wz] or None when finished, cross-track error).

        hold_idx: path index the lookahead may not pass (the next viewpoint), so Spot reaches a viewpoint
        at the tip of a sharp corner instead of turning early and cutting inside it.
        """
        vcap = self.vmax if vcap is None else vcap
        L = self.L if lookahead is None else lookahead
        p, s = self.p, self.s
        win = p[self.idx : self.idx + 80]
        d = np.hypot(win[:, 0] - x, win[:, 1] - y)
        j = int(np.argmin(d))
        self.idx += j
        cte = float(d[j])
        end = p[-1]
        goal_d = math.hypot(end[0] - x, end[1] - y)
        if self.idx >= len(p) - 2 and goal_d < 0.25:
            return None, cte
        # lookahead point by arc length, heading target slightly ahead of the nearest pose
        s0 = s[self.idx]
        k_look = min(int(np.searchsorted(s, s0 + L)), len(p) - 1)
        if hold_idx is not None and self.idx <= hold_idx < k_look:
            k_look = hold_idx
        k_head = min(int(np.searchsorted(s, s0 + self.head_ahead)), len(p) - 1)
        lx, ly = p[k_look, 0], p[k_look, 1]
        th_d = p[k_head, 2]
        c, sn = math.cos(yaw), math.sin(yaw)
        ex = c * (lx - x) + sn * (ly - y)
        ey = -sn * (lx - x) + c * (ly - y)
        e_th = wrap(th_d - yaw)
        vx = float(np.clip(vcap * ex / max(L, 1e-3), -0.2, vcap))
        vy = float(np.clip(1.2 * ey, -self.vy_max, self.vy_max))
        wz = float(np.clip(1.8 * e_th, -self.wmax, self.wmax))
        if abs(e_th) > 0.45 and self.strict[self.idx : k_look + 1].any():  # line up with a gap before going on
            vx *= 0.15
            vy *= 0.5
        if goal_d < 1.0:
            vx = min(vx, 0.4)
        return np.array([vx, vy, wz], dtype=np.float32), cte


def tangent_headings(xy):
    xy = np.asarray(xy, dtype=float)
    if len(xy) < 2:
        return np.zeros(len(xy))
    return np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0]))


def safety_filter(cmd, pose, overlap, horizon=0.4):
    """Last-line check on a body-frame command, using the pose predicted `horizon` s ahead.

    overlap(x, y, yaw) returns how many obstacle cells the safety footprint covers there. A command is
    accepted if the predicted pose is clear, or, when Spot is already overlapping, if it doesn't make the
    overlap worse (so it can always back or turn out). Otherwise the command is scaled down, then reduced
    to a turn, then stopped. Returns (command, scale applied: 1, 0.5, 0.25, or 0 for turn-only/stop).
    """
    x, y, yaw = pose
    cur = overlap(x, y, yaw)
    ok = lambda o: o == 0 or (cur > 0 and o <= cur)
    c, s = math.cos(yaw), math.sin(yaw)
    for scale in (1.0, 0.5, 0.25):
        vx, vy, wz = cmd[0] * scale, cmd[1] * scale, cmd[2] * scale
        if ok(overlap(x + (c * vx - s * vy) * horizon, y + (s * vx + c * vy) * horizon, yaw + wz * horizon)):
            return np.array([vx, vy, wz], dtype=np.float32), scale
    if ok(overlap(x, y, yaw + cmd[2] * horizon)):
        return np.array([0.0, 0.0, cmd[2]], dtype=np.float32), 0.0
    return np.zeros(3, dtype=np.float32), 0.0


RECOVERY_MOVES = [(-0.3, 0.0, 0.0), (0.0, 0.3, 0.0), (0.0, -0.3, 0.0), (0.0, 0.0, 0.6), (0.0, 0.0, -0.6),
                  (-0.2, 0.2, 0.0), (-0.2, -0.2, 0.0), (0.2, 0.0, 0.0)]


def recovery_cmd(pose, overlap, horizon=0.6):
    """Recovery behaviour when the safety filter has held Spot: the escape move (back up, step sideways,
    turn on the spot...) that most reduces predicted overlap. Returns a body-frame command or None."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    cur = overlap(x, y, yaw)
    best, best_o = None, None
    for vx, vy, wz in RECOVERY_MOVES:  # listed in order of preference
        o = overlap(x + (c * vx - s * vy) * horizon, y + (s * vx + c * vy) * horizon, yaw + wz * horizon)
        if (o == 0 or o < cur) and (best_o is None or o < best_o):
            best, best_o = np.array([vx, vy, wz], dtype=np.float32), o
    return best
