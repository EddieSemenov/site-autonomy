"""Pose-graph back end for BIM-aided localisation: SLAM with a BIM prior.

Graph-based SLAM (Grisetti et al., 2010) puts every pose in a graph and every measurement on an edge,
then solves the whole graph at once so errors spread across all poses. Here the construction twist:

  nodes   robot poses at each keyframe (x, y, heading) AND the as-built position of every column seen
  edges   odometry between consecutive poses
          column sightings (pose -> column), from the same noisy detector as localise.py
          a BIM prior on each column (it should be where the design says), with a robust loss

The robust loss is the point. A column that was built in the wrong place produces sightings that
consistently disagree with its BIM prior; instead of dragging the robot's pose (what the scan-by-scan
filter in localise.py does), the prior "breaks" and the column's estimate moves to where it was built.
The deviation is then read straight off the graph: estimated column position minus BIM position.

No loop closures are needed: the BIM priors are absolute anchors, which is the advantage a building
model gives over SLAM in an unknown place.

Run:  uv run python graph_slam.py            # one run + figure
      uv run python graph_slam.py --sweep    # filter vs graph, detection vs deviation size
"""

import argparse
import json
import math
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from localise import OUT, kabsch_2d, load_columns, load_traj, rot, visible, wrap

SIG_OBS = 0.02      # detector noise (m), as simulated
SIG_PRIOR = 0.01    # how firmly we believe the BIM before seeing the column (m)
SIG_START = 0.01    # start pose is known (docked / surveyed start point)


def simulate(traj, seed=0, n_dev=5, dev_range=(0.03, 0.08), dev_fixed=None, odo_scale=0.02, yaw_bias_dps=0.02,
             yaw_scale=0.01, odo_noise=0.003, yaw_noise_deg=0.05, obs_range=8.0, obs_period=0.5, miss_prob=0.1,
             gate=0.6, tau=0.05, alpha=0.7):
    """Same world, odometry and detector as localise.py. Runs the scan-by-scan filter as the front end
    (it also does data association) and records keyframes for the graph."""
    rng = np.random.default_rng(seed)
    t, gt_xy, gt_yaw = load_traj(traj)
    ids, bim, half = load_columns()
    asbuilt = bim.copy()
    dev_idx = rng.choice(len(bim), size=min(n_dev, len(bim)), replace=False)
    true_dev = np.zeros_like(bim)
    for i in dev_idx:
        mag = dev_fixed if dev_fixed is not None else rng.uniform(*dev_range)
        a = rng.uniform(0, 2 * math.pi)
        true_dev[i] = mag * np.array([math.cos(a), math.sin(a)])
    asbuilt += true_dev

    n = len(t)
    odo = np.zeros((n, 3))
    odo[0] = [*gt_xy[0], gt_yaw[0]]
    est = odo.copy()
    keyframes = [dict(k=0, obs=[])]
    filt_res = {}
    for k in range(1, n):
        dt = t[k] - t[k - 1]
        d_body = rot(-gt_yaw[k - 1]) @ (gt_xy[k] - gt_xy[k - 1])
        dyaw = wrap(gt_yaw[k] - gt_yaw[k - 1])
        m_body = d_body * (1 + odo_scale) + rng.normal(0, odo_noise, 2)
        m_yaw = dyaw * (1 + yaw_scale) + math.radians(yaw_bias_dps) * dt + rng.normal(0, math.radians(yaw_noise_deg))
        for arr in (odo, est):
            arr[k, :2] = arr[k - 1, :2] + rot(arr[k - 1, 2]) @ m_body
            arr[k, 2] = arr[k - 1, 2] + m_yaw
        if k % max(1, int(round(obs_period / dt))) != 0:
            continue
        kf = dict(k=k, obs=[])
        keyframes.append(kf)
        vis = visible(gt_xy[k], asbuilt, half, obs_range) & (rng.random(len(bim)) > miss_prob)
        vi = np.nonzero(vis)[0]
        if len(vi) < 3:
            continue
        obs_body = (rot(-gt_yaw[k]) @ (asbuilt[vi] - gt_xy[k]).T).T + rng.normal(0, SIG_OBS, (len(vi), 2))
        w = (rot(est[k, 2]) @ obs_body.T).T + est[k, :2]
        dmat = np.hypot(w[:, None, 0] - bim[None, :, 0], w[:, None, 1] - bim[None, :, 1])
        match = dmat.argmin(1)
        ok = dmat[np.arange(len(w)), match] < gate
        for z, c in zip(obs_body[ok], match[ok]):
            kf["obs"].append((int(c), z))  # association from the front end
        if ok.sum() < 3:
            continue
        w_m, b_m, col_m = w[ok], bim[match[ok]], match[ok]
        best = None
        for _ in range(60):
            i, j = rng.choice(len(w_m), 2, replace=False)
            if np.hypot(*(w_m[i] - w_m[j])) < 1.0:
                continue
            R, tr, _ = kabsch_2d(w_m[[i, j]], b_m[[i, j]])
            inl = np.hypot(*((R @ w_m.T).T + tr - b_m).T) < tau
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < 3:
            continue
        R, tr, a = kabsch_2d(w_m[best], b_m[best])
        if abs(a) > math.radians(10):
            continue
        est[k, :2] = (1 - alpha) * est[k, :2] + alpha * (R @ est[k, :2] + tr)
        est[k, 2] += alpha * a
        w_c = (rot(est[k, 2]) @ obs_body[ok].T).T + est[k, :2]
        for c, r in zip(col_m, w_c - b_m):
            filt_res.setdefault(int(c), []).append(r)
    return dict(t=t, gt_xy=gt_xy, gt_yaw=gt_yaw, odo=odo, est=est, bim=bim, true_dev=true_dev,
                dev_idx=set(int(i) for i in dev_idx), keyframes=keyframes, filt_res=filt_res)


def solve_graph(sim):
    """Build and solve the pose graph (poses + column positions) with a robust loss."""
    kfs, odo, bim = sim["keyframes"], sim["odo"], sim["bim"]
    J = len(kfs)
    cols = sorted({c for kf in kfs for c, _ in kf["obs"]})
    cidx = {c: i for i, c in enumerate(cols)}
    M = len(cols)
    n_obs = sum(len(kf["obs"]) for kf in kfs)
    # odometry edges from the (uncorrected) odometry between keyframes
    odo_edges = []
    for a in range(J - 1):
        pa, pb = odo[kfs[a]["k"]], odo[kfs[a + 1]["k"]]
        dp = rot(-pa[2]) @ (pb[:2] - pa[:2])
        dth = wrap(pb[2] - pa[2])
        dist = float(np.hypot(*dp))
        dtime = (sim["t"][kfs[a + 1]["k"]] - sim["t"][kfs[a]["k"]])
        s_xy = 0.03 * dist + 0.005                                       # ~3% of distance
        s_th = 0.02 * abs(dth) + math.radians(0.03) * dtime + 1e-3       # scale + bias + noise
        odo_edges.append((a, dp, dth, s_xy, s_th))
    obs_edges = [(j, cidx[c], z) for j, kf in enumerate(kfs) for c, z in kf["obs"]]

    def unpack(v):
        return v[:3 * J].reshape(J, 3), v[3 * J:].reshape(M, 2)

    def residuals(v):
        P, C = unpack(v)
        r = [(P[0] - odo[0]) / SIG_START]
        for a, dp, dth, s_xy, s_th in odo_edges:
            pred = rot(-P[a, 2]) @ (P[a + 1, :2] - P[a, :2])
            r.append(np.r_[(pred - dp) / s_xy, wrap(P[a + 1, 2] - P[a, 2] - dth) / s_th])
        for j, i, z in obs_edges:
            r.append((rot(-P[j, 2]) @ (C[i] - P[j, :2]) - z) / SIG_OBS)
        r.append(((C - bim[cols]) / SIG_PRIOR).ravel())
        return np.concatenate(r)

    n_res = 3 + 3 * len(odo_edges) + 2 * n_obs + 2 * M
    S = lil_matrix((n_res, 3 * J + 2 * M), dtype=int)
    row = 0
    S[0:3, 0:3] = 1
    row = 3
    for a, *_ in odo_edges:
        S[row:row + 3, 3 * a:3 * a + 6] = 1
        row += 3
    for j, i, _ in obs_edges:
        S[row:row + 2, 3 * j:3 * j + 3] = 1
        S[row:row + 2, 3 * J + 2 * i:3 * J + 2 * i + 2] = 1
        row += 2
    for i in range(M):
        S[row + 2 * i:row + 2 * i + 2, 3 * J + 2 * i:3 * J + 2 * i + 2] = 1

    x0 = np.r_[np.array([sim["est"][kf["k"]] for kf in kfs]).ravel(), bim[cols].ravel()]
    sol = least_squares(residuals, x0, jac_sparsity=S, loss="cauchy", f_scale=2.0, method="trf", x_scale="jac", max_nfev=100)
    P, C = unpack(sol.x)
    nobs = {i: 0 for i in range(M)}
    for _, i, _ in obs_edges:
        nobs[i] += 1
    return dict(P=P, cols=cols, C=C, nobs=nobs, nfev=sol.nfev, cost=float(sol.cost))


def evaluate(sim, g, thresh=0.025, min_obs=5):
    kfk = [kf["k"] for kf in sim["keyframes"]]
    gt = sim["gt_xy"][kfk]
    e_filter = np.hypot(*(sim["est"][kfk, :2] - gt).T)
    e_graph = np.hypot(*(g["P"][:, :2] - gt).T)
    truth = sim["dev_idx"]

    def score(flagged, mags):
        tp, fp, fn = len(flagged & truth), len(flagged - truth), len(truth - flagged)
        err = [abs(mags[c] - np.hypot(*sim["true_dev"][c])) for c in truth if c in mags]
        return dict(tp=tp, fp=fp, fn=fn, mag_err_mm=round(1000 * float(np.mean(err)), 1) if err else None)

    fmags = {c: float(np.hypot(*np.mean(r, 0))) for c, r in sim["filt_res"].items() if len(r) >= min_obs}
    gmags = {c: float(np.hypot(*(g["C"][i] - sim["bim"][c]))) for i, c in enumerate(g["cols"]) if g["nobs"][i] >= min_obs}
    return dict(
        filter_rmse_m=round(float(np.sqrt(np.mean(e_filter ** 2))), 4),
        graph_rmse_m=round(float(np.sqrt(np.mean(e_graph ** 2))), 4),
        filter_max_m=round(float(e_filter.max()), 3), graph_max_m=round(float(e_graph.max()), 3),
        filter=score({c for c, m in fmags.items() if m > thresh}, fmags),
        graph=score({c for c, m in gmags.items() if m > thresh}, gmags),
        seen=len(gmags), solver_evals=g["nfev"],
    )


def figure(sim, g, tag):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUT, exist_ok=True)
    kfk = [kf["k"] for kf in sim["keyframes"]]
    gt = sim["gt_xy"][kfk]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    t = sim["t"][kfk]
    ax[0].plot(t, np.hypot(*(sim["odo"][kfk, :2] - gt).T), c="#d62728", label="odometry only")
    ax[0].plot(t, np.hypot(*(sim["est"][kfk, :2] - gt).T), c="#ff7f0e", label="scan-by-scan BIM filter")
    ax[0].plot(t, np.hypot(*(g["P"][:, :2] - gt).T), c="#2ca02c", label="pose graph with BIM prior")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("time (s)")
    ax[0].set_ylabel("position error (m, log)")
    ax[0].grid(alpha=0.3, which="both")
    ax[0].legend()
    ax[0].set_title("Localisation error")
    true = np.array([np.hypot(*sim["true_dev"][c]) * 100 for c in g["cols"]])
    graph = np.array([np.hypot(*(g["C"][i] - sim["bim"][c])) * 100 for i, c in enumerate(g["cols"])])
    filt = np.array([np.hypot(*np.mean(sim["filt_res"][c], 0)) * 100 if c in sim["filt_res"] else np.nan for c in g["cols"]])
    ax[1].plot([0, 9], [0, 9], "k:", lw=1)
    ax[1].scatter(true, filt, c="#ff7f0e", label="filter residual")
    ax[1].scatter(true, graph, c="#2ca02c", label="graph estimate")
    ax[1].axhline(2.5, c="#999", ls="--", lw=1)
    ax[1].set_xlabel("true column deviation (cm)")
    ax[1].set_ylabel("estimated deviation (cm)")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    ax[1].set_title("Per-column deviation: estimated vs true")
    fig.savefig(f"{OUT}/{tag}_graph.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="logs/site_seed1_clean_traj.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    if not a.sweep:
        sim = simulate(a.traj, seed=a.seed)
        g = solve_graph(sim)
        m = evaluate(sim, g)
        print(json.dumps(m, indent=1))
        figure(sim, g, f"seed{a.seed}")
    else:
        rows = []
        for mag in (0.02, 0.03, 0.04, 0.05):
            agg = {"filter": [0, 0, 0], "graph": [0, 0, 0]}
            rm = {"filter": [], "graph": []}
            for s in range(a.seeds):
                sim = simulate(a.traj, seed=s, dev_fixed=mag)
                m = evaluate(sim, solve_graph(sim))
                for k in ("filter", "graph"):
                    agg[k][0] += m[k]["tp"]
                    agg[k][1] += m[k]["fp"]
                    agg[k][2] += m[k]["fn"]
                    rm[k].append(m[f"{k}_rmse_m"])
            row = dict(dev_cm=mag * 100)
            for k in ("filter", "graph"):
                tp, fp, fn = agg[k]
                row[f"{k}_recall"] = round(tp / max(tp + fn, 1), 2)
                row[f"{k}_false_alarms"] = fp
                row[f"{k}_rmse_cm"] = round(100 * float(np.mean(rm[k])), 2)
            rows.append(row)
            print(row)
        os.makedirs(OUT, exist_ok=True)
        json.dump(rows, open(f"{OUT}/graph_vs_filter.json", "w"), indent=1)
