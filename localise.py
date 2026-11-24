"""BIM-aided localisation and deviation detection, offline, on a logged Isaac trajectory.

The question this answers: Spot had perfect pose in the sim. On a real site it only has drifting
odometry. Can it localise against the BIM's column positions, and use the same measurements to flag
columns that weren't built where the BIM says?

Pipeline
  1. Ground truth: Spot's trajectory from an Isaac run (logs/*_traj.csv, site frame).
  2. As-built world: the BIM columns, with a few moved by a few centimetres (the deviations to find).
  3. Odometry: the true motion corrupted with scale error, heading bias and noise (it drifts).
  4. Observations: every 0.5 s, columns within range and line of sight, seen in the robot frame with
     noise (a stand-in for a lidar column detector).
  5. Localisation: observed columns, placed with the current pose estimate, are matched to BIM
     columns; RANSAC finds the rigid correction that best explains them; the pose estimate is corrected.
  6. Deviation: after correction, each column's residual (where it was seen vs where the BIM says)
     is accumulated; columns that consistently don't fit are flagged.

Run in the project venv:
  uv run python localise.py                      # one run, figures + results
  uv run python localise.py --sweep              # detection rate vs deviation size, many seeds
"""

import argparse
import csv
import json
import math
import os

import numpy as np

CROP = (-1.0, 19.0, -1.0, 27.0)
OUT = "assets/localisation"


# ---------------------------------------------------------------- data
def load_traj(path, step=0.1):
    rows = list(csv.DictReader(open(path)))
    t = np.array([float(r["t"]) for r in rows])
    xy = np.array([[float(r["x_site"]), float(r["y_site"])] for r in rows])
    yaw = np.unwrap(np.array([float(r["yaw_site"]) for r in rows]))
    keep = np.searchsorted(t, np.arange(t[0], t[-1], step))
    return t[keep], xy[keep], yaw[keep]


def load_columns(path="assets/elements.csv"):
    cols = []
    for r in csv.DictReader(open(path)):
        if r["storey"] == "L01" and r["type"] == "IfcColumn":
            cx, cy = float(r["cx"]), float(r["cy"])
            if CROP[0] <= cx <= CROP[1] and CROP[2] <= cy <= CROP[3]:
                half = max(float(r["maxx"]) - float(r["minx"]), float(r["maxy"]) - float(r["miny"])) / 2
                cols.append((r["globalId"], cx, cy, half))
    ids = [c[0] for c in cols]
    xy = np.array([[c[1], c[2]] for c in cols])
    half = np.array([c[3] for c in cols])
    return ids, xy, half


# ---------------------------------------------------------------- geometry helpers
def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def kabsch_2d(src, dst):
    """Rigid transform (R, t) minimising |R src + t - dst|^2 for 2D point sets."""
    ms, md = src.mean(0), dst.mean(0)
    H = (src - ms).T @ (dst - md)
    a = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    R = rot(a)
    return R, md - R @ ms, a


def visible(robot_xy, cols_xy, half, max_range):
    """Columns within range whose centre isn't hidden behind another column (2D line of sight)."""
    d = np.hypot(*(cols_xy - robot_xy).T)
    vis = d < max_range
    for i in np.nonzero(vis)[0]:
        a, b = robot_xy, cols_xy[i]
        ab = b - a
        L2 = ab @ ab
        for j in range(len(cols_xy)):
            if j == i or d[j] > d[i]:
                continue
            tt = np.clip((cols_xy[j] - a) @ ab / L2, 0, 1)
            if np.hypot(*(a + tt * ab - cols_xy[j])) < half[j]:
                vis[i] = False
                break
    return vis


# ---------------------------------------------------------------- one run
def run(traj_path, seed=0, n_dev=5, dev_range=(0.03, 0.08), dev_fixed=None,
        odo_scale=0.02, yaw_bias_dps=0.02, yaw_scale=0.01, odo_noise=0.003, yaw_noise_deg=0.05,
        obs_sigma=0.02, obs_range=8.0, obs_period=0.5, miss_prob=0.1,
        gate=0.6, tau=0.05, min_inliers=3, alpha=0.7, dev_thresh=0.025, min_obs=5, correct=True):
    rng = np.random.default_rng(seed)
    t, gt_xy, gt_yaw = load_traj(traj_path)
    ids, bim, half = load_columns()

    # as-built: move n_dev columns by a few cm in a random direction
    asbuilt = bim.copy()
    dev_idx = rng.choice(len(bim), size=min(n_dev, len(bim)), replace=False)
    true_dev = np.zeros_like(bim)
    for i in dev_idx:
        mag = dev_fixed if dev_fixed is not None else rng.uniform(*dev_range)
        ang = rng.uniform(0, 2 * math.pi)
        true_dev[i] = mag * np.array([math.cos(ang), math.sin(ang)])
    asbuilt += true_dev

    # odometry: integrate corrupted body-frame increments
    n = len(t)
    odo = np.zeros((n, 3))
    odo[0] = [*gt_xy[0], gt_yaw[0]]
    est = odo.copy()
    for k in range(1, n):
        dt = t[k] - t[k - 1]
        d_world = gt_xy[k] - gt_xy[k - 1]
        d_body = rot(-gt_yaw[k - 1]) @ d_world
        dyaw = wrap(gt_yaw[k] - gt_yaw[k - 1])
        m_body = d_body * (1 + odo_scale) + rng.normal(0, odo_noise, 2)
        m_yaw = dyaw * (1 + yaw_scale) + math.radians(yaw_bias_dps) * dt + rng.normal(0, math.radians(yaw_noise_deg))
        for arr in (odo, est):
            arr[k, :2] = arr[k - 1, :2] + rot(arr[k - 1, 2]) @ m_body
            arr[k, 2] = arr[k - 1, 2] + m_yaw
        # 'est' is corrected below; 'odo' is never corrected

        if not correct or k % max(1, int(round(obs_period / dt))) != 0:
            continue
        # observe as-built columns from the TRUE pose, in the robot frame, with noise
        vis = visible(gt_xy[k], asbuilt, half, obs_range) & (rng.random(len(bim)) > miss_prob)
        vi = np.nonzero(vis)[0]
        if len(vi) < min_inliers:
            continue
        obs_body = (rot(-gt_yaw[k]) @ (asbuilt[vi] - gt_xy[k]).T).T + rng.normal(0, obs_sigma, (len(vi), 2))
        # place them with the CURRENT ESTIMATE and match to the nearest BIM column (unknown identity)
        w = (rot(est[k, 2]) @ obs_body.T).T + est[k, :2]
        dmat = np.hypot(w[:, None, 0] - bim[None, :, 0], w[:, None, 1] - bim[None, :, 1])
        match = dmat.argmin(1)
        ok = dmat[np.arange(len(w)), match] < gate
        if ok.sum() < min_inliers:
            continue
        w_m, b_m, col_m = w[ok], bim[match[ok]], match[ok]
        # RANSAC over pairs of correspondences
        best_in = None
        m = len(w_m)
        for _ in range(60):
            i, j = rng.choice(m, 2, replace=False)
            if np.hypot(*(w_m[i] - w_m[j])) < 1.0:
                continue
            R, tr, _a = kabsch_2d(w_m[[i, j]], b_m[[i, j]])
            res = np.hypot(*((R @ w_m.T).T + tr - b_m).T)
            inl = res < tau
            if best_in is None or inl.sum() > best_in.sum():
                best_in = inl
        if best_in is None or best_in.sum() < min_inliers:
            continue
        R, tr, a = kabsch_2d(w_m[best_in], b_m[best_in])
        if abs(a) > math.radians(10) or np.hypot(*tr) > 1.0 + abs(a) * 30:
            continue
        # correct the estimate (partially, to smooth scan-to-scan noise)
        corr_xy = R @ est[k, :2] + tr
        est[k, :2] = (1 - alpha) * est[k, :2] + alpha * corr_xy
        est[k, 2] = est[k, 2] + alpha * a
        # residuals of every matched column under the corrected pose (deviation evidence)
        w_c = (rot(est[k, 2]) @ obs_body[ok].T).T + est[k, :2]
        for c, r in zip(col_m, w_c - b_m):
            run.residuals.setdefault(int(c), []).append(r)

    return dict(t=t, gt_xy=gt_xy, gt_yaw=gt_yaw, odo=odo, est=est, ids=ids, bim=bim,
                true_dev=true_dev, dev_idx=set(int(i) for i in dev_idx), dev_thresh=dev_thresh, min_obs=min_obs)


def evaluate(out):
    res = run.residuals
    run.residuals = {}
    gt = out["gt_xy"]
    e_odo = np.hypot(*(out["odo"][:, :2] - gt).T)
    e_est = np.hypot(*(out["est"][:, :2] - gt).T)
    h_odo = np.degrees(np.abs([wrap(a) for a in out["odo"][:, 2] - out["gt_yaw"]]))
    h_est = np.degrees(np.abs([wrap(a) for a in out["est"][:, 2] - out["gt_yaw"]]))
    dist = float(np.sum(np.hypot(*np.diff(gt, axis=0).T)))
    flagged, est_dev = set(), {}
    for c, rs in res.items():
        rs = np.array(rs)
        mean = rs.mean(0)
        est_dev[c] = (mean, len(rs))
        if len(rs) >= out["min_obs"] and np.hypot(*mean) > out["dev_thresh"]:
            flagged.add(c)
    truth = out["dev_idx"]
    tp, fp, fn = len(flagged & truth), len(flagged - truth), len(truth - flagged)
    mag_err = [abs(np.hypot(*est_dev[c][0]) - np.hypot(*out["true_dev"][c])) for c in truth if c in est_dev]
    seen = len(est_dev)
    return dict(
        distance_m=round(dist, 1),
        odo_err_final_m=round(float(e_odo[-1]), 3), odo_err_max_m=round(float(e_odo.max()), 3),
        odo_heading_err_final_deg=round(float(h_odo[-1]), 2),
        bim_err_rmse_m=round(float(np.sqrt(np.mean(e_est ** 2))), 3), bim_err_max_m=round(float(e_est.max()), 3),
        bim_heading_err_max_deg=round(float(h_est.max()), 2),
        columns_seen=seen, columns_total=len(out["bim"]),
        deviations_true=len(truth), flagged=len(flagged), tp=tp, fp=fp, fn=fn,
        precision=round(tp / max(tp + fp, 1), 2), recall=round(tp / max(tp + fn, 1), 2),
        dev_magnitude_err_mm=round(1000 * float(np.mean(mag_err)), 1) if mag_err else None,
    ), est_dev, flagged, e_odo, e_est


run.residuals = {}


# ---------------------------------------------------------------- figures
def figures(out, est_dev, flagged, e_odo, e_est, tag):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUT, exist_ok=True)
    gt, odo, est, bim = out["gt_xy"], out["odo"], out["est"], out["bim"]
    fig, ax = plt.subplots(figsize=(7, 9))
    ax.scatter(bim[:, 0], bim[:, 1], s=60, marker="s", c="#999", label="BIM columns", zorder=2)
    ax.plot(gt[:, 0], gt[:, 1], "k-", lw=1.5, label="ground truth")
    ax.plot(odo[:, 0], odo[:, 1], "-", c="#d62728", lw=1.2, label=f"odometry only (final error {e_odo[-1]:.2f} m)")
    ax.plot(est[:, 0], est[:, 1], "-", c="#2ca02c", lw=1.2, label=f"BIM-corrected (max error {e_est.max():.2f} m)")
    k = 25.0  # exaggerate deviations so they're visible
    for c in out["dev_idx"]:
        d = out["true_dev"][c]
        ax.annotate("", xy=bim[c] + k * d, xytext=bim[c], arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=2))
    for c in flagged:
        ax.scatter(*bim[c], s=260, facecolors="none", edgecolors="#ff7f0e", lw=2, zorder=3)
    ax.plot([], [], c="#1f77b4", lw=2, label=f"true deviation (x{k:.0f})")
    ax.scatter([], [], s=150, facecolors="none", edgecolors="#ff7f0e", lw=2, label="flagged as deviated")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, fontsize=8, frameon=False)
    ax.set_title("Localising against BIM columns, and flagging the ones that don't fit")
    fig.savefig(f"{OUT}/{tag}_plan.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(out["t"], e_odo, c="#d62728", label="odometry only")
    ax.plot(out["t"], e_est, c="#2ca02c", label="BIM-corrected")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("position error (m)")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title("Position error along the mission")
    fig.savefig(f"{OUT}/{tag}_error.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def sweep(traj, seeds=20):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUT, exist_ok=True)
    mags = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]
    rec, fpr, rmse = [], [], []
    for m in mags:
        tp = fp = fn = tn = 0
        rm = []
        for s in range(seeds):
            out = run(traj, seed=s, dev_fixed=m)
            met, _est, flagged, _a, _b = evaluate(out)
            tp += met["tp"]
            fp += met["fp"]
            fn += met["fn"]
            tn += met["columns_seen"] - met["tp"] - met["fp"] - met["fn"]
            rm.append(met["bim_err_rmse_m"])
        rec.append(tp / max(tp + fn, 1))
        fpr.append(fp / max(fp + tn, 1))
        rmse.append(float(np.mean(rm)))
        print(f"deviation {m*100:4.0f} cm: recall {rec[-1]:.2f}, false-positive rate {fpr[-1]:.3f}, pose RMSE {rmse[-1]*100:.1f} cm")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([m * 100 for m in mags], rec, "o-", c="#2ca02c", label="deviations caught (recall)")
    ax.plot([m * 100 for m in mags], fpr, "s--", c="#d62728", label="good columns wrongly flagged")
    ax.axvline(2.5, c="#999", ls=":", lw=1)
    ax.text(2.6, 0.5, "flag threshold 2.5 cm", fontsize=8, color="#666")
    ax.set_xlabel("true column deviation (cm)")
    ax.set_ylabel("rate")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="center right")
    ax.set_title(f"Deviation detection from a drifting robot ({seeds} seeds per size)")
    fig.savefig(f"{OUT}/detection_vs_size.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return dict(mags_cm=[m * 100 for m in mags], recall=rec, false_positive_rate=fpr, pose_rmse_m=rmse)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="logs/site_seed1_clean_traj.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    if a.sweep:
        s = sweep(a.traj)
        json.dump(s, open(f"{OUT}/sweep.json", "w"), indent=1)
    else:
        out = run(a.traj, seed=a.seed)
        met, est_dev, flagged, e_odo, e_est = evaluate(out)
        print(json.dumps(met, indent=1))
        figures(out, est_dev, flagged, e_odo, e_est, f"seed{a.seed}")
        os.makedirs(OUT, exist_ok=True)
        json.dump(met, open(f"{OUT}/seed{a.seed}_metrics.json", "w"), indent=1)
