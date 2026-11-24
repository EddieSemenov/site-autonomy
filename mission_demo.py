"""Mission demo: Spot inspects every target, stops at each viewpoint, and replans around an unmapped barrier.

Steps 5 and 6 of the plan. Planning runs leg by leg on the inflated grid. A barrier (not in the map)
is placed across the route; forward raycasts detect it, the hit cells are added to the map, and
the current leg is replanned when it becomes blocked.

Run from the Isaac Sim folder:
    .\\python.bat "E:\\NVIDIA Isaac Sim\\site-autonomy\\mission_demo.py" --seed 1
Options: --no_barrier for a clean run, --headless for batch runs.
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import time

from isaacsim import SimulationApp

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--no_barrier", action="store_true")
parser.add_argument("--lookahead", type=float, default=1.0)
parser.add_argument("--vmax", type=float, default=1.0)
parser.add_argument("--wmax", type=float, default=0.8)
parser.add_argument("--sense", type=float, default=2.5, help="raycast range (m)")
parser.add_argument("--slab_top", type=float, default=0.0)
parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
parser.add_argument("--run", type=str, default="")
args, _ = parser.parse_known_args()
run_name = args.run or (f"seed{args.seed}" + ("_clean" if args.no_barrier else ""))

simulation_app = SimulationApp(
    {"headless": args.headless, "extra_args": ["--/exts/isaacsim.core.simulation_manager/default_engine=physx"]}
)

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.utils.stage import define_prim, set_stage_units, set_stage_up_axis  # noqa: E402
from isaacsim.core.rendering_manager import RenderingManager  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents  # noqa: E402
from isaacsim.robot.policy.examples import PolicyEnvConfig, RobotPolicyRunner, get_spot_spec  # noqa: E402
from omni.physx import get_physx_scene_query_interface  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, Vt  # noqa: E402

import planner_core as pc  # noqa: E402

# ---------------------------------------------------------------- map and mission (site frame)
base = np.load(os.path.join(REPO, "assets", "occ_inflated.npy"))
x0, y0, RES = np.load(os.path.join(REPO, "assets", "grid_meta.npy"))
H, W = base.shape
mission = json.load(open(os.path.join(REPO, "assets", "mission.json")))
T = mission["targets"]
route_site = np.asarray(mission["path"], dtype=float).reshape(-1, 2)
nominal_len = float(np.sum(np.linalg.norm(np.diff(route_site, axis=0), axis=1)))
cell = lambda p: (int(round((p[1] - y0) / RES)), int(round((p[0] - x0) / RES)))
xy = lambda c: (x0 + c[1] * RES, y0 + c[0] * RES)
INFL = pc.disk(int(0.4 / RES))
known = base.copy()  # the robot's map: BIM obstacles plus whatever it has sensed

# ---------------------------------------------------------------- site -> world (start at Spot's spawn, first leg along +x)
start = route_site[0]
k = 1
while k < len(route_site) - 1 and np.linalg.norm(route_site[k] - start) < 0.3:
    k += 1
theta = math.atan2(route_site[k][1] - start[1], route_site[k][0] - start[0])
c_, s_ = math.cos(-theta), math.sin(-theta)
R = np.array([[c_, -s_], [s_, c_]])
site_to_world = lambda p: (np.asarray(p, dtype=float) - start) @ R.T
world_to_site = lambda p: np.asarray(p, dtype=float) @ R + start
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi

# ---------------------------------------------------------------- stage
set_stage_up_axis("Z")
set_stage_units(meters_per_unit=1.0)
stage = omni.usd.get_context().get_stage()
site_path = os.path.join(REPO, "assets", "site.usd").replace("\\", "/")
src = Usd.Stage.Open(site_path)
root = src.GetDefaultPrim() or next(iter(src.GetPseudoRoot().GetChildren()))
site = define_prim("/World/Site", "Xform")
site.GetReferences().AddReference(site_path, root.GetPath())
Tw = -(R @ start)
xf = UsdGeom.XformCommonAPI(site)
xf.SetTranslate(Gf.Vec3d(float(Tw[0]), float(Tw[1]), -args.slab_top))
xf.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(-theta)))
UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(1000.0)
UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(2500.0)
define_prim("/World/PhysicsScene", "PhysicsScene")


def draw_path(prim_path, pts_world, rgb, width=0.08, z=0.05):
    if len(pts_world) < 2:
        return
    curve = UsdGeom.BasisCurves.Define(stage, prim_path)
    curve.CreateTypeAttr(UsdGeom.Tokens.linear)
    curve.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), z) for x, y in pts_world]))
    curve.CreateCurveVertexCountsAttr(Vt.IntArray([len(pts_world)]))
    curve.CreateWidthsAttr(Vt.FloatArray([width]))
    curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    curve.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*rgb)]))


def draw_points(prim_path, pts_world, rgb, width=0.1, z=0.4):
    if not pts_world:
        return
    pts = UsdGeom.Points.Define(stage, prim_path)
    pts.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), z) for x, y in pts_world]))
    pts.CreateWidthsAttr(Vt.FloatArray([width] * len(pts_world)))
    pts.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*rgb)]))


def set_vp_colour(i, rgb):
    UsdGeom.Sphere(stage.GetPrimAtPath(f"/World/Viz/VP_{i:02d}")).GetDisplayColorAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*rgb)]))


GREEN, BLUE, YELLOW, ORANGE, RED, GREY = (0.1, 0.9, 0.2), (0.1, 0.4, 1.0), (1.0, 0.9, 0.1), (1.0, 0.5, 0.0), (1.0, 0.2, 0.2), (0.5, 0.5, 0.5)
draw_path("/World/Viz/Nominal", site_to_world(route_site), GREEN, width=0.05, z=0.03)
for i, t in enumerate(T):
    x, y = site_to_world(t["vp"])
    sph = UsdGeom.Sphere.Define(stage, f"/World/Viz/VP_{i:02d}")
    sph.CreateRadiusAttr(0.15)
    sph.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*BLUE)]))
    UsdGeom.XformCommonAPI(sph).SetTranslate(Gf.Vec3d(float(x), float(y), 0.15))

# ---------------------------------------------------------------- unmapped barrier
barrier = None
if not args.no_barrier:
    bx, by, bang, blen = pc.barrier_geom(random.Random(args.seed), route_site)
    wx, wy = site_to_world([bx, by])
    cube = UsdGeom.Cube.Define(stage, "/World/Barrier")
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.9, 0.45, 0.1)]))
    api = UsdGeom.XformCommonAPI(cube)
    api.SetTranslate(Gf.Vec3d(float(wx), float(wy), 0.5))
    api.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(bang - theta)))
    api.SetScale(Gf.Vec3f(float(blen), 0.3, 1.0))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    barrier = dict(x=round(bx, 2), y=round(by, 2), length=round(blen, 2))
    print(f"barrier (site frame): {barrier}")

# ---------------------------------------------------------------- robot
SimulationManager.set_physics_sim_device(args.device)
spec = get_spot_spec()
spot = RobotPolicyRunner(spec, prim_path="/World/Spot")
spot.spawn()
timing = PolicyEnvConfig.from_file(spec.engines["physx"].env_config_path).timing
frame_dt = timing.render_interval * timing.physics_dt
RenderingManager.set_dt(frame_dt)
SimulationManager.set_physics_dt(spot.physics_dt)
to_np = lambda a: a.numpy() if hasattr(a, "numpy") else np.asarray(a)


def get_pose():
    pos, quat = spot.articulation.get_world_poses()
    x, y, z = to_np(pos).reshape(-1, 3)[0]
    w, qx, qy, qz = to_np(quat).reshape(-1, 4)[0]
    return float(x), float(y), float(z), math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


# ---------------------------------------------------------------- sensing: forward raycast fan
sqi = get_physx_scene_query_interface()
RAY_ANGLES = np.radians(np.linspace(-60, 60, 13))


def is_mapped(path):
    """True if the hit prim is part of the BIM (already in the map)."""
    prim = stage.GetPrimAtPath(path)
    while prim and prim.IsValid():
        if prim.HasAttribute("ifc:globalId"):
            return True
        prim = prim.GetParent()
    return False


def sense(x, y, yaw):
    """Return world-frame hit points on unmapped obstacles."""
    hits = []
    for a in RAY_ANGLES:
        d = (math.cos(yaw + a), math.sin(yaw + a), 0.0)
        o = (x + 0.6 * d[0], y + 0.6 * d[1], 0.4)  # start ahead of Spot's body so it doesn't hit itself
        h = sqi.raycast_closest(o, d, args.sense)
        if h and h.get("hit"):
            p = str(h.get("collision", ""))
            if p.startswith("/World/Spot") or is_mapped(p):
                continue
            hits.append((float(h["position"][0]), float(h["position"][1])))
    return hits


# ---------------------------------------------------------------- pure pursuit on the current leg
leg_cells, path, idx = [], np.zeros((1, 2)), 0


def set_leg(cells, replanned):
    global leg_cells, path, idx
    leg_cells = cells
    pts = [xy(c) for c in cells[::4]]
    if tuple(cells[-1]) != tuple(cells[::4][-1]):
        pts.append(xy(cells[-1]))
    path = site_to_world(pts).reshape(-1, 2)
    idx = 0
    draw_path("/World/Viz/Current", path, ORANGE if replanned else YELLOW, width=0.07, z=0.06)


def pursuit(x, y, yaw):
    global idx
    win = path[idx : idx + 60]
    d = np.hypot(win[:, 0] - x, win[:, 1] - y)
    j = int(np.argmin(d))
    idx += j
    cte = float(d[j])
    goal_d = math.hypot(path[-1, 0] - x, path[-1, 1] - y)
    if (idx >= len(path) - 2 and goal_d < 0.3) or len(path) < 2:
        return None, cte
    rem = path[idx:]
    dd = np.hypot(rem[:, 0] - x, rem[:, 1] - y)
    ahead = np.nonzero(dd >= args.lookahead)[0]
    lx, ly = rem[ahead[0]] if len(ahead) else path[-1]
    dx, dy = lx - x, ly - y
    alpha = wrap(math.atan2(dy, dx) - yaw)
    if abs(alpha) > 0.8:
        v, wz = 0.2, math.copysign(args.wmax, alpha)
    else:
        v = args.vmax * max(0.3, math.cos(alpha))
        wz = float(np.clip(2 * v * math.sin(alpha) / max(math.hypot(dx, dy), 0.3), -args.wmax, args.wmax))
    if goal_d < 1.0:
        v = min(v, 0.4)
    return np.array([v, 0.0, wz], dtype=np.float32), cte


def leg_blocked():
    """True if any cell of the current leg ahead of Spot is now known to be blocked."""
    i0 = max(idx * 4 - 8, 0)
    return any(known[c] for c in leg_cells[i0:])


# ---------------------------------------------------------------- physics callback (as in the stock example)
first_step, reset_needed, policy_failed = True, False, False
base_command = np.zeros(3, dtype=np.float32)


def on_physics_step(step_size, context):
    global first_step, reset_needed, policy_failed
    if policy_failed:
        return
    try:
        if first_step:
            spot.restart_from_default_state(base_command)
            first_step = False
        elif reset_needed:
            reset_needed = False
            first_step = True
        else:
            spot.step(step_size, base_command)
    except Exception as error:  # noqa: BLE001
        policy_failed = True
        carb.log_error(f"mission_demo: policy failed: {error}")


cb_id = SimulationManager.register_callback(on_physics_step, IsaacEvents.POST_PHYSICS_STEP)
timeline = omni.timeline.get_timeline_interface()
timeline.play()
simulation_app.update()

# ---------------------------------------------------------------- mission state machine
mode, ti = "plan", 0
status, t, hold, wrap_up = "running", 0.0, 0.0, 0.0
leg_t, align_t = 0.0, 0.0
goal_world, goal_yaw_w, replanned = None, 0.0, False
replan_events, replan_calls, last_replan_t, plan_ms = 0, 0, -1e9, 0.0
seen_cells, seen_pts, sense_t = set(), [], 0.0
traj, targets_log, actual = [], [], []
t_max = nominal_len / 0.3 + 60.0

while simulation_app.is_running():
    simulation_app.update()
    if not SimulationManager.is_simulating():
        reset_needed = True
        continue
    if first_step:
        continue
    t += frame_dt
    x, y, z, yaw = get_pose()
    cmd, cte = np.zeros(3, dtype=np.float32), float("nan")

    if status != "running":
        base_command[:] = 0.0
        wrap_up += frame_dt
        if args.headless or wrap_up > 3.0:
            break
        continue
    if z < 0.25 or policy_failed:
        status = "fell"
    elif t > t_max:
        status = "timeout"

    # sense every 0.1 s; add unmapped hits (inflated) to the robot's map
    sense_t += frame_dt
    if status == "running" and sense_t >= 0.1:
        sense_t = 0.0
        for hx, hy in sense(x, y, yaw):
            c = cell(world_to_site([hx, hy]))
            if c not in seen_cells:
                seen_cells.add(c)
                seen_pts.append((hx, hy))
                pc.mark(known, c, INFL)
        if seen_pts:
            draw_points("/World/Viz/Seen", seen_pts, RED)

    if status != "running":
        pass
    elif mode == "plan":
        if ti >= len(T):
            status = "completed"
        else:
            p_site = world_to_site([x, y])
            s_cell = pc.nearest_free(known, cell(p_site))
            t0 = time.perf_counter()
            goal, cells = pc.plan_to(T[ti], known, s_cell, cell) if s_cell else (None, None)
            plan_ms += (time.perf_counter() - t0) * 1000
            if cells is None:
                targets_log.append(dict(i=ti, id=T[ti]["id"], reached=False, reason="unreachable", t=round(t, 1)))
                set_vp_colour(ti, GREY)
                ti += 1
            else:
                gx, gy = xy(goal)
                cx, cy = T[ti]["col"]
                goal_world = site_to_world([gx, gy])
                goal_yaw_w = wrap(math.atan2(cy - gy, cx - gx) - theta)  # face the column
                set_leg(cells, replanned)
                leg_t, mode = 0.0, ("follow" if len(cells) > 6 else "align")
                align_t = 0.0
    elif mode == "follow":
        leg_t += frame_dt
        if leg_blocked():
            replan_calls += 1
            if t - last_replan_t > 3.0:
                replan_events += 1
                print(f"[{t:6.1f}s] path blocked by unmapped obstacle, replanning (event {replan_events})")
            last_replan_t, replanned, mode = t, True, "plan"
        elif leg_t > 90.0:
            targets_log.append(dict(i=ti, id=T[ti]["id"], reached=False, reason="leg timeout", t=round(t, 1)))
            set_vp_colour(ti, GREY)
            ti, mode = ti + 1, "plan"
        else:
            out, cte = pursuit(x, y, yaw)
            if out is None:
                mode, align_t = "align", 0.0
            else:
                cmd = out
    elif mode == "align":
        align_t += frame_dt
        err = wrap(goal_yaw_w - yaw)
        cmd = np.array([0.0, 0.0, float(np.clip(1.5 * err, -args.wmax, args.wmax))], dtype=np.float32)
        if abs(err) < math.radians(8) or align_t > 10.0:
            mode, hold = "hold", 0.0
    elif mode == "hold":
        hold += frame_dt
        if hold >= 1.0:
            pos_err = float(math.hypot(goal_world[0] - x, goal_world[1] - y))
            yaw_err = float(abs(math.degrees(wrap(goal_yaw_w - yaw))))
            ok = pos_err < 0.3 and yaw_err < 15.0
            targets_log.append(dict(i=ti, id=T[ti]["id"], reached=ok, reason="" if ok else "out of tolerance",
                                    pos_err=round(pos_err, 3), yaw_err=round(yaw_err, 1), t=round(t, 1)))
            set_vp_colour(ti, GREEN if ok else RED)
            ti, mode, replanned = ti + 1, "plan", False

    base_command[:] = cmd
    traj.append((t, x, y, yaw, mode, cte))
    if len(traj) % 10 == 0:
        actual.append((x, y))
        draw_path("/World/Viz/Actual", actual, RED, width=0.04, z=0.08)

# ---------------------------------------------------------------- logs and metrics
os.makedirs(os.path.join(REPO, "logs"), exist_ok=True)
with open(os.path.join(REPO, "logs", f"{run_name}_traj.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "x_site", "y_site", "yaw_site", "mode", "cte"])
    for tt, x, y, yaw, md, cte in traj:
        xs, ys = world_to_site([x, y])
        w.writerow([f"{tt:.3f}", f"{xs:.3f}", f"{ys:.3f}", f"{wrap(yaw + theta):.3f}", md, f"{cte:.3f}"])
with open(os.path.join(REPO, "logs", f"{run_name}_targets.csv"), "w", newline="") as f:
    keys = ["i", "id", "reached", "reason", "pos_err", "yaw_err", "t"]
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in targets_log:
        w.writerow({k: r.get(k, "") for k in keys})

xy_tr = np.asarray([(r[1], r[2]) for r in traj]) if traj else np.zeros((1, 2))
ctes = np.asarray([r[5] for r in traj if not math.isnan(r[5])]) if traj else np.zeros(1)
travelled = float(np.sum(np.hypot(*np.diff(xy_tr, axis=0).T))) if len(xy_tr) > 1 else 0.0
reached = sum(r["reached"] for r in targets_log)
metrics = {
    "run": run_name, "seed": args.seed, "barrier": barrier is not None, "status": status,
    "targets": len(T), "reached": reached, "coverage_pct": round(100 * reached / len(T), 1),
    "replan_events": replan_events, "replan_calls": replan_calls, "barrier_detected": bool(seen_cells),
    "time_s": round(t, 1), "nominal_m": round(nominal_len, 1), "travelled_m": round(travelled, 1),
    "extra_m": round(travelled - nominal_len, 1),
    "cte_mean_m": round(float(ctes.mean()), 3) if len(ctes) else "", "cte_max_m": round(float(ctes.max()), 3) if len(ctes) else "",
    "plan_ms_total": round(plan_ms, 1), "lookahead": args.lookahead, "vmax": args.vmax, "wmax": args.wmax,
}
print("METRICS", json.dumps(metrics))
mfile = os.path.join(REPO, "logs", "missions.csv")
new = not os.path.exists(mfile)
with open(mfile, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(metrics))
    if new:
        w.writeheader()
    w.writerow(metrics)

timeline.stop()
SimulationManager.deregister_callback(cb_id)
spot.close()
simulation_app.close()
