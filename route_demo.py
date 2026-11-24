"""Route demo: Spot follows the planned route without stopping and detours around unmapped obstacles.

A barrier (not in the map) is placed across the route. Forward raycasts detect it and the hits are
added to the robot's map. When the route a few metres ahead becomes blocked, Spot plans a detour
with A* from where it is to the first clear point of the route past the obstacle, then carries on.
Viewpoints count as passed if Spot comes within 0.3 m of them.

Run from the Isaac Sim folder:
    .\\python.bat "E:\\NVIDIA Isaac Sim\\site-autonomy\\route_demo.py" --seed 1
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
parser.add_argument("--vp_lookahead", type=float, default=0.4, help="lookahead near a viewpoint (m)")
parser.add_argument("--vp_speed", type=float, default=0.3, help="speed cap near a viewpoint (m/s)")
parser.add_argument("--horizon", type=float, default=4.0, help="react to blockages this far ahead along the route (m)")
parser.add_argument("--site", type=str, default="assets/site_crop.usd", help="scene USD (relative to the repo)")
parser.add_argument("--topdown", action="store_true", help="view from a top-down camera")
parser.add_argument("--hide_roof", action="store_true", help="hide the L02 slab instead of showing it see-through")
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
site_path = os.path.join(REPO, args.site).replace("\\", "/")
if not os.path.exists(site_path):
    site_path = os.path.join(REPO, "assets", "site.usd").replace("\\", "/")
print(f"scene: {site_path}")
# let see-through materials (the roof) render as translucent rather than cut out
carb.settings.get_settings().set_bool("/rtx/raytracing/fractionalCutoutOpacity", True)
carb.settings.get_settings().set_bool("/rtx/translucency/enabled", True)
src = Usd.Stage.Open(site_path)
root = src.GetDefaultPrim() or next(iter(src.GetPseudoRoot().GetChildren()))
site = define_prim("/World/Site", "Xform")
site.GetReferences().AddReference(site_path, root.GetPath())
Tw = -(R @ start)
xf = UsdGeom.XformCommonAPI(site)
xf.SetTranslate(Gf.Vec3d(float(Tw[0]), float(Tw[1]), -args.slab_top))
xf.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(-theta)))
if args.hide_roof:
    for p in stage.Traverse():
        if p.GetPath().pathString.startswith("/World/Site/L02/IfcSlab"):
            UsdGeom.Imageable(p).MakeInvisible()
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

# ---------------------------------------------------------------- top-down camera (long side of the site across the screen)
if args.topdown and not args.headless:
    cam = UsdGeom.Camera.Define(stage, "/World/TopCam")
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 1000.0))
    ccx, ccy = site_to_world(route_site).mean(axis=0)
    capi = UsdGeom.XformCommonAPI(cam)
    capi.SetTranslate(Gf.Vec3d(float(ccx), float(ccy), 36.0))
    capi.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(-theta) + 90.0))
    try:
        from omni.kit.viewport.utility import get_active_viewport

        get_active_viewport().camera_path = "/World/TopCam"
    except Exception as e:  # noqa: BLE001
        carb.log_warn(f"could not switch to the top-down camera: {e}")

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


# ---------------------------------------------------------------- route following
# ---------------------------------------------------------------- route following with detours
STEP = 0.1  # path point spacing (m)


def densify(pts, step=STEP):
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.linalg.norm(b - a) / step))
        for j in range(1, n + 1):
            out.append(a + (b - a) * j / n)
    return np.asarray(out)


path_site, path, path_ci, path_cj, idx = None, None, None, None, 0


def set_path(p_site):
    """Install a new path (site frame) for pure pursuit and blockage checks."""
    global path_site, path, path_ci, path_cj, idx
    path_site = np.asarray(p_site, dtype=float)
    path = site_to_world(path_site).reshape(-1, 2)
    path_ci = np.clip(np.round((path_site[:, 1] - y0) / RES).astype(int), 0, H - 1)
    path_cj = np.clip(np.round((path_site[:, 0] - x0) / RES).astype(int), 0, W - 1)
    idx = 0


def pursuit(x, y, yaw, near_vp=False):
    """Pure pursuit; near a viewpoint use a short lookahead and low speed so corners aren't cut."""
    global idx
    L = args.vp_lookahead if near_vp else args.lookahead
    win = path[idx : idx + 60]
    d = np.hypot(win[:, 0] - x, win[:, 1] - y)
    j = int(np.argmin(d))
    idx += j
    cte = float(d[j])
    goal_d = math.hypot(path[-1, 0] - x, path[-1, 1] - y)
    if idx >= len(path) - 2 and goal_d < 0.3:
        return None, cte
    rem = path[idx:]
    dd = np.hypot(rem[:, 0] - x, rem[:, 1] - y)
    ahead = np.nonzero(dd >= L)[0]
    lx, ly = rem[ahead[0]] if len(ahead) else path[-1]
    dx, dy = lx - x, ly - y
    alpha = wrap(math.atan2(dy, dx) - yaw)
    vcap = args.vp_speed if near_vp else args.vmax
    if abs(alpha) > 0.8:
        v, wz = min(0.2, vcap), math.copysign(args.wmax, alpha)
    else:
        v = vcap * max(0.3, math.cos(alpha))
        wz = float(np.clip(2 * v * math.sin(alpha) / max(math.hypot(dx, dy), 0.2), -args.wmax, args.wmax))
    if goal_d < 1.0:
        v = min(v, 0.4)
    return np.array([v, 0.0, wz], dtype=np.float32), cte


def blocked_ahead():
    """Index of the first blocked path point within the horizon, or None."""
    n_ahead = int(args.horizon / STEP)
    seg = known[path_ci[idx : idx + n_ahead], path_cj[idx : idx + n_ahead]]
    hit = np.nonzero(seg)[0]
    return idx + int(hit[0]) if len(hit) else None


def detour(b, x, y):
    """A* from Spot to the first clear point of the path past index b.

    Returns (new site-frame path, number of detour points at its start), or None.
    """
    free = ~known[path_ci, path_cj]
    s = pc.nearest_free(known, cell(world_to_site([x, y])))
    if s is None:
        return None
    tries = 0
    r = b + 1
    while r < len(path_site) and tries < 8:
        if free[r : r + 6].all():
            tries += 1
            p = pc.astar(known, s, (int(path_ci[r]), int(path_cj[r])))
            if p is not None:
                pts = np.asarray([xy(c) for c in p[::2]])
                return np.vstack([pts, path_site[r + 1 :]]), len(pts)
            r += 20  # unreachable from here; try a rejoin point 2 m further on
        else:
            r += 1
    return None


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
        carb.log_error(f"route_demo: policy failed: {error}")


cb_id = SimulationManager.register_callback(on_physics_step, IsaacEvents.POST_PHYSICS_STEP)
timeline = omni.timeline.get_timeline_interface()
timeline.play()
simulation_app.update()

# ---------------------------------------------------------------- run
set_path(densify(route_site))
vp_world = site_to_world([tt["vp"] for tt in T]).reshape(-1, 2)
vp_min = np.full(len(T), np.inf)
vp_done = np.zeros(len(T), bool)
status, t, wrap_up = "running", 0.0, 0.0
detours, replan_calls, last_replan_t, plan_ms = 0, 0, -1e9, 0.0
seen_cells, seen_pts, sense_t = set(), [], 0.0
traj, actual = [], []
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

    # viewpoints passed
    d_vp = np.hypot(vp_world[:, 0] - x, vp_world[:, 1] - y)
    vp_min = np.minimum(vp_min, d_vp)
    for i in np.nonzero((d_vp < 0.3) & ~vp_done)[0]:
        vp_done[i] = True
        set_vp_colour(int(i), GREEN)

    # sense every 0.1 s, add unmapped hits to the map, detour if the route ahead is blocked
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
        b = blocked_ahead()
        if b is not None:
            t0 = time.perf_counter()
            res = detour(b, x, y)
            plan_ms += (time.perf_counter() - t0) * 1000
            replan_calls += 1
            if res is None:
                status = "stuck"
                print(f"[{t:6.1f}s] route blocked and no detour found")
            else:
                if t - last_replan_t > 3.0:
                    detours += 1
                    print(f"[{t:6.1f}s] route blocked {((b - idx) * STEP):.1f} m ahead, detour {detours}")
                last_replan_t = t
                new, n_det = res
                set_path(new)
                draw_path(f"/World/Viz/Detour_{detours:02d}", site_to_world(new[: n_det + 1]).reshape(-1, 2), ORANGE, width=0.07, z=0.06)

    cmd, cte = np.zeros(3, dtype=np.float32), float("nan")
    if status == "running":
        near_vp = bool(np.any((d_vp < 1.5) & ~vp_done))
        out, cte = pursuit(x, y, yaw, near_vp)
        if out is None:
            status = "completed"
        else:
            cmd = out
    base_command[:] = cmd
    traj.append((t, x, y, yaw, cte))
    if len(traj) % 10 == 0:
        actual.append((x, y))
        draw_path("/World/Viz/Actual", actual, RED, width=0.04, z=0.08)

# ---------------------------------------------------------------- logs and metrics
os.makedirs(os.path.join(REPO, "logs"), exist_ok=True)
with open(os.path.join(REPO, "logs", f"{run_name}_traj.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "x_site", "y_site", "yaw_site", "cte"])
    for tt, x, y, yaw, cte in traj:
        xs, ys = world_to_site([x, y])
        w.writerow([f"{tt:.3f}", f"{xs:.3f}", f"{ys:.3f}", f"{wrap(yaw + theta):.3f}", f"{cte:.3f}"])
with open(os.path.join(REPO, "logs", f"{run_name}_targets.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["i", "id", "passed", "closest_m"])
    for i, tt in enumerate(T):
        w.writerow([i, tt["id"], bool(vp_done[i]), round(float(vp_min[i]), 3)])

xy_tr = np.asarray([(r[1], r[2]) for r in traj]) if traj else np.zeros((1, 2))
ctes = np.asarray([r[4] for r in traj if not math.isnan(r[4])])
travelled = float(np.sum(np.hypot(*np.diff(xy_tr, axis=0).T))) if len(xy_tr) > 1 else 0.0
metrics = {
    "run": run_name, "seed": args.seed, "barrier": barrier is not None, "status": status,
    "targets": len(T), "passed": int(vp_done.sum()), "coverage_pct": round(100 * vp_done.mean(), 1),
    "detours": detours, "replan_calls": replan_calls, "barrier_detected": bool(seen_cells),
    "time_s": round(t, 1), "nominal_m": round(nominal_len, 1), "travelled_m": round(travelled, 1),
    "extra_m": round(travelled - nominal_len, 1),
    "cte_mean_m": round(float(ctes.mean()), 3) if len(ctes) else "", "cte_max_m": round(float(ctes.max()), 3) if len(ctes) else "",
    "plan_ms_total": round(plan_ms, 1), "lookahead": args.lookahead, "vp_lookahead": args.vp_lookahead, "vp_speed": args.vp_speed, "vmax": args.vmax, "wmax": args.wmax,
}
print("METRICS", json.dumps(metrics))
mfile = os.path.join(REPO, "logs", "routes_v2.csv")
new_file = not os.path.exists(mfile)
with open(mfile, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(metrics))
    if new_file:
        w.writeheader()
    w.writerow(metrics)

timeline.stop()
SimulationManager.deregister_callback(cb_id)
spot.close()
simulation_app.close()
