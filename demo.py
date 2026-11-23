"""Site autonomy demo: Spot follows the planned mission route through the BIM scene.

Steps 3 and 4 of the plan: load site.usd, draw the planned route and viewpoints,
drive Spot along the route with pure pursuit, log tracking error.

Run from the Isaac Sim folder:
    .\\python.bat "E:\\NVIDIA Isaac Sim\\site-autonomy\\demo.py"

Needs assets/mission.json (step 1.2) and assets/site.usd.
"""

import argparse
import csv
import json
import math
import os

from isaacsim import SimulationApp

REPO = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--lookahead", type=float, default=1.0, help="pure pursuit lookahead (m)")
parser.add_argument("--vmax", type=float, default=1.0, help="max forward speed (m/s)")
parser.add_argument("--wmax", type=float, default=0.8, help="max yaw rate (rad/s)")
parser.add_argument("--slab_top", type=float, default=0.0, help="z of the slab top in site.usd (m)")
parser.add_argument("--run", type=str, default="run01", help="name for the log files")
parser.add_argument("--path", type=str, default="", help="JSON list of [x, y] site points to walk instead of the planned path")
args, _ = parser.parse_known_args()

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
from pxr import Gf, Usd, UsdGeom, UsdLux, Vt  # noqa: E402

# ---------------------------------------------------------------- mission
mission = json.load(open(os.path.join(REPO, "assets", "mission.json")))
if args.path:
    route_site = np.asarray(json.load(open(os.path.join(REPO, args.path))), dtype=float).reshape(-1, 2)
    print(f"using manual path from {args.path}")
else:
    route_site = np.asarray(mission["path"], dtype=float).reshape(-1, 2)
vps_site = np.asarray([t["vp"] for t in mission["targets"]], dtype=float)

# sanity check: the path should be in metres inside the mission zone, not grid cells
x0, x1, y0, y1 = mission["zone"]
lo, hi = route_site.min(axis=0), route_site.max(axis=0)
print(f"path: {len(route_site)} points, x {lo[0]:.2f}..{hi[0]:.2f}, y {lo[1]:.2f}..{hi[1]:.2f}, zone {mission['zone']}")
if lo[0] < x0 - 2 or hi[0] > x1 + 2 or lo[1] < y0 - 2 or hi[1] > y1 + 2:
    raise SystemExit("mission path is outside the zone: probably grid cells, not metres")

# Spot spawns at the origin facing +x. Rather than move Spot, move the site so the
# mission start is at the origin and the first leg points along +x.
start = route_site[0]
k = 1
while k < len(route_site) - 1 and np.linalg.norm(route_site[k] - start) < 0.3:
    k += 1
theta = math.atan2(route_site[k][1] - start[1], route_site[k][0] - start[0])
c, s = math.cos(-theta), math.sin(-theta)
R = np.array([[c, -s], [s, c]])


def site_to_world(p):
    return (np.asarray(p) - start) @ R.T


def world_to_site(p):
    return np.asarray(p) @ R + start


def densify(pts, step=0.1):
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.linalg.norm(b - a) / step))
        for j in range(1, n + 1):
            out.append(a + (b - a) * j / n)
    return np.asarray(out)


path = densify(site_to_world(route_site))
planned_len = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))

# ---------------------------------------------------------------- stage
set_stage_up_axis("Z")
set_stage_units(meters_per_unit=1.0)
stage = omni.usd.get_context().get_stage()

site_path = os.path.join(REPO, "assets", "site.usd").replace("\\", "/")
src = Usd.Stage.Open(site_path)
root = src.GetDefaultPrim() or next(iter(src.GetPseudoRoot().GetChildren()))
site = define_prim("/World/Site", "Xform")
site.GetReferences().AddReference(site_path, root.GetPath())
T = -(R @ start)
xf = UsdGeom.XformCommonAPI(site)
xf.SetTranslate(Gf.Vec3d(float(T[0]), float(T[1]), -args.slab_top))
xf.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(-theta)))

UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(1000.0)
UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(2500.0)
define_prim("/World/PhysicsScene", "PhysicsScene")


def draw_path(prim_path, pts, rgb, width=0.08, z=0.05):
    curve = UsdGeom.BasisCurves.Define(stage, prim_path)
    curve.CreateTypeAttr(UsdGeom.Tokens.linear)
    curve.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), z) for x, y in pts]))
    curve.CreateCurveVertexCountsAttr(Vt.IntArray([len(pts)]))
    curve.CreateWidthsAttr(Vt.FloatArray([width]))
    curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    curve.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*rgb)]))


draw_path("/World/Viz/Planned", path, (0.1, 0.9, 0.2))
for i, (x, y) in enumerate(site_to_world(vps_site)):
    sph = UsdGeom.Sphere.Define(stage, f"/World/Viz/VP_{i:02d}")
    sph.CreateRadiusAttr(0.15)
    sph.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.1, 0.4, 1.0)]))
    UsdGeom.XformCommonAPI(sph).SetTranslate(Gf.Vec3d(float(x), float(y), 0.15))

# ---------------------------------------------------------------- robot
SimulationManager.set_physics_sim_device("cuda")
spec = get_spot_spec()
spot = RobotPolicyRunner(spec, prim_path="/World/Spot")
spot.spawn()
timing = PolicyEnvConfig.from_file(spec.engines["physx"].env_config_path).timing
frame_dt = timing.render_interval * timing.physics_dt
RenderingManager.set_dt(frame_dt)
SimulationManager.set_physics_dt(spot.physics_dt)


def to_np(a):
    return a.numpy() if hasattr(a, "numpy") else np.asarray(a)


def get_pose():
    pos, quat = spot.articulation.get_world_poses()
    x, y, z = to_np(pos).reshape(-1, 3)[0]
    w, qx, qy, qz = to_np(quat).reshape(-1, 4)[0]  # Isaac uses wxyz
    yaw = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return float(x), float(y), float(z), yaw


# ---------------------------------------------------------------- pure pursuit
idx = 0


def pursuit(x, y, yaw):
    """Return ([vx, vy, wz] or None when finished, cross-track error)."""
    global idx
    win = path[idx : idx + 60]
    d = np.hypot(win[:, 0] - x, win[:, 1] - y)
    j = int(np.argmin(d))
    idx += j
    cte = float(d[j])
    goal_d = math.hypot(path[-1, 0] - x, path[-1, 1] - y)
    if idx >= len(path) - 3 and goal_d < 0.3:
        return None, cte

    rem = path[idx:]
    dd = np.hypot(rem[:, 0] - x, rem[:, 1] - y)
    ahead = np.nonzero(dd >= args.lookahead)[0]
    lx, ly = rem[ahead[0]] if len(ahead) else path[-1]
    dx, dy = lx - x, ly - y
    alpha = (math.atan2(dy, dx) - yaw + math.pi) % (2 * math.pi) - math.pi

    if abs(alpha) > 0.8:  # large heading error: creep forward and turn hard
        v = 0.2
        wz = math.copysign(args.wmax, alpha)
    else:
        v = args.vmax * max(0.3, math.cos(alpha))
        L = max(math.hypot(dx, dy), 0.3)
        wz = float(np.clip(2 * v * math.sin(alpha) / L, -args.wmax, args.wmax))
    if goal_d < 1.0:
        v = min(v, 0.4)
    return np.array([v, 0.0, wz], dtype=np.float32), cte


# ---------------------------------------------------------------- run
first_step = True
reset_needed = False
policy_failed = False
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
        carb.log_error(f"demo: policy failed: {error}")


cb_id = SimulationManager.register_callback(on_physics_step, IsaacEvents.POST_PHYSICS_STEP)
timeline = omni.timeline.get_timeline_interface()
timeline.play()
simulation_app.update()

t = 0.0
hold = 0.0
status = "running"
log = []
actual = []
t_max = planned_len / 0.3 + 30.0  # generous timeout

while simulation_app.is_running():
    simulation_app.update()
    if not SimulationManager.is_simulating():
        reset_needed = True
        continue
    if first_step:
        continue
    t += frame_dt
    x, y, z, yaw = get_pose()

    if status == "running":
        cmd, cte = pursuit(x, y, yaw)
        if cmd is None:
            status = "completed"
        elif z < 0.25 or policy_failed:
            status = "fell"
        elif t > t_max:
            status = "timeout"
        if status == "running":
            base_command[:] = cmd
        else:
            base_command[:] = 0.0
        log.append((t, x, y, yaw, cte))
        if len(log) % 10 == 0:
            actual.append((x, y))
            if len(actual) > 1:
                draw_path("/World/Viz/Actual", actual, (1.0, 0.2, 0.2), width=0.05, z=0.08)
    else:
        base_command[:] = 0.0
        hold += frame_dt
        if args.headless or hold > 3.0:
            break

# ---------------------------------------------------------------- logs
os.makedirs(os.path.join(REPO, "logs"), exist_ok=True)
traj_file = os.path.join(REPO, "logs", f"{args.run}_traj.csv")
with open(traj_file, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "x_world", "y_world", "yaw_world", "x_site", "y_site", "cte"])
    for tt, x, y, yaw, cte in log:
        xs, ys = world_to_site([x, y])
        w.writerow([f"{tt:.3f}", f"{x:.3f}", f"{y:.3f}", f"{yaw:.3f}", f"{xs:.3f}", f"{ys:.3f}", f"{cte:.3f}"])

arr = np.asarray(log) if log else np.zeros((1, 5))
travelled = float(np.sum(np.hypot(np.diff(arr[:, 1]), np.diff(arr[:, 2]))))
metrics = {
    "run": args.run,
    "status": status,
    "time_s": round(t, 1),
    "planned_m": round(planned_len, 1),
    "travelled_m": round(travelled, 1),
    "cte_mean_m": round(float(arr[:, 4].mean()), 3),
    "cte_max_m": round(float(arr[:, 4].max()), 3),
    "lookahead": args.lookahead,
    "vmax": args.vmax,
    "wmax": args.wmax,
}
print("METRICS", json.dumps(metrics))
metrics_file = os.path.join(REPO, "logs", "metrics.csv")
new = not os.path.exists(metrics_file)
with open(metrics_file, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(metrics))
    if new:
        w.writeheader()
    w.writerow(metrics)

timeline.stop()
SimulationManager.deregister_callback(cb_id)
spot.close()
simulation_app.close()
