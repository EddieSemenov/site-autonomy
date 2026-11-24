"""Site demo: Spot follows the BIM-planned route through a cluttered construction site.

- The route is planned from the BIM only (plan.py). Clutter is not in the map.
- Two layers of forward raycasts (0.15 m and 0.45 m high, 37 rays over 180 degrees, 2.5 m) sense obstacles.
- Spot is modelled as a 1.1 x 0.5 m rectangle. When the route ahead would put its body into something,
  an SE(2) A* (x, y, heading) plans a detour back onto the route. It can line the body up to pass
  through a gap narrower than a safe circle would need.
- A holonomic tracker follows position and heading (forward, sideways and turn commands).

Run from the Isaac Sim folder:
    .\\python.bat "E:\\NVIDIA Isaac Sim\\site-autonomy\\site_demo.py" --seed 1 --fence --topdown
Options: --clutter N (default 14), --fence, --no_clutter, --topdown, --hide_roof, --headless.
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
parser.add_argument("--clutter", type=int, default=22)
parser.add_argument("--no_clutter", "--no_barrier", dest="no_clutter", action="store_true")
parser.add_argument("--fence", action="store_true", help="add a fence across the route with a narrow opening")
parser.add_argument("--fence_gap", type=float, default=1.0)
parser.add_argument("--vmax", type=float, default=1.0)
parser.add_argument("--wmax", type=float, default=0.8)
parser.add_argument("--vp_lookahead", type=float, default=0.2)
parser.add_argument("--vp_speed", type=float, default=0.5)
parser.add_argument("--detour_speed", type=float, default=0.3)
parser.add_argument("--sense", type=float, default=2.5)
parser.add_argument("--horizon", type=float, default=3.0, help="react to blockages this far ahead along the route (m)")
parser.add_argument("--site", type=str, default="assets/site_crop.usd")
parser.add_argument("--topdown", action="store_true", help="top-down camera instead of the default north view")
parser.add_argument("--free_cam", action="store_true", help="keep Isaac's default camera")
parser.add_argument("--view_from", choices=["north", "east", "south", "west"], default="west", help="side of the site the start view looks from, in BIM axes (+y = BIM north); 'west' matched the user's north")
parser.add_argument("--roof", choices=["outline", "glass", "hidden", "solid"], default="outline", help="how to show the level 2 slab")
parser.add_argument("--roof_opacity", type=float, default=0.15, help="glass tint when --roof glass, 0..1")
parser.add_argument("--hide_roof", action="store_true")
parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
parser.add_argument("--run", type=str, default="")
args, _ = parser.parse_known_args()
run_name = args.run or (f"site_seed{args.seed}" + ("_clean" if args.no_clutter else "") + ("_fence" if args.fence else ""))
os.makedirs(os.path.join(REPO, "logs"), exist_ok=True)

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
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt  # noqa: E402

import clutter as cl  # noqa: E402
import footprint as fp  # noqa: E402
import tracker as tk  # noqa: E402

wrap = tk.wrap

# ---------------------------------------------------------------- map and mission (site frame)
occ = np.load(os.path.join(REPO, "assets", "occ.npy"))  # BIM obstacles + off-slab, uninflated
x0, y0, RES = np.load(os.path.join(REPO, "assets", "grid_meta.npy"))
H, W = occ.shape
mission = json.load(open(os.path.join(REPO, "assets", "mission.json")))
T = mission["targets"]
route_site = np.asarray(mission["path"], dtype=float).reshape(-1, 2)
vps_site = np.asarray([t["vp"] for t in T], dtype=float)
cell = lambda p: (int(round((p[1] - y0) / RES)), int(round((p[0] - x0) / RES)))
sensed = np.zeros_like(occ)  # what the robot has sensed (not in the BIM)
FOOT = fp.Footprint(RES)  # planner-sized: used to choose rejoin points
CHECK = fp.Footprint(RES)  # slightly smaller: 'is the route ahead blocked?' (so planned detours aren't re-flagged)
CHECK.cells = [fp.rect_cells(2 * math.pi * k_ / 72, RES, hl=fp.HALF_L - 0.06, hw=fp.HALF_W - 0.06) for k_ in range(72)]
SAFE = fp.Footprint(RES)  # bare body + 3 cm, for the last-line safety filter
SAFE.cells = [fp.rect_cells(2 * math.pi * k_ / 72, RES, hl=0.58, hw=0.28) for k_ in range(72)]


def densify(pts, step=0.1):
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.linalg.norm(b - a) / step))
        for j in range(1, n + 1):
            out.append(a + (b - a) * j / n)
    return np.asarray(out)


nominal_xy = densify(route_site)
nominal = np.c_[nominal_xy, tk.tangent_headings(nominal_xy)]
nominal_len = float(np.sum(np.hypot(*np.diff(nominal_xy, axis=0).T)))

# ---------------------------------------------------------------- site -> world (start at Spot's spawn, first leg along +x)
start = route_site[0]
k = 1
while k < len(route_site) - 1 and np.linalg.norm(route_site[k] - start) < 0.3:
    k += 1
theta = math.atan2(route_site[k][1] - start[1], route_site[k][0] - start[0])
c_, s_ = math.cos(-theta), math.sin(-theta)
R = np.array([[c_, -s_], [s_, c_]])
site_to_world = lambda p: ((np.asarray(p, dtype=float) - start) @ R.T)
world_to_site = lambda p: (np.asarray(p, dtype=float) @ R + start)


def poses_to_world(p_site):
    p = np.asarray(p_site, dtype=float).reshape(-1, 3)
    return np.c_[site_to_world(p[:, :2]).reshape(-1, 2), p[:, 2] - theta]


# ---------------------------------------------------------------- stage
set_stage_up_axis("Z")
set_stage_units(meters_per_unit=1.0)
stage = omni.usd.get_context().get_stage()
site_path = os.path.join(REPO, args.site).replace("\\", "/")
if not os.path.exists(site_path):
    site_path = os.path.join(REPO, "assets", "site.usd").replace("\\", "/")
print(f"scene: {site_path}")
src = Usd.Stage.Open(site_path)
root = src.GetDefaultPrim() or next(iter(src.GetPseudoRoot().GetChildren()))
site = define_prim("/World/Site", "Xform")
site.GetReferences().AddReference(site_path, root.GetPath())
Tw = -(R @ start)
xf = UsdGeom.XformCommonAPI(site)
xf.SetTranslate(Gf.Vec3d(float(Tw[0]), float(Tw[1]), 0.0))
xf.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(-theta)))
# roof (L02 slab): NVIDIA's OmniGlass (no refraction, faint tint) so it renders see-through in real time; or hidden
roof_prims = [p for p in stage.Traverse() if p.GetPath().pathString.startswith("/World/Site/L02/IfcSlab") and p.IsA(UsdGeom.Mesh)]
roof_mode = "hidden" if args.hide_roof else args.roof
if roof_mode in ("outline", "hidden"):
    for p in roof_prims:
        UsdGeom.Imageable(p).MakeInvisible()
if roof_mode == "outline":
    # draw the slab's boundary at roof height: reads as a roof edge, fully see-through
    for n_, p in enumerate(roof_prims):
        mesh = UsdGeom.Mesh(p)
        v = np.array(mesh.GetPointsAttr().Get())
        f = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        ztop = float(v[:, 2].max())
        edges = {}
        for tri in f:
            if np.all(np.abs(v[tri, 2] - ztop) < 1e-3):
                for a_, b_ in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                    key = (min(a_, b_), max(a_, b_))
                    edges[key] = edges.get(key, 0) + 1
        segs = [k_ for k_, cnt in edges.items() if cnt == 1]
        if segs:
            pts, counts = [], []
            for a_, b_ in segs:
                for q in (v[a_], v[b_]):
                    wx_, wy_ = site_to_world(q[:2])
                    pts.append(Gf.Vec3f(float(wx_), float(wy_), ztop))
                counts.append(2)
            curve = UsdGeom.BasisCurves.Define(stage, f"/World/Viz/RoofOutline_{n_}")
            curve.CreateTypeAttr(UsdGeom.Tokens.linear)
            curve.CreatePointsAttr(Vt.Vec3fArray(pts))
            curve.CreateCurveVertexCountsAttr(Vt.IntArray(counts))
            curve.CreateWidthsAttr(Vt.FloatArray([0.06]))
            curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            curve.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.55, 0.55, 0.55)]))
    print(f"roof: outline only ({len(roof_prims)} slab)")
elif roof_mode == "glass":
    glass = UsdShade.Material.Define(stage, "/World/Looks/RoofGlass")
    gsh = UsdShade.Shader.Define(stage, "/World/Looks/RoofGlass/Shader")
    gsh.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
    gsh.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    g = 1.0 - 0.5 * float(args.roof_opacity)
    gsh.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(g, g, g))
    gsh.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.0)
    gsh.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(True)
    gsh.CreateInput("depth", Sdf.ValueTypeNames.Float).Set(0.001)
    glass.CreateSurfaceOutput("mdl").ConnectToSource(gsh.ConnectableAPI(), "out")
    glass.CreateVolumeOutput("mdl").ConnectToSource(gsh.ConnectableAPI(), "out")
    glass.CreateDisplacementOutput("mdl").ConnectToSource(gsh.ConnectableAPI(), "out")
    for p in roof_prims:
        UsdShade.MaterialBindingAPI.Apply(p).Bind(glass, UsdShade.Tokens.strongerThanDescendants)
    print(f"roof: OmniGlass on {len(roof_prims)} prim(s)")
# softer light: dim sky dome plus a lower, warmer sun so objects cast shadows and keep their colour
dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
dome.CreateIntensityAttr(350.0)
dome.CreateColorAttr(Gf.Vec3f(0.85, 0.9, 1.0))
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(1500.0)
sun.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.86))
sun.CreateAngleAttr(1.0)
UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(55.0, 0.0, 35.0))


def preview_material(path, rgb, rough=0.8, metal=0.0):
    mat = UsdShade.Material.Define(stage, path)
    sh_ = UsdShade.Shader.Define(stage, path + "/Shader")
    sh_.CreateIdAttr("UsdPreviewSurface")
    sh_.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh_.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    sh_.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    mat.CreateSurfaceOutput().ConnectToSource(sh_.ConnectableAPI(), "surface")
    return mat


# site-coloured floor: darker, dusty concrete (overrides the material in the scene file)
floor_mat = preview_material("/World/Looks/SiteConcrete", (0.36, 0.35, 0.33), rough=0.95)
for p in stage.Traverse():
    if p.GetPath().pathString.startswith("/World/Site/L01/IfcSlab") and p.IsA(UsdGeom.Mesh):
        UsdShade.MaterialBindingAPI.Apply(p).Bind(floor_mat, UsdShade.Tokens.strongerThanDescendants)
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


def draw_points(prim_path, pts_world, rgb, width=0.08, z=0.3):
    if not pts_world:
        return
    pts = UsdGeom.Points.Define(stage, prim_path)
    pts.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), z) for x, y in pts_world]))
    pts.CreateWidthsAttr(Vt.FloatArray([width] * len(pts_world)))
    pts.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*rgb)]))


GREEN, BLUE, ORANGE, RED, MAGENTA, CYAN = (0.1, 0.9, 0.2), (0.1, 0.4, 1.0), (1.0, 0.5, 0.0), (1.0, 0.2, 0.2), (0.9, 0.1, 0.9), (0.1, 0.9, 0.9)
draw_path("/World/Viz/Nominal", site_to_world(route_site), GREEN, width=0.05, z=0.03)
for i, (vx_, vy_) in enumerate(site_to_world(vps_site)):
    sph = UsdGeom.Sphere.Define(stage, f"/World/Viz/VP_{i:02d}")
    sph.CreateRadiusAttr(0.15)
    sph.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*BLUE)]))
    UsdGeom.XformCommonAPI(sph).SetTranslate(Gf.Vec3d(float(vx_), float(vy_), 0.15))


def set_vp_colour(i, rgb):
    UsdGeom.Sphere(stage.GetPrimAtPath(f"/World/Viz/VP_{i:02d}")).GetDisplayColorAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*rgb)]))


# ---------------------------------------------------------------- clutter (unmapped)
objects = []
if not args.no_clutter:
    t0 = time.perf_counter()
    objects = cl.generate(random.Random(args.seed), occ, x0, y0, RES, route_site, vps_site, n=args.clutter, fence=args.fence, fence_gap=args.fence_gap)
    print(f"clutter: {len(objects)} objects in {time.perf_counter() - t0:.1f} s")
    UsdGeom.Xform.Define(stage, "/World/Clutter")
    for o in objects:
        cube = UsdGeom.Cube.Define(stage, f"/World/Clutter/{o['name']}")
        cube.CreateSizeAttr(1.0)
        wx, wy = site_to_world([o["x"], o["y"]])
        api = UsdGeom.XformCommonAPI(cube)
        api.SetTranslate(Gf.Vec3d(float(wx), float(wy), o["sz"] / 2))
        api.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(o["yaw"] - theta)))
        api.SetScale(Gf.Vec3f(o["sx"], o["sy"], o["sz"]))
        cube.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*o["rgb"])]))
        kind = o["name"].rsplit("_", 1)[0]
        mpath = f"/World/Looks/Clutter_{kind}"
        if not stage.GetPrimAtPath(mpath).IsValid():
            metal = 0.5 if kind in ("RebarBundle", "Skip", "ToolChest", "IBCTank") else 0.0
            preview_material(mpath, o["rgb"], rough=0.6 if metal else 0.85, metal=metal)
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath(mpath)))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    with open(os.path.join(REPO, "logs", f"{run_name}_clutter.json"), "w") as f:
        json.dump(objects, f, indent=1)

# ---------------------------------------------------------------- camera: north view (default) or top-down
lo_s, hi_s = route_site.min(axis=0), route_site.max(axis=0)
mid_s = (lo_s + hi_s) / 2
if args.topdown:
    _eye_s, _tgt_s, _eye_z = np.array([mid_s[0], mid_s[1] + 0.05]), mid_s, 38.0
else:  # from one side of the site, raised, looking across and down over the whole route
    half = (hi_s - lo_s) / 2
    side = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}[args.view_from]
    u = np.array(side, dtype=float)
    _eye_s = mid_s + u * (np.abs(u) @ half + 9.0)
    _tgt_s = mid_s - u * 1.0
    _eye_z = 16.0
VIEW_EYE = (*map(float, site_to_world(_eye_s)), _eye_z)
VIEW_TGT = (*map(float, site_to_world(_tgt_s)), 0.0)


def apply_view():
    """Point Isaac's default perspective camera at the site. Tries the Isaac helper, then sets the prim directly."""
    if args.headless or args.free_cam:
        return
    import importlib

    for mod in ("isaacsim.core.utils.viewports", "omni.isaac.core.utils.viewports"):
        try:
            importlib.import_module(mod).set_camera_view(eye=list(VIEW_EYE), target=list(VIEW_TGT), camera_prim_path="/OmniverseKit_Persp")
            return
        except Exception:  # noqa: BLE001
            pass
    prim = stage.GetPrimAtPath("/OmniverseKit_Persp")
    if prim and prim.IsValid():
        m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*VIEW_EYE), Gf.Vec3d(*VIEW_TGT), Gf.Vec3d(0, 0, 1)).GetInverse()
        xfm = UsdGeom.Xformable(prim)
        xfm.ClearXformOpOrder()
        xfm.AddTransformOp().Set(m)
    else:
        carb.log_warn("could not find the perspective camera to set the view")


apply_view()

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


# ---------------------------------------------------------------- sensing
sqi = get_physx_scene_query_interface()
RAY_ANGLES = np.radians(np.linspace(-90, 90, 37))
RAY_HEIGHTS = (0.15, 0.45)
# distance from body centre to the edge of a 1.2 x 0.6 m box around Spot, per ray angle (degrees)
RAY_START = {int(round(math.degrees(a))): min(0.6 / max(abs(math.cos(a)), 1e-6), 0.3 / max(abs(math.sin(a)), 1e-6)) + 0.02 for a in RAY_ANGLES}
_mapped_cache = {}


def is_mapped(path):
    if path in _mapped_cache:
        return _mapped_cache[path]
    prim, res = stage.GetPrimAtPath(path), False
    while prim and prim.IsValid():
        if prim.HasAttribute("ifc:globalId"):
            res = True
            break
        prim = prim.GetParent()
    _mapped_cache[path] = res
    return res


def mark_line(a, b):
    """Mark the cells between two hit points (site frame) as obstacle."""
    n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (RES * 0.5)))
    for t in np.linspace(0, 1, n + 1):
        i, j = cell((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
        if 0 <= i < H and 0 <= j < W:
            sensed[i, j] = True


def sense(x, y, yaw):
    """Raycast fan; marks unmapped hits (and the surface between neighbouring hits) in `sensed`. Returns new hit points (world)."""
    new_pts = []
    for z in RAY_HEIGHTS:
        prev = None  # (site point, prim path) of the previous ray's hit
        for a in RAY_ANGLES:
            d = (math.cos(yaw + a), math.sin(yaw + a), 0.0)
            r0 = RAY_START[int(round(math.degrees(a)))]  # start at the body edge, not inside Spot
            o = (x + r0 * d[0], y + r0 * d[1], z)
            h = sqi.raycast_closest(o, d, args.sense)
            cur = None
            if h and h.get("hit"):
                p = str(h.get("collision", ""))
                if not p.startswith("/World/Spot") and not is_mapped(p):
                    hw = (float(h["position"][0]), float(h["position"][1]))
                    hs = world_to_site(hw)
                    i, j = cell(hs)
                    if 0 <= i < H and 0 <= j < W and not sensed[i, j]:
                        sensed[i, j] = True
                        new_pts.append(hw)
                    cur = (hs, p)
                    if prev is not None and prev[1] == p and math.hypot(*(hs - prev[0])) < 0.6:
                        mark_line(prev[0], hs)
            prev = cur
    return new_pts


# ---------------------------------------------------------------- path, blockage checks and detours (site frame)
path_site = nominal.copy()
strict = np.zeros(len(path_site), bool)
trk = tk.Tracker(lookahead=0.6, vmax=args.vmax, wmax=args.wmax)


def install(p_site, strict_flags):
    global path_site, strict
    path_site, strict = np.asarray(p_site, dtype=float), np.asarray(strict_flags, bool)
    trk.set_path(poses_to_world(path_site), strict)


def pose_hits(grid, p, fprint=None):
    i, j = cell(p[:2])
    return (fprint or FOOT).collides(grid, i, j, p[2])


def blocked_ahead():
    """First index ahead whose footprint overlaps a sensed obstacle, within the horizon."""
    i0 = trk.idx + 1
    i1 = min(len(path_site), trk.idx + int(args.horizon / 0.1))
    for k_ in range(i0, i1):
        if pose_hits(sensed, path_site[k_], CHECK):
            return k_
    return None


def next_vp_index(k0):
    """Path index of the next viewpoint not yet passed (path point within 0.2 m of it), or None."""
    best = None
    for i in np.nonzero(~vp_done)[0]:
        d = np.hypot(path_site[k0:, 0] - vps_site[i, 0], path_site[k0:, 1] - vps_site[i, 1])
        k_ = int(np.argmin(d))
        if d[k_] < 0.2:
            best = k_ + k0 if best is None else min(best, k_ + k0)
    return best


def detour(b, x_site, y_site, yaw_site):
    """SE(2) plan from Spot to the first clear stretch of the path past index b."""
    full = occ | sensed
    # rejoin at least 1.5 m past the first blocked pose: the far side of what blocked us hasn't been seen yet
    r, tries = b + 15, 0
    # ...but never skip a viewpoint: if one lies before that rejoin point, go to the viewpoint instead
    kv = next_vp_index(trk.idx)
    if kv is not None and trk.idx < kv < r and not pose_hits(full, path_site[kv]):
        plan = fp.plan_se2(full, x0, y0, RES, (x_site, y_site, yaw_site), tuple(path_site[kv, :2]), goal_tol=0.1)
        if plan is not None:
            det = np.asarray(plan)
            return np.vstack([det, path_site[kv + 1 :]]), np.concatenate([np.ones(len(det), bool), strict[kv + 1 :]]), len(det)
    while r < len(path_site) - 1 and tries < 6:
        if all(not pose_hits(full, path_site[q]) for q in range(r, min(r + 10, len(path_site)))):
            tries += 1
            plan = fp.plan_se2(full, x0, y0, RES, (x_site, y_site, yaw_site), tuple(path_site[r, :2]))
            if plan is not None:
                det = np.asarray(plan)
                new = np.vstack([det, path_site[r + 1 :]])
                flags = np.concatenate([np.ones(len(det), bool), strict[r + 1 :]])
                return new, flags, len(det)
            r += 20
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
        carb.log_error(f"site_demo: policy failed: {error}")


cb_id = SimulationManager.register_callback(on_physics_step, IsaacEvents.POST_PHYSICS_STEP)
timeline = omni.timeline.get_timeline_interface()
timeline.play()
simulation_app.update()

# ---------------------------------------------------------------- run
install(nominal, np.zeros(len(nominal), bool))
vp_world = site_to_world(vps_site).reshape(-1, 2)
vp_min = np.full(len(T), np.inf)
vp_done = np.zeros(len(T), bool)
status, t, wrap_up = "running", 0.0, 0.0
detours, replan_calls, last_replan_t, plan_ms, fails = 0, 0, -1e9, 0.0, 0
seen_pts, sense_t = [], 0.0
traj, actual = [], []
t_max = nominal_len / 0.25 + 90.0
stopped, recover, rcmd, n_stop_frames, n_recover = 0.0, 0.0, None, 0, 0

while simulation_app.is_running():
    simulation_app.update()
    if not SimulationManager.is_simulating():
        if timeline.is_stopped():  # a real stop restarts Spot; a pause just waits
            reset_needed = True
        continue
    if first_step:
        continue
    if 0 < t <= 5 * frame_dt:  # the viewport can reset its camera when playback starts: set the view again
        apply_view()
    t += frame_dt
    x, y, z, yaw = get_pose()
    xs, ys = world_to_site([x, y])
    yaw_s = wrap(yaw + theta)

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

    d_vp = np.hypot(vp_world[:, 0] - x, vp_world[:, 1] - y)
    vp_min = np.minimum(vp_min, d_vp)
    for i in np.nonzero((d_vp < 0.3) & ~vp_done)[0]:
        vp_done[i] = True
        set_vp_colour(int(i), GREEN)

    sense_t += frame_dt
    if status == "running" and sense_t >= 0.1:
        sense_t = 0.0
        new_pts = sense(x, y, yaw)
        if new_pts:
            seen_pts += new_pts
            draw_points("/World/Viz/Seen", seen_pts, MAGENTA)
        b = blocked_ahead()
        forced = b is None and stopped > 1.0  # held by the safety filter (and recovery didn't free it): replan from here
        if forced:
            b = trk.idx
        if b is not None and (t - last_replan_t > 0.5 or (b - trk.idx) < 10 or forced):
            t0 = time.perf_counter()
            res = detour(b, xs, ys, yaw_s)
            plan_ms += (time.perf_counter() - t0) * 1000
            replan_calls += 1
            if res is None:
                fails += 1
                stopped = max(stopped, 0.45)  # no plan from here: let a recovery move free Spot first
                if fails > 30:
                    status = "stuck"
                    print(f"[{t:6.1f}s] no detour found, giving up")
            else:
                fails = 0
                if t - last_replan_t > 3.0:
                    detours += 1
                    print(f"[{t:6.1f}s] body would hit something {((b - trk.idx) * 0.1):.1f} m ahead: detour {detours}")
                last_replan_t = t
                new, flags, n_det = res
                install(new, flags)
                if forced:
                    stopped = 0.0
                draw_path(f"/World/Viz/Detour_{detours:02d}", site_to_world(new[: n_det + 1, :2]).reshape(-1, 2), ORANGE, width=0.07, z=0.06)

    cmd, cte = np.zeros(3, dtype=np.float32), float("nan")
    if status == "running":
        near_vp = bool(np.any((d_vp < 1.5) & ~vp_done))
        on_detour = bool(strict[trk.idx : trk.idx + 20].any())
        vcap = min(args.vp_speed if near_vp else args.vmax, args.detour_speed if on_detour else args.vmax)
        out, cte = trk.step(x, y, yaw, vcap, args.vp_lookahead if near_vp else None, next_vp_index(trk.idx) if near_vp else None)
        if out is None:
            status = "completed"
        else:
            # last-line safety filter (site frame), with a recovery move if it holds Spot for a while
            ov = lambda a_, b_, c_: SAFE.overlap(sensed, *cell((a_, b_)), c_)
            if recover > 0:
                recover -= frame_dt
                cmd_s = rcmd
                if recover <= 0:
                    stopped = 1.1  # replan straight after the escape move
            else:
                cmd_s, sc = tk.safety_filter(out, (xs, ys, yaw_s), ov)
                n_stop_frames += sc == 0.0
                stopped = stopped + frame_dt if sc == 0.0 else 0.0
                if 0.4 < stopped <= 1.0:
                    r_ = tk.recovery_cmd((xs, ys, yaw_s), ov)
                    if r_ is not None:
                        rcmd, recover, cmd_s = r_, 0.6, r_
                        n_recover += 1
                        print(f"[{t:6.1f}s] safety stop: recovery move {np.round(r_, 2).tolist()}")
            cmd = cmd_s
    base_command[:] = cmd
    traj.append((t, xs, ys, yaw_s, cte))
    if len(traj) % 10 == 0:
        actual.append((x, y))
        draw_path("/World/Viz/Actual", actual, CYAN, width=0.04, z=0.08)

# ---------------------------------------------------------------- ground-truth clearance to clutter (did the body touch anything?)
gt = np.zeros_like(occ)
for o in objects:
    cl._paint(gt, x0, y0, RES, o["x"], o["y"], o["yaw"], o["sx"], o["sy"])
body = fp.Footprint(RES)
body.cells = [fp.rect_cells(2 * math.pi * k_ / 72, RES, hl=0.55, hw=0.25) for k_ in range(72)]  # bare body, no margin
contacts = sum(body.collides(gt, *cell((r_[1], r_[2])), r_[3]) for r_ in traj[::5])

# ---------------------------------------------------------------- logs and metrics
os.makedirs(os.path.join(REPO, "logs"), exist_ok=True)
with open(os.path.join(REPO, "logs", f"{run_name}_traj.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "x_site", "y_site", "yaw_site", "cte"])
    for r_ in traj:
        w.writerow([f"{r_[0]:.3f}", f"{r_[1]:.3f}", f"{r_[2]:.3f}", f"{r_[3]:.3f}", f"{r_[4]:.3f}"])
with open(os.path.join(REPO, "logs", f"{run_name}_targets.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["i", "id", "passed", "closest_m"])
    for i, tt in enumerate(T):
        w.writerow([i, tt["id"], bool(vp_done[i]), round(float(vp_min[i]), 3)])

xy_tr = np.asarray([(r_[1], r_[2]) for r_ in traj]) if traj else np.zeros((1, 2))
ctes = np.asarray([r_[4] for r_ in traj if not math.isnan(r_[4])])
travelled = float(np.sum(np.hypot(*np.diff(xy_tr, axis=0).T))) if len(xy_tr) > 1 else 0.0
metrics = {
    "run": run_name, "seed": args.seed, "objects": len(objects), "fence": args.fence, "status": status,
    "targets": len(T), "passed": int(vp_done.sum()), "coverage_pct": round(100 * vp_done.mean(), 1),
    "detours": detours, "replan_calls": replan_calls, "body_contacts": int(contacts),
    "time_s": round(t, 1), "nominal_m": round(nominal_len, 1), "travelled_m": round(travelled, 1),
    "extra_m": round(travelled - nominal_len, 1),
    "cte_mean_m": round(float(ctes.mean()), 3) if len(ctes) else "", "cte_max_m": round(float(ctes.max()), 3) if len(ctes) else "",
    "plan_ms_total": round(plan_ms, 1), "safety_stop_s": round(n_stop_frames * frame_dt, 1), "recoveries": n_recover,
}
print("METRICS", json.dumps(metrics))
mfile = os.path.join(REPO, "logs", "site_runs.csv")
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
