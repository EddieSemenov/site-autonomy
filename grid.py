import csv, numpy as np, matplotlib.pyplot as plt
from pxr import Usd, UsdGeom
RES, INFLATE = 0.05, 0.40   # 5 cm cells, ~Spot half-width clearance
CROP = (-1.0, 19.0, -1.0, 27.0)   # cropped scene extent (keep in sync with crop_site.py); None = whole floor
rows = list(csv.DictReader(open("assets/elements.csv")))
slab = next(r for r in rows if r["storey"] == "L01" and r["type"] == "IfcSlab")
x0, y0, x1, y1 = (float(slab[k]) for k in ("minx", "miny", "maxx", "maxy"))
W, H = int((x1 - x0) / RES) + 1, int((y1 - y0) / RES) + 1

# 1. walkable floor = cells under the slab's top surface (the slab has cut-outs, its bbox doesn't)
stage = Usd.Stage.Open("assets/site.usd")
mesh = UsdGeom.Mesh(stage.GetPrimAtPath(slab["usd_path"]))
v = np.array(mesh.GetPointsAttr().Get()); f = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
tri = v[f]; top = tri[np.all(np.abs(tri[:, :, 2] - v[:, 2].max()) < 1e-3, axis=1)][:, :, :2]
gx, gy = np.meshgrid(x0 + np.arange(W) * RES, y0 + np.arange(H) * RES)
floor = np.zeros((H, W), bool)
for a, b, c in top:   # barycentric point-in-triangle test for every cell centre
    d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    l1 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / d
    l2 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / d
    floor |= (l1 >= -1e-6) & (l2 >= -1e-6) & (1 - l1 - l2 >= -1e-6)
if CROP: floor &= (gx >= CROP[0]) & (gx <= CROP[1]) & (gy >= CROP[2]) & (gy <= CROP[3])   # cropped scene edge
floor[[0, -1], :] = False; floor[:, [0, -1]] = False   # grid border counts as an edge

# 2. obstacles: off-slab cells plus L01 columns and walls
occ = ~floor
for r in rows:
    if r["storey"] == "L01" and r["type"] in ("IfcColumn", "IfcWall") and float(r["minz"]) < 1.0:
        i0, i1 = int((float(r["miny"]) - y0) / RES), int((float(r["maxy"]) - y0) / RES)
        j0, j1 = int((float(r["minx"]) - x0) / RES), int((float(r["maxx"]) - x0) / RES)
        if i1 >= 0 and j1 >= 0 and i0 < H and j0 < W: occ[max(i0, 0):min(i1, H - 1) + 1, max(j0, 0):min(j1, W - 1) + 1] = True

# 3. inflate (only boundary cells need spreading, which keeps it fast with big off-slab areas)
k = int(INFLATE / RES)
inner = occ.copy(); inner[1:-1, 1:-1] = occ[1:-1, 1:-1] & occ[:-2, 1:-1] & occ[2:, 1:-1] & occ[1:-1, :-2] & occ[1:-1, 2:]
ys, xs = np.nonzero(occ & ~inner); plan = occ.copy()
for dy in range(-k, k + 1):
    for dx in range(-k, k + 1):
        if dx * dx + dy * dy <= k * k:
            plan[np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)] = True
np.save("assets/occ.npy", occ); np.save("assets/occ_inflated.npy", plan)
np.save("assets/grid_meta.npy", np.array([x0, y0, RES]))
plt.figure(figsize=(10, 10 * H / W))
plt.imshow(plan, origin="lower", cmap="Greys", extent=[x0, x1, y0, y1], alpha=0.35)
plt.imshow(occ, origin="lower", cmap="Greys", extent=[x0, x1, y0, y1], alpha=0.65)
plt.title(f"L01 floor {x1-x0:.1f} x {y1-y0:.1f} m"); plt.xlabel("x (m)"); plt.ylabel("y (m)")
plt.savefig("assets/floor_plan.png", dpi=120, bbox_inches="tight")
print(f"floor {x1-x0:.1f} x {y1-y0:.1f} m, grid {W}x{H}, slab covers {100*floor.mean():.0f}%, free {100*(1-plan.mean()):.0f}%")
