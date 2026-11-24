"""Make a cropped, construction-site-looking copy of the BIM scene: assets/site_crop.usd.

- Keeps only what's inside CROP (the mission zone plus a 2 m margin): columns and beams by centre,
  slabs clipped to the rectangle with their real outline (voids kept).
- Site materials: concrete slab, red-oxide primed steel columns, grey steel beams, a see-through
  L02 slab ("roof") so a top-down camera can see in.
- Optional static clutter (STATIC_CLUTTER). site_demo.py now generates seeded clutter at runtime instead,
  so this is off by default.

Run in the project venv:  uv run python crop_site.py
"""

import csv

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

CROP = (-1.0, 19.0, -1.0, 27.0)  # xmin, xmax, ymin, ymax (m); keep in sync with grid.py
ROOF_OPACITY = 0.2
STATIC_CLUTTER = False

src = Usd.Stage.Open("assets/site.usd")
dst = Usd.Stage.CreateNew("assets/site_crop.usd")
UsdGeom.SetStageUpAxis(dst, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(dst, 1.0)
root = UsdGeom.Xform.Define(dst, "/Site")
dst.SetDefaultPrim(root.GetPrim())


# ---------------------------------------------------------------- materials
def material(name, rgb, rough=0.8, metal=0.0, opacity=1.0):
    mat = UsdShade.Material.Define(dst, f"/Site/Looks/{name}")
    sh = UsdShade.Shader.Define(dst, f"/Site/Looks/{name}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


MAT = {
    "slab": material("Concrete", (0.52, 0.52, 0.50), rough=0.95),
    "column": material("RedOxidePrimer", (0.50, 0.16, 0.10), rough=0.7),
    "beam": material("GreySteel", (0.45, 0.47, 0.50), rough=0.5, metal=0.6),
    "roof": material("RoofConcrete", (0.60, 0.60, 0.58), rough=0.95, opacity=ROOF_OPACITY),
    "timber": material("PalletTimber", (0.62, 0.47, 0.30), rough=0.9),
    "rebar": material("Rebar", (0.35, 0.20, 0.12), rough=0.6, metal=0.5),
    "skip": material("SkipYellow", (0.90, 0.70, 0.05), rough=0.6, metal=0.3),
    "block": material("Blockwork", (0.68, 0.66, 0.60), rough=0.95),
}


def bind(prim, key):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(MAT[key])


# ---------------------------------------------------------------- mesh helpers
def write_mesh(path, verts, faces, src_prim=None, key=None, collide=True):
    mesh = UsdGeom.Mesh.Define(dst, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(verts, dtype=np.float32)))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(faces, dtype=np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr("none")
    p = mesh.GetPrim()
    if src_prim is not None:
        for a in ("ifc:globalId", "ifc:type"):
            if src_prim.HasAttribute(a):
                p.CreateAttribute(a, Sdf.ValueTypeNames.String).Set(src_prim.GetAttribute(a).Get())
    if collide:
        UsdPhysics.CollisionAPI.Apply(p)
    if key:
        bind(p, key)
    return p


def clip_poly(poly, rect):
    """Sutherland-Hodgman: clip a 2D polygon to an axis-aligned rectangle."""
    xmin, xmax, ymin, ymax = rect
    for axis, val, keep_greater in ((0, xmin, True), (0, xmax, False), (1, ymin, True), (1, ymax, False)):
        out = []
        n = len(poly)
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            ina = a[axis] >= val if keep_greater else a[axis] <= val
            inb = b[axis] >= val if keep_greater else b[axis] <= val
            if ina:
                out.append(a)
            if ina != inb:
                t = (val - a[axis]) / (b[axis] - a[axis])
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        poly = out
        if not poly:
            return []
    return poly


def clipped_slab(src_prim, rect):
    """Rebuild a slab as a prism of its top outline clipped to rect (voids kept)."""
    m = UsdGeom.Mesh(src_prim)
    v = np.array(m.GetPointsAttr().Get())
    f = np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    ztop, zbot = float(v[:, 2].max()), float(v[:, 2].min())
    tris = v[f]
    top = tris[np.all(np.abs(tris[:, :, 2] - ztop) < 1e-3, axis=1)][:, :, :2]
    pts, idx, faces = [], {}, []

    def vid(p):
        k = (round(p[0], 4), round(p[1], 4))
        if k not in idx:
            idx[k] = len(pts)
            pts.append(k)
        return idx[k]

    for t in top:
        poly = clip_poly([tuple(p) for p in t], rect)
        ids = [vid(p) for p in poly]
        for i in range(1, len(ids) - 1):
            a, b, c = ids[0], ids[i], ids[i + 1]
            if len({a, b, c}) == 3:
                faces.append((a, b, c))
    n = len(pts)
    P = np.array(pts)
    verts = np.vstack([np.c_[P, np.full(n, ztop)], np.c_[P, np.full(n, zbot)]])
    out = []
    edges = {}
    for a, b, c in faces:
        # keep the top facing up
        cross = (P[b][0] - P[a][0]) * (P[c][1] - P[a][1]) - (P[b][1] - P[a][1]) * (P[c][0] - P[a][0])
        if cross < 0:
            b, c = c, b
        out.append((a, b, c))
        out.append((a + n, c + n, b + n))
        for e in ((a, b), (b, c), (c, a)):
            edges[tuple(sorted(e))] = edges.get(tuple(sorted(e)), 0) + 1
    for (a, b), cnt in edges.items():
        if cnt == 1:  # boundary edge: add a side wall
            out.append((a, b, b + n))
            out.append((a, b + n, a + n))
    return verts, out


# ---------------------------------------------------------------- copy the BIM, cropped
rows = list(csv.DictReader(open("assets/elements.csv")))
inside = lambda r: CROP[0] <= float(r["cx"]) <= CROP[1] and CROP[2] <= float(r["cy"]) <= CROP[3]
overlaps = lambda r: float(r["maxx"]) > CROP[0] and float(r["minx"]) < CROP[1] and float(r["maxy"]) > CROP[2] and float(r["miny"]) < CROP[3]
kept = {}
for r in rows:
    prim = src.GetPrimAtPath(r["usd_path"])
    key = {"IfcColumn": "column", "IfcBeam": "beam", "IfcWall": "block", "IfcSlab": "slab" if r["storey"] == "L01" else "roof"}[r["type"]]
    if r["type"] == "IfcSlab":
        if not overlaps(r):
            continue
        verts, faces = clipped_slab(prim, CROP)
        if not faces:
            continue
        p = write_mesh(r["usd_path"], verts, faces, prim, key, collide=(r["storey"] == "L01"))
    elif inside(r):
        m = UsdGeom.Mesh(prim)
        v = np.array(m.GetPointsAttr().Get())
        f = np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        p = write_mesh(r["usd_path"], v, f, prim, key)
    else:
        continue
    kept[(r["storey"], r["type"])] = kept.get((r["storey"], r["type"]), 0) + 1

# ---------------------------------------------------------------- site clutter (unmapped)
CLUTTER = [  # name, centre x, y, size x, y, z, yaw deg, material
    ("PalletStack_1", 4.6, 4.8, 1.2, 1.0, 1.0, 0, "timber"),
    ("PalletStack_2", 5.0, 13.6, 1.2, 1.0, 0.6, 15, "timber"),
    ("RebarBundle", 4.6, 20.2, 3.0, 0.4, 0.3, 90, "rebar"),
    ("Skip", 13.4, 4.8, 3.6, 1.8, 1.3, 0, "skip"),
    ("BlockPallet", 13.8, 20.4, 1.2, 1.0, 0.9, 30, "block"),
]
UsdGeom.Xform.Define(dst, "/Site/Clutter")
for name, x, y, sx, sy, sz, yaw, key in (CLUTTER if STATIC_CLUTTER else []):
    cube = UsdGeom.Cube.Define(dst, f"/Site/Clutter/{name}")
    cube.CreateSizeAttr(1.0)
    api = UsdGeom.XformCommonAPI(cube)
    api.SetTranslate(Gf.Vec3d(x, y, sz / 2))
    api.SetRotate(Gf.Vec3f(0, 0, yaw))
    api.SetScale(Gf.Vec3f(sx, sy, sz))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    bind(cube.GetPrim(), key)

dst.Save()
print("kept:", kept, "| static clutter:", len(CLUTTER) if STATIC_CLUTTER else 0, "| wrote assets/site_crop.usd")
