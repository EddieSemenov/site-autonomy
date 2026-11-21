import collections, csv
import numpy as np, ifcopenshell, ifcopenshell.geom
from pxr import Usd, UsdGeom, UsdPhysics, Sdf, Vt

KEEP = {"01 - Entry Level": {"IfcColumn", "IfcWall", "IfcSlab"},
        "02 - Floor": {"IfcBeam", "IfcSlab"}}
m = ifcopenshell.open("assets/site.ifc")
gs = ifcopenshell.geom.settings(); gs.set("use-world-coords", True)
stage = Usd.Stage.CreateNew("assets/site.usd")
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
root = UsdGeom.Xform.Define(stage, "/Site"); stage.SetDefaultPrim(root.GetPrim())
rows, slab_z, n = [], [], collections.Counter()
for st in m.by_type("IfcBuildingStorey"):
    if st.Name not in KEEP: continue
    sname = "L01" if st.Name.startswith("01") else "L02"
    for rel in st.ContainsElements:
        for e in rel.RelatedElements:
            t = e.is_a()
            if t not in KEEP[st.Name]: continue
            try: shp = ifcopenshell.geom.create_shape(gs, e)
            except Exception as ex: print("skip", e.GlobalId, ex); continue
            v = np.array(shp.geometry.verts, dtype=np.float32).reshape(-1, 3)
            f = np.array(shp.geometry.faces, dtype=np.int32).reshape(-1, 3)
            if sname == 'L01' and t == 'IfcSlab' and v[:, 2].min() < -0.5: continue
            n[(sname, t)] += 1
            path = f"/Site/{sname}/{t}/{t}_{n[(sname, t)]:04d}"
            mesh = UsdGeom.Mesh.Define(stage, path)
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
            mesh.CreateFaceVertexCountsAttr([3] * len(f))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel()))
            p = mesh.GetPrim()
            p.CreateAttribute("ifc:globalId", Sdf.ValueTypeNames.String).Set(e.GlobalId)
            p.CreateAttribute("ifc:type", Sdf.ValueTypeNames.String).Set(t)
            UsdPhysics.CollisionAPI.Apply(p)
            lo, hi = v.min(0), v.max(0)
            rows.append([e.GlobalId, t, sname, *np.round((lo + hi) / 2, 3), *np.round(lo, 3), *np.round(hi, 3), path])
            if sname == "L01" and t == "IfcSlab": slab_z.append((round(float(lo[2]), 2), round(float(hi[2]), 2)))
stage.Save()
with open("assets/elements.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["globalId", "type", "storey", "cx", "cy", "cz", "minx", "miny", "minz", "maxx", "maxy", "maxz", "usd_path"]); w.writerows(rows)
print(dict(n))
print("L01 slab (bottom, top) z in m, most common:", collections.Counter(slab_z).most_common(8))
