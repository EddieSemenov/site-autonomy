import csv, numpy as np, matplotlib.pyplot as plt
RES, INFLATE = 0.05, 0.40   # 5 cm cells, ~Spot half-width clearance
rows = list(csv.DictReader(open("assets/elements.csv")))
slab = next(r for r in rows if r["storey"] == "L01" and r["type"] == "IfcSlab")
x0, y0, x1, y1 = (float(slab[k]) for k in ("minx", "miny", "maxx", "maxy"))
W, H = int((x1 - x0) / RES) + 1, int((y1 - y0) / RES) + 1
occ = np.zeros((H, W), bool)
for r in rows:
    if r["storey"] == "L01" and r["type"] in ("IfcColumn", "IfcWall") and float(r["minz"]) < 1.0:
        i0, i1 = int((float(r["miny"]) - y0) / RES), int((float(r["maxy"]) - y0) / RES)
        j0, j1 = int((float(r["minx"]) - x0) / RES), int((float(r["maxx"]) - x0) / RES)
        if i1 >= 0 and j1 >= 0 and i0 < H and j0 < W: occ[max(i0, 0):min(i1, H - 1) + 1, max(j0, 0):min(j1, W - 1) + 1] = True
k = int(INFLATE / RES); ys, xs = np.nonzero(occ); plan = occ.copy()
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
print(f"floor {x1-x0:.1f} x {y1-y0:.1f} m, grid {W}x{H}, free {100*(1-plan.mean()):.0f}%")
