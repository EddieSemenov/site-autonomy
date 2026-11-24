import csv, json, heapq, math, time, numpy as np, matplotlib.pyplot as plt
plan = np.load("assets/occ_inflated.npy"); occ = np.load("assets/occ.npy")
x0, y0, RES = np.load("assets/grid_meta.npy"); H, W = plan.shape
ZONE = (-1.0, 17.0, -1.0, 25.0)   # xmin, xmax, ymin, ymax in m
D = 1.5                           # standoff from column centre, m
cell = lambda x, y: (int(round((y - y0) / RES)), int(round((x - x0) / RES)))
xy = lambda c: (x0 + c[1] * RES, y0 + c[0] * RES)
def free(x, y):
    i, j = cell(x, y); return 0 <= i < H and 0 <= j < W and not plan[i, j]

# 1. targets: columns in the zone, each with a free viewpoint facing it
cols = [r for r in csv.DictReader(open("assets/elements.csv"))
        if r["storey"] == "L01" and r["type"] == "IfcColumn"
        and ZONE[0] <= float(r["cx"]) <= ZONE[1] and ZONE[2] <= float(r["cy"]) <= ZONE[3]]
T = []
for r in cols:
    cx, cy = float(r["cx"]), float(r["cy"])
    for a in (45, 135, 225, 315, 0, 90, 180, 270):
        vx, vy = cx + D * math.cos(math.radians(a)), cy + D * math.sin(math.radians(a))
        if free(vx, vy):
            T.append(dict(id=r["globalId"], col=(cx, cy), vp=(round(vx, 3), round(vy, 3)),
                          yaw=round(math.atan2(cy - vy, cx - vx), 3))); break
    else: print("no viewpoint for", r["globalId"])

# 2. visit order: nearest neighbour, then 2-opt
P = [t["vp"] for t in T]; d = lambda a, b: math.dist(P[a], P[b])
order, left = [0], set(range(1, len(P)))
while left:
    k = min(left, key=lambda k: d(order[-1], k)); order.append(k); left.remove(k)
better = True
while better:
    better = False
    for a in range(1, len(order) - 2):
        for b in range(a + 1, len(order) - 1):
            if d(order[a-1], order[b]) + d(order[a], order[b+1]) < d(order[a-1], order[a]) + d(order[b], order[b+1]) - 1e-9:
                order[a:b+1] = order[a:b+1][::-1]; better = True

# 3. A* on the inflated grid, 8-connected
N8 = [(-1,-1,1.414),(-1,0,1),(-1,1,1.414),(0,-1,1),(0,1,1),(1,-1,1.414),(1,0,1),(1,1,1.414)]
def astar(s, g):
    h = lambda c: math.hypot(c[0] - g[0], c[1] - g[1])
    q, came, cost = [(h(s), 0.0, s)], {s: None}, {s: 0.0}
    while q:
        _, c, cur = heapq.heappop(q)
        if cur == g: break
        if c > cost[cur]: continue
        for di, dj, w in N8:
            n = (cur[0] + di, cur[1] + dj)
            if 0 <= n[0] < H and 0 <= n[1] < W and not plan[n] and c + w < cost.get(n, 1e18):
                cost[n] = c + w; came[n] = cur; heapq.heappush(q, (c + w + h(n), c + w, n))
    else: return None
    path, cur = [], g
    while cur is not None: path.append(cur); cur = came[cur]
    return path[::-1]

t0 = time.time(); route, length, export = [], 0.0, []
for a, b in zip(order, order[1:]):
    p = astar(cell(*P[a]), cell(*P[b]))
    if p is None: print("no path", a, b); continue
    route += p; length += sum(math.dist(p[k], p[k+1]) for k in range(len(p) - 1)) * RES
    # every 10th cell (0.5 m), but always keep the leg's start and end: those are the viewpoints,
    # and dropping them cuts the corner at each viewpoint by up to a quarter of a metre
    leg = p[::10] if p[-1] == p[::10][-1] else p[::10] + [p[-1]]
    export += leg if not export or export[-1] != leg[0] else leg[1:]
mission = dict(zone=ZONE, targets=[T[k] for k in order], path=[xy(c) for c in export])
json.dump(mission, open("assets/mission.json", "w"), indent=1)
print(f"{len(T)} targets, route {length:.0f} m, ~{length/0.8/60:.1f} min at 0.8 m/s, planned in {time.time()-t0:.1f} s")

# 4. plot
plt.figure(figsize=(7, 9))
ext = [x0, x0 + W * RES, y0, y0 + H * RES]
plt.imshow(plan, origin="lower", cmap="Greys", extent=ext, alpha=0.3)
plt.imshow(occ, origin="lower", cmap="Greys", extent=ext, alpha=0.7)
rx, ry = zip(*[xy(c) for c in route]); plt.plot(rx, ry, "b-", lw=1)
for n, k in enumerate(order):
    plt.plot(*P[k], "ro", ms=4); plt.annotate(str(n), P[k], fontsize=7, xytext=(3, 3), textcoords="offset points")
plt.xlim(ZONE[0] - 1, ZONE[1] + 1); plt.ylim(ZONE[2] - 1, ZONE[3] + 1); plt.gca().set_aspect("equal")
plt.title("Inspection mission"); plt.savefig("assets/mission.png", dpi=120, bbox_inches="tight")
