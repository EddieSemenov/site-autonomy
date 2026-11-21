import json, math, sys, heapq, random, time
import numpy as np, matplotlib.pyplot as plt

base = np.load("assets/occ_inflated.npy"); occ = np.load("assets/occ.npy")
x0, y0, RES = np.load("assets/grid_meta.npy"); H, W = base.shape
M = json.load(open("assets/mission.json")); T = M["targets"]
SENSE, INFL = 2.5, 0.40
cell = lambda p: (int(round((p[1] - y0) / RES)), int(round((p[0] - x0) / RES)))
xy = lambda c: (x0 + c[1] * RES, y0 + c[0] * RES)
N8 = [(-1,-1,1.414),(-1,0,1),(-1,1,1.414),(0,-1,1),(0,1,1),(1,-1,1.414),(1,0,1),(1,1,1.414)]

def astar(grid, s, g):
    if grid[g]: return None
    h = lambda c: math.hypot(c[0] - g[0], c[1] - g[1])
    q, came, cost = [(h(s), 0.0, s)], {s: None}, {s: 0.0}
    while q:
        _, c, cur = heapq.heappop(q)
        if cur == g: break
        if c > cost[cur]: continue
        for di, dj, w in N8:
            n = (cur[0] + di, cur[1] + dj)
            if 0 <= n[0] < H and 0 <= n[1] < W and not grid[n] and c + w < cost.get(n, 1e18):
                cost[n] = c + w; came[n] = cur; heapq.heappush(q, (c + w + h(n), c + w, n))
    else: return None
    p, cur = [], g
    while cur is not None: p.append(cur); cur = came[cur]
    return p[::-1]

K = int(INFL / RES)
DISK = [(a, b) for a in range(-K, K + 1) for b in range(-K, K + 1) if a * a + b * b <= K * K]
plen = lambda p: sum(math.dist(p[k], p[k + 1]) for k in range(len(p) - 1)) * RES

def barrier(rng, route):
    # a 3-6 m long, 0.3 m thick barrier dropped across the planned route
    k = rng.randint(len(route) // 5, 4 * len(route) // 5)
    a, b = route[max(k - 5, 0)], route[min(k + 5, len(route) - 1)]
    dy, dx = b[0] - a[0], b[1] - a[1]; n = math.hypot(dy, dx) or 1.0
    uy, ux = dy / n, dx / n; py, px = -ux, uy
    L, th = rng.uniform(3.0, 6.0) / RES, max(int(0.3 / RES), 1)
    c0, cells = route[k], set()
    for s in np.arange(-L / 2, L / 2, 0.5):
        for t in range(-th // 2, th // 2 + 1):
            i, j = int(round(c0[0] + py * s + uy * t)), int(round(c0[1] + px * s + ux * t))
            if 0 <= i < H and 0 <= j < W: cells.add((i, j))
    return np.array(sorted(cells))

def plan_to(tgt, known, pos):
    # try the planned viewpoint first, then the other sides of the column
    cx, cy = tgt["col"]
    cands = [tuple(tgt["vp"])] + [(cx + 1.5 * math.cos(math.radians(a)), cy + 1.5 * math.sin(math.radians(a)))
                                  for a in (45, 135, 225, 315, 0, 90, 180, 270)]
    for v in cands:
        g = cell(v)
        if 0 <= g[0] < H and 0 <= g[1] < W and not known[g]:
            p = astar(known, pos, g)
            if p is not None: return g, p
    return cell(tgt["vp"]), None

def run(seed):
    rng = random.Random(seed)
    nominal = []
    for a, b in zip(T, T[1:]): nominal += astar(base, cell(a["vp"]), cell(b["vp"]))
    bar = barrier(rng, nominal)
    known, seen = base.copy(), False
    pos = cell(T[0]["vp"]); walked = [pos]; dist = 0.0; replans = 0; reached = 1
    for tgt in T[1:]:
        goal, path = plan_to(tgt, known, pos)
        while path is not None:
            again = False
            for c in path[1:]:
                dist += math.dist(pos, c) * RES; pos = c; walked.append(c)
                if not seen and np.hypot(bar[:, 0] - c[0], bar[:, 1] - c[1]).min() * RES < SENSE:
                    seen = True
                    for bi, bj in bar:
                        for a, b in DISK:
                            i, j = bi + a, bj + b
                            if 0 <= i < H and 0 <= j < W: known[i, j] = True
                    replans += 1; goal, path = plan_to(tgt, known, pos); again = True; break
            if not again: break
        if pos == goal: reached += 1
    return dict(reached=reached, n=len(T), dist=dist, nominal=plen(nominal), replans=replans,
                bar=bar, walked=walked, nominal_path=nominal)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
t0 = time.time(); R = [run(s) for s in range(N)]
comp = np.mean([r["reached"] / r["n"] for r in R]); full = np.mean([r["reached"] == r["n"] for r in R])
extra = np.mean([r["dist"] - r["nominal"] for r in R]); rep = np.mean([r["replans"] for r in R])
table = (f"| metric | value |\n|---|---|\n| runs | {N} |\n| target completion | {100*comp:.1f}% |\n"
         f"| missions fully completed | {100*full:.0f}% |\n| replans per mission | {rep:.2f} |\n"
         f"| extra distance from replanning | {extra:.1f} m |")
print(f"{N} runs in {time.time()-t0:.0f} s\n" + table)
open("assets/results_replan.md", "w").write(table + "\n")

r = R[0]; Z = M["zone"]; ext = [x0, x0 + W * RES, y0, y0 + H * RES]
plt.figure(figsize=(7, 9))
plt.imshow(base, origin="lower", cmap="Greys", extent=ext, alpha=0.3)
plt.imshow(occ, origin="lower", cmap="Greys", extent=ext, alpha=0.7)
nx, ny = zip(*[xy(c) for c in r["nominal_path"]]); plt.plot(nx, ny, "--", color="grey", lw=1, label="planned")
wx, wy = zip(*[xy(c) for c in r["walked"]]); plt.plot(wx, wy, "b-", lw=1.2, label="walked")
bx, by = zip(*[xy(c) for c in r["bar"]]); plt.plot(bx, by, "rs", ms=2, label="barrier")
plt.xlim(Z[0] - 1, Z[1] + 1); plt.ylim(Z[2] - 1, Z[3] + 1); plt.gca().set_aspect("equal")
plt.legend(loc="upper right", fontsize=8); plt.title("Replan around unmapped barrier (seed 0)")
plt.savefig("assets/replan.png", dpi=120, bbox_inches="tight")

