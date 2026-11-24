"""Export the occupancy grid and mission for the C++ ROS 2 planner.

Writes (Nav2 map_server format, so any ROS tool can load it):
  assets/ros/site_map.pgm   occupied = 0 (black), free = 254 (white); row 0 is the top (max y)
  assets/ros/site_map.yaml  resolution, origin, thresholds
  assets/ros/mission.csv    viewpoints in visiting order: id, x, y, yaw (site frame, metres / rad)

The map is the UNINFLATED grid (columns, walls, off-slab); the C++ node inflates it itself.
Run in the project venv:  uv run python export_ros_map.py
"""

import csv
import json
import os

import numpy as np

occ = np.load("assets/occ.npy")
x0, y0, res = np.load("assets/grid_meta.npy")
os.makedirs("assets/ros", exist_ok=True)

img = np.where(occ, 0, 254).astype(np.uint8)[::-1]  # flip: PGM row 0 is the top of the map
h, w = img.shape
with open("assets/ros/site_map.pgm", "wb") as f:
    f.write(f"P5\n{w} {h}\n255\n".encode())
    f.write(img.tobytes())

with open("assets/ros/site_map.yaml", "w") as f:
    f.write("image: site_map.pgm\n")
    f.write(f"resolution: {float(res):.6f}\n")
    f.write(f"origin: [{float(x0):.6f}, {float(y0):.6f}, 0.0]\n")
    f.write("negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\nmode: trinary\n")

mission = json.load(open("assets/mission.json"))
with open("assets/ros/mission.csv", "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["id", "x", "y", "yaw"])
    for t in mission["targets"]:
        wr.writerow([t["id"], t["vp"][0], t["vp"][1], t["yaw"]])

print(f"map {w}x{h} @ {float(res)} m, origin ({float(x0):.2f}, {float(y0):.2f}), {len(mission['targets'])} viewpoints -> assets/ros/")
