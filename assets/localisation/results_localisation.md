# BIM-aided localisation and deviation detection (24 Nov 2026)

`localise.py`, offline, on Spot's ground-truth trajectory from an Isaac run (`logs/site_seed1_clean_traj.csv`, 94 m, 121 s). The same column measurements are used twice: to correct the robot's drifting pose against the BIM, and to flag columns that weren't built where the BIM says.

## Setup (simulated, stated so it can be challenged)

| | |
|---|---|
| Odometry error | +2% distance scale, 1% yaw scale, 0.02 deg/s heading bias, plus noise (about 1.5% drift over the route) |
| Column detector | every 0.5 s, columns within 8 m and line of sight, 2 cm noise per axis, 10% missed detections |
| Matching | nearest BIM column within 0.6 m of the predicted position (identities unknown) |
| Pose correction | RANSAC on pairs of matches, 5 cm inlier threshold, rigid fit on inliers, 70% applied per scan |
| Deviation flag | mean residual over at least 5 sightings above 2.5 cm |
| As-built | 5 of the 23 mission columns moved 3 to 8 cm in random directions |

## One run (seed 0)

| | Odometry only | BIM-corrected |
|---|---|---|
| Final position error | 0.87 m | |
| Max position error | 1.42 m | 0.08 m |
| RMS position error | | 0.022 m |
| Max heading error | 3.0 deg (final) | 0.9 deg |

Deviations: 4 of 5 flagged, 0 false alarms, deviation size estimated within 9 mm on average. The miss was the smallest shift, close to the threshold.

## Detection vs deviation size (20 seeds per size, five deviated columns per run)

| True deviation | Caught | Good columns wrongly flagged | Pose RMSE |
|---|---|---|---|
| 1 cm | 0% | 0.0% | 1.8 cm |
| 2 cm | 0% | 0.0% | 1.9 cm |
| 3 cm | 32% | 0.0% | 1.9 cm |
| 4 cm | 83% | 0.0% | 2.0 cm |
| 5 cm | 97% | 0.6% | 2.2 cm |
| 6 cm | 98% | 0.3% | 2.3 cm |
| 8 cm | 100% | 0.6% | 2.6 cm |
| 10 cm | 100% | 0.6% | 2.7 cm |

## What it shows

1. BIM columns are enough to bound the drift: about 1.5% odometry drift becomes about 2 cm RMS, for the whole mission, with no external infrastructure.
2. The detection limit is set by localisation, not the threshold. A column moved less than the 5 cm inlier tolerance is used to correct the pose, and the correction absorbs part of its own deviation. In practice the robot reliably sees deviations of about twice its pose uncertainty (4 to 5 cm here).
3. Deviated columns also bias the pose a little (RMSE rises from 1.8 to 2.7 cm as deviations grow), because good and bad landmarks are mixed in the fit.

## Honest limits

- Construction tolerances for column positions are tighter than 4 to 5 cm, so this is a coarse screen, not engineering-grade verification. Closing that gap is exactly the BIM-aided localisation problem: better sensors (a scanner rather than a 2 cm column detector), more landmark types (walls, slab edges), and survey control for ground truth.
- Simulated noise and drift, a static scene, columns only, one floor, and the robot's true trajectory comes from the sim.
- The column detector is idealised: it returns column centres with known noise. A real one fits faces in a point cloud and fails in clutter.

## Next steps

- Two-pass estimation: refit the pose without the columns flagged on the first pass, so deviations stop leaking into the pose (should raise recall at 3 cm).
- Robust weighting (Huber) instead of a hard inlier threshold.
- Run it live in Isaac with a simulated lidar, replacing ground-truth pose in `site_demo.py`.

## Update: pose-graph back end (graph_slam.py, 27 Nov)

Graph-based SLAM (Grisetti et al., 2010) with a construction twist. Nodes are the robot's keyframe poses and the as-built position of every column. Edges are odometry, column sightings, and a BIM prior on each column (1 cm) under a robust Cauchy loss. The whole graph is solved at once (sparse least squares). The BIM priors are absolute anchors, so no loop closures are needed. A column built in the wrong place breaks its prior instead of dragging the robot's pose, and its deviation is read straight off the graph.

Same simulated world, odometry and detector as the filter; 8 seeds per size, 5 moved columns per run:

| True deviation | Caught: filter | Caught: graph | False alarms (both) | Pose RMSE: filter | Pose RMSE: graph |
|---|---|---|---|---|---|
| 2 cm | 0% | 3% | 0 | 1.3 cm | 0.9 cm |
| 3 cm | 35% | 82% | 0 | 1.4 cm | 1.0 cm |
| 4 cm | 90% | 100% | 0 | 1.5 cm | 1.0 cm |
| 5 cm | 97% | 100% | 0 | 1.7 cm | 1.0 cm |

Seed 0: deviation size error 8.8 mm (filter) vs 3.3 mm (graph).

What changed: the filter's pose error grows as deviations grow (moved columns leak into the pose); the graph's stays at about 1 cm, because the robust prior separates "the robot is wrong" from "the column is wrong". The detection floor drops from about 4 cm to about 3 cm, close to 3x the detector noise.

Limits: batch solve after the mission (about 8 s here), not real time; data association still comes from the filter front end; same idealised detector.
