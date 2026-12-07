# site-autonomy

A simulated Spot robot in NVIDIA Isaac Sim that plans a column inspection route from a building's BIM model,
walks it around obstacles the model doesn't know about, and uses the same model to correct its own drift and
flag columns built in the wrong place.

Everything here is simulation. Nothing has run on a real Spot or a real site.

![The planned inspection mission over the ground-floor occupancy grid](assets/mission.png)

## Pipeline

1. `ifc_to_usd.py` reads the IFC model with IfcOpenShell, keeps the ground floor's columns, walls and slabs,
   and writes a USD stage for Isaac Sim with element IDs kept.
2. `grid.py` builds a 5 cm occupancy grid, inflated by 0.4 m for Spot's half-width.
3. `plan.py` gives each of the 23 columns a viewpoint 1.5 m away with a clear view, orders them with nearest
   neighbour plus 2-opt, and plans each leg with A*.
4. `site_demo.py` and `route_demo.py` drive Spot in Isaac Sim 6.2 with a flat-terrain locomotion policy and a
   pure-pursuit controller. A fan of forward raycasts finds obstacles missing from the BIM and `replan.py`
   plans a detour. `footprint.py` plans in SE(2) with Spot as a 1.1 x 0.5 m rectangle.
5. `localise.py` matches detected columns to the BIM and corrects the pose with a RANSAC rigid fit, then flags
   columns whose residual stays above 2.5 cm. `graph_slam.py` is a pose-graph back end for the same problem.
6. `ros2/site_planner` is the planner as a C++ ROS 2 Jazzy package, with a planning core that has no ROS
   dependency and its own unit tests.

## Results

| What | Result | Detail |
|---|---|---|
| Route with one unmapped barrier per run | 8 of 8 missions completed, 0 falls | [assets/results_route.md](assets/results_route.md) |
| Viewpoints reached within 0.3 m | 92% mean (87 to 96%) | same file |
| Cost of detours | 3.6 m and 7% more time than the clean run | same file |
| Localisation under about 1.5% simulated drift | max error 1.42 m to 0.08 m, 2.2 cm RMS | [results_localisation.md](assets/localisation/results_localisation.md) |
| Deviation detection, 20 seeds per size | 83% of 4 cm and 97% of 5 cm shifts caught, under 1% false flags | same file |
| C++ planner | full 23-viewpoint mission in about 40 ms, matching the Python planner | [ros2/site_planner](ros2/site_planner/README.md) |

## What this doesn't prove

- The Isaac runs use ground-truth pose and noiseless sensing.
- Localisation runs offline on a logged trajectory, with an idealised column detector.
- One flat floor, static obstacles, and columns as the only landmarks.
- A 4 to 5 cm deviation screen is coarse next to real column tolerances.
- Known failures: a viewpoint at a 135 degree corner is missed by about 0.4 m in every run, and a viewpoint
  under a barrier is skipped.

## Running it

Python 3.12 with [`uv`](https://docs.astral.sh/uv/): `uv sync`. The planning and localisation scripts run on
their own. The demos need Isaac Sim 6.2 and run with its Python. Large files (`.ifc`, `.usd`, `.pt`) are in
Git LFS.

## Licence and sources

The code is MIT licensed, see [LICENSE](LICENSE). That covers the code only.

- `assets/site.ifc` and the USD files converted from it are a Revit sample building model (the "Technical
  School" project), not my work, and are included for reproducing the results.
- `policies/spot_flat` is a checkpoint for the Spot flat-terrain task from NVIDIA Isaac Lab.
