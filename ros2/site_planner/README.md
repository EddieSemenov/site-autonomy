# site_planner

ROS 2 (Jazzy) package that plans the construction-site inspection route in C++. It loads the BIM-derived occupancy grid as a standard Nav2 map, inflates it for Spot's half-width, plans A* legs through the 23 column viewpoints, and publishes the result as `nav_msgs/Path`.

The planning core (`grid_planner.hpp/.cpp`) has no ROS dependency and is unit-tested on its own. On the real mission it plans 23 viewpoints / 97.8 m in about 40 ms, matching the Python planner (98 m).

## Topics

| Topic | Type | |
|---|---|---|
| `/map` | `nav_msgs/OccupancyGrid` | 100 = obstacle, 50 = inflation margin, 0 = free (transient local) |
| `/plan` | `nav_msgs/Path` | mission route, or the path to the last clicked goal |
| `/viewpoints` | `visualization_msgs/MarkerArray` | viewpoints with visiting order |
| `/goal_pose` (sub) | `geometry_msgs/PoseStamped` | RViz "2D Goal Pose": plan from the current start to here |
| `/initialpose` (sub) | `geometry_msgs/PoseWithCovarianceStamped` | RViz "2D Pose Estimate": set the start |

Parameters: `map_yaml`, `mission_csv`, `inflation_radius` (m, default 0.4), `frame_id`.

## Build and run (WSL2 Ubuntu 24.04, ROS 2 Jazzy)

```bash
source /opt/ros/jazzy/setup.bash
mkdir -p ~/ros2_ws/src
cp -r "/mnt/e/NVIDIA Isaac Sim/site-autonomy/ros2/site_planner" ~/ros2_ws/src/
cd ~/ros2_ws
colcon build --packages-select site_planner
colcon test --packages-select site_planner && colcon test-result --verbose
source install/setup.bash
ros2 launch site_planner site_planner.launch.py
```

Copy rather than build in place: the Windows path has spaces, which CMake handles badly.

## Updating the map

After changing the BIM, grid or mission in the main project, run `uv run python export_ros_map.py` in the project, copy `assets/ros/*` into `ros2/site_planner/maps/`, and rebuild.

## Known limits

- Waypoint order comes from the Python planner (nearest neighbour + 2-opt); the node plans legs in that order.
- Spot is treated as a 0.4 m circle here (inflation). The footprint-aware SE(2) planner for narrow gaps is in Python (`footprint.py`) and used by the Isaac demo.
- No live obstacle layer yet: the map is the BIM only.
