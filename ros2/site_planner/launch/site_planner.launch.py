"""Start the site planner (and RViz) on the exported BIM map.

    ros2 launch site_planner site_planner.launch.py
    ros2 launch site_planner site_planner.launch.py rviz:=false inflation_radius:=0.5
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("site_planner")
    return LaunchDescription([
        DeclareLaunchArgument("map_yaml", default_value=os.path.join(share, "maps", "site_map.yaml")),
        DeclareLaunchArgument("mission_csv", default_value=os.path.join(share, "maps", "mission.csv")),
        DeclareLaunchArgument("inflation_radius", default_value="0.4"),
        DeclareLaunchArgument("rviz", default_value="true"),
        Node(
            package="site_planner",
            executable="site_planner_node",
            name="site_planner",
            output="screen",
            parameters=[{
                "map_yaml": LaunchConfiguration("map_yaml"),
                "mission_csv": LaunchConfiguration("mission_csv"),
                "inflation_radius": LaunchConfiguration("inflation_radius"),
                "frame_id": "map",
            }],
        ),
        # RViz needs the "map" frame to exist in TF before it will draw anything in it
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="map_to_base_link",
            arguments=["--frame-id", "map", "--child-frame-id", "base_link"],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", os.path.join(share, "rviz", "site_planner.rviz")],
            condition=IfCondition(LaunchConfiguration("rviz")),
        ),
    ])
