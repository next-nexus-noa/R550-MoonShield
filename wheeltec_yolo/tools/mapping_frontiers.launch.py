"""RRT candidates only. SafeExplorer is the sole navigation goal owner."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('wheeltec_robot_rrt')
    params = os.path.join(share, 'config', 'exploration_params.yaml')
    return LaunchDescription([
        Node(package='wheeltec_robot_rrt', executable=name, name=name,
             output='screen', parameters=[params, {'use_sim_time': False}])
        for name in ('local_rrt', 'global_rrt', 'filter', 'robot_pose_publisher')
    ])
