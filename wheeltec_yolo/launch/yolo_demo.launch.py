"""一键启动：检测 + 决策 + 云台桥接。

用法：
    ros2 launch wheeltec_yolo yolo_demo.launch.py
    ros2 launch wheeltec_yolo yolo_demo.launch.py use_mock:=true      # 假检测器
    ros2 launch wheeltec_yolo yolo_demo.launch.py dry_run:=false      # 真驱动底盘
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('wheeltec_yolo')
    params = os.path.join(pkg, 'config', 'params.yaml')

    use_mock = LaunchConfiguration('use_mock')
    with_gimbal = LaunchConfiguration('with_gimbal')
    dry_run = LaunchConfiguration('dry_run')
    patrol = LaunchConfiguration('patrol_enabled')

    return LaunchDescription([
        DeclareLaunchArgument('use_mock', default_value='false',
                              description='用假检测器代替 YOLO'),
        DeclareLaunchArgument('with_gimbal', default_value='false',
                              description='是否启动 ESP32 云台桥接'),
        DeclareLaunchArgument('dry_run', default_value='true',
                              description='true=只打印不驱动底盘'),
        DeclareLaunchArgument('patrol_enabled', default_value='false',
                              description='是否让决策节点自己发航点巡视'),
        DeclareLaunchArgument('with_bgm', default_value='false',
                              description='是否启动背景音乐（循环播放）'),

        # 真检测器
        Node(
            package='wheeltec_yolo',
            executable='detect_node',
            name='yolo_detect',
            output='screen',
            parameters=[params],
            condition=UnlessCondition(use_mock),
        ),
        # 假检测器
        Node(
            package='wheeltec_yolo',
            executable='mock_detector',
            name='mock_detector',
            output='screen',
            parameters=[params,
                        {'output_topic': '/target_detection'}],
            condition=IfCondition(use_mock),
        ),

        Node(
            package='wheeltec_yolo',
            executable='decide_node',
            name='decide',
            output='screen',
            parameters=[params,
                        {'dry_run': dry_run},
                        {'patrol_enabled': patrol}],
        ),

        Node(
            package='wheeltec_yolo',
            executable='bgm_player',
            name='bgm_player',
            output='screen',
            parameters=[params],
            condition=IfCondition(with_bgm),
        ),

        Node(
            package='wheeltec_yolo',
            executable='gimbal_bridge',
            name='gimbal_bridge',
            output='screen',
            parameters=[params],
            condition=IfCondition(with_gimbal),
        ),
    ])
