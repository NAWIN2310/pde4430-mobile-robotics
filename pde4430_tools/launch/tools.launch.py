"""Launch the support nodes: safety filter, scan monitor, strip detector and (optionally) RViz.

Start Gazebo + your robot first, then:
    ros2 launch pde4430_tools tools.launch.py
and, in a second terminal (needs keyboard input):
    ros2 run pde4430_tools teleop_keyboard

Arguments let the topic names match whatever your robot/URDF publishes.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('pde4430_tools')
    params = LaunchConfiguration('params_file')
    use_sim_time = {'use_sim_time': LaunchConfiguration('use_sim_time')}

    args = [
        DeclareLaunchArgument('params_file', default_value=os.path.join(share, 'config', 'tools.yaml')),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('use_rviz', default_value='true'),
        DeclareLaunchArgument('start_bridge', default_value='false',
                              description='Start ros_gz_bridge with config/gz_bridge.yaml'),
        DeclareLaunchArgument('bridge_config',
                              default_value=os.path.join(share, 'config', 'gz_bridge.yaml')),
        DeclareLaunchArgument('scan_topic', default_value='/scan'),
        DeclareLaunchArgument('image_topic', default_value='/camera/image_raw'),
        DeclareLaunchArgument('cmd_vel_topic', default_value='/cmd_vel',
                              description='Topic the Gazebo diff-drive plugin listens on'),
    ]

    safety = Node(
        package='pde4430_tools', executable='cmd_vel_safety', name='cmd_vel_safety',
        parameters=[params, use_sim_time],
        remappings=[('cmd_vel', LaunchConfiguration('cmd_vel_topic'))],
        output='screen',
    )
    scan_monitor = Node(
        package='pde4430_tools', executable='scan_monitor', name='scan_monitor',
        parameters=[params, use_sim_time],
        remappings=[('scan', LaunchConfiguration('scan_topic'))],
        output='screen',
    )
    strip_detector = Node(
        package='pde4430_tools', executable='strip_detector', name='strip_detector',
        parameters=[params, use_sim_time],
        remappings=[('image', LaunchConfiguration('image_topic'))],
        output='screen',
    )
    # Optional Gazebo Harmonic <-> ROS bridge (only if your robot launch doesn't start one).
    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge', name='gz_bridge',
        parameters=[{'config_file': LaunchConfiguration('bridge_config')}, use_sim_time],
        condition=IfCondition(LaunchConfiguration('start_bridge')),
        output='screen',
    )
    rviz = Node(
        package='rviz2', executable='rviz2', name='rviz2',
        arguments=['-d', os.path.join(share, 'rviz', 'tools.rviz')],
        parameters=[use_sim_time],
        condition=IfCondition(LaunchConfiguration('use_rviz')),
    )

    return LaunchDescription(args + [bridge, safety, scan_monitor, strip_detector, rviz])
