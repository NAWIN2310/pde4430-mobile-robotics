"""Start the assessment world, spawn pusher_bot, bridge its topics and start the support nodes.

    ros2 launch pde4430_robot sim.launch.py                 # world + robot + tools + RViz
    ros2 launch pde4430_robot sim.launch.py autonomy:=true  # also perception + autonomy
    ros2 launch pde4430_robot sim.launch.py render_engine:=ogre2 layout:=random

Then drive from a second terminal:
    ros2 run pde4430_tools teleop_keyboard
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

# The start pad is centred at (0, -2.6). The robot's footprint centre is 0.077 m ahead
# of base_footprint, so base_footprint is spawned 0.077 m behind the pad centre
# (robot faces +y, yaw 1.5708).
SPAWN = {'x': '0.0', 'y': '-2.677', 'z': '0.05', 'Y': '1.5708'}


def generate_launch_description():
    robot_share = FindPackageShare('pde4430_robot')
    urdf = PathJoinSubstitution([robot_share, 'urdf', 'pusher_bot.urdf.xacro'])
    robot_description = ParameterValue(Command(['xacro ', urdf]), value_type=str)
    use_sim_time = {'use_sim_time': True}

    args = [
        DeclareLaunchArgument('render_engine', default_value='ogre',
                              description='ogre (VMs) or ogre2 (native Ubuntu)'),
        DeclareLaunchArgument('layout', default_value='fixed', description='fixed or random'),
        DeclareLaunchArgument('seed', default_value='-1'),
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('tools', default_value='true',
                              description='Start safety filter, scan monitor, strip detector'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('autonomy', default_value='false',
                              description='Start object detector, world model, push controller'),
    ]

    world = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('assessment_bay'), 'launch', 'assessment_bay.launch.py'])),
        launch_arguments={
            'render_engine': LaunchConfiguration('render_engine'),
            'layout': LaunchConfiguration('layout'),
            'seed': LaunchConfiguration('seed'),
            'headless': LaunchConfiguration('headless'),
        }.items(),
    )

    robot_state_publisher = Node(
        package='robot_state_publisher', executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description}, use_sim_time],
        output='screen',
    )

    spawn = Node(
        package='ros_gz_sim', executable='create',
        arguments=['-topic', 'robot_description', '-name', 'pusher_bot',
                   '-x', SPAWN['x'], '-y', SPAWN['y'], '-z', SPAWN['z'], '-Y', SPAWN['Y']],
        output='screen',
    )

    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge', name='gz_bridge',
        parameters=[{'config_file': PathJoinSubstitution([robot_share, 'config', 'bridge.yaml'])},
                    use_sim_time],
        output='screen',
    )

    # Wheel odometry + IMU gyro -> /odom and the odom->base_footprint TF.
    odom_fusion = Node(
        package='pde4430_tools', executable='odom_fusion', name='odom_fusion',
        parameters=[use_sim_time], output='screen',
    )

    tools = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('pde4430_tools'), 'launch', 'tools.launch.py'])),
        launch_arguments={'use_rviz': LaunchConfiguration('rviz')}.items(),
        condition=IfCondition(LaunchConfiguration('tools')),
    )

    autonomy = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('pde4430_autonomy'), 'launch', 'autonomy.launch.py'])),
        condition=IfCondition(LaunchConfiguration('autonomy')),
    )

    # Give Gazebo a few seconds to load the world before spawning and starting nodes.
    delayed = TimerAction(period=3.0, actions=[spawn, tools, autonomy])

    return LaunchDescription(args + [world, robot_state_publisher, bridge, odom_fusion, delayed])
