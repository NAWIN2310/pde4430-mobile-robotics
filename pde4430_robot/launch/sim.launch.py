"""Start the assessment world, spawn pusher_bot, bridge its topics and start the support nodes.

    ros2 launch pde4430_robot sim.launch.py                 # world + robot + tools + RViz
    ros2 launch pde4430_robot sim.launch.py autonomy:=true  # also perception + autonomy
    ros2 launch pde4430_robot sim.launch.py render_engine:=ogre2 layout:=random

Then drive from a second terminal:
    ros2 run pde4430_tools teleop_keyboard
"""

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            LogInfo, RegisterEventHandler, TimerAction)
from launch.event_handlers import OnProcessExit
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
SPAWN_TRIES = 15          # Gazebo can take 20 s+ to load on a cold start: keep trying
SPAWN_RETRY_S = 3.0


def spawn_robot(attempt=1):
    """ros_gz_sim create, retried until it succeeds.

    On a cold start (first launch after boot) Gazebo may not answer within create's
    timeout; create then exits with an error and the robot never appears. Each failed
    attempt starts another one SPAWN_RETRY_S later, up to SPAWN_TRIES.
    """
    node = Node(
        package='ros_gz_sim', executable='create', name=f'spawn_pusher_bot_{attempt}',
        arguments=['-topic', 'robot_description', '-name', 'pusher_bot',
                   '-x', SPAWN['x'], '-y', SPAWN['y'], '-z', SPAWN['z'], '-Y', SPAWN['Y']],
        output='screen',
    )

    def on_exit(event, _context):
        if event.returncode == 0:
            return [LogInfo(msg=f'pusher_bot spawned (attempt {attempt})')]
        if attempt >= SPAWN_TRIES:
            return [LogInfo(msg='pusher_bot: spawn failed every time: is Gazebo running?')]
        return [LogInfo(msg=f'pusher_bot spawn attempt {attempt} failed: retrying'),
                TimerAction(period=SPAWN_RETRY_S, actions=spawn_robot(attempt + 1))]

    return [RegisterEventHandler(OnProcessExit(target_action=node, on_exit=on_exit)), node]


def spawn_after_objects():
    """Spawn the robot only once the world's object spawner has added the cylinder.

    On a cold start the Gazebo window can still be loading when the robot is added; the
    window then misses it (the robot exists and runs, but is not drawn). The objects are
    added after the window is up, so waiting for them (+2 s) avoids that. Gives up waiting
    after 60 s and spawns anyway.
    """
    wait = ExecuteProcess(
        cmd=['bash', '-c',
             'for i in $(seq 60); do gz model --list 2>/dev/null | grep -q cylinder && break; '
             'sleep 1; done; sleep 2'],
        name='wait_for_world_objects', output='screen',
    )
    return [RegisterEventHandler(OnProcessExit(target_action=wait,
                                               on_exit=lambda *_: spawn_robot())), wait]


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

    # Give Gazebo a few seconds to load the world before starting nodes; the robot
    # itself is added once the world's objects are in (see spawn_after_objects).
    delayed = TimerAction(period=3.0, actions=spawn_after_objects() + [tools, autonomy])

    return LaunchDescription(args + [world, robot_state_publisher, bridge, odom_fusion, delayed])
