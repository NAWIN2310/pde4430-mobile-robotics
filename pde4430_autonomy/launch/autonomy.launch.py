"""Perception + autonomy: object_detector, world_model and push_controller.

Started by `ros2 launch pde4430_robot sim.launch.py autonomy:=true`, or on its own
after the simulation and tools are running:
    ros2 launch pde4430_autonomy autonomy.launch.py
"""

from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    sim_time = {'use_sim_time': True}
    perception_params = PathJoinSubstitution(
        [FindPackageShare('pde4430_perception'), 'config', 'perception.yaml'])
    autonomy_params = PathJoinSubstitution(
        [FindPackageShare('pde4430_autonomy'), 'config', 'autonomy.yaml'])

    detector = Node(
        package='pde4430_perception', executable='object_detector', name='object_detector',
        parameters=[perception_params, sim_time],
        remappings=[('image', '/camera/image_raw'), ('camera_info', '/camera/camera_info')],
        output='screen',
    )
    world_model = Node(
        package='pde4430_autonomy', executable='world_model', name='world_model',
        parameters=[autonomy_params, sim_time], output='screen',
    )
    controller = Node(
        package='pde4430_autonomy', executable='push_controller', name='push_controller',
        parameters=[autonomy_params, sim_time], output='screen',
    )
    return LaunchDescription([detector, world_model, controller])
