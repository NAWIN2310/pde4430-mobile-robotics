from glob import glob

from setuptools import find_packages, setup

package_name = 'pde4430_tools'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Your Name',
    maintainer_email='you@example.com',
    description='Teleoperation, sensor monitoring and floor-strip detection for the PDE4430 robot.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'teleop_keyboard = pde4430_tools.teleop_keyboard:main',
            'cmd_vel_safety = pde4430_tools.cmd_vel_safety:main',
            'scan_monitor = pde4430_tools.scan_monitor:main',
            'strip_detector = pde4430_tools.strip_detector:main',
            'gripper_controller = pde4430_tools.gripper_controller:main',
            'odom_fusion = pde4430_tools.odom_fusion:main',
        ],
    },
)
