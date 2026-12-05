from glob import glob

from setuptools import find_packages, setup

package_name = 'pde4430_autonomy'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='PDE4430 Student',
    maintainer_email='student@example.com',
    description='World model and push state machine for autonomous delivery into the bay.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'world_model = pde4430_autonomy.world_model_node:main',
            'push_controller = pde4430_autonomy.push_controller:main',
        ],
    },
)
