from glob import glob

from setuptools import find_packages, setup

package_name = 'pde4430_perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='PDE4430 Student',
    maintainer_email='student@example.com',
    description='Camera-based detection and localisation of the objects and the bay strip.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'object_detector = pde4430_perception.object_detector:main',
        ],
    },
)
