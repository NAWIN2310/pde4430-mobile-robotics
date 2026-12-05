cmake_minimum_required(VERSION 3.8)
project(pde4430_robot)

find_package(ament_cmake REQUIRED)

# Data-only package: install the robot model, bridge config and launch files.
install(DIRECTORY urdf config launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
