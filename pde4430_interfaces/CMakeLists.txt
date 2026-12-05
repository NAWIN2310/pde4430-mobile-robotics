cmake_minimum_required(VERSION 3.8)
project(pde4430_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)

# Custom messages used by the pde4430_tools nodes.
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/StripDetection.msg"
  "msg/ScanSummary.msg"
  "msg/Detection.msg"
  "msg/DetectionArray.msg"
  DEPENDENCIES std_msgs builtin_interfaces
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
