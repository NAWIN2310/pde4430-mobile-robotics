# pde4430_tools

Teleoperation, sensor monitoring and floor-strip detection for the PDE4430 loading-bay robot.
Target: **ROS 2 Jazzy + Gazebo Harmonic** (the `assessment_bay` world).

Two packages:

| Package | Type | Contents |
|---|---|---|
| `pde4430_interfaces` | ament_cmake | Custom messages `StripDetection`, `ScanSummary` |
| `pde4430_tools` | ament_python | Four nodes, launch file, parameters, RViz config, unit tests |

## Architecture

```
COMMAND PATH
  keyboard -> teleop_keyboard --/cmd_vel_in (Twist)--> cmd_vel_safety --/cmd_vel--> [bridge] -> Gazebo diff drive
                    |                                      ^      ^
                    +-----------/estop (Bool)--------------+      |
                                                                  |
SENSING PATH                                                      |
  Gazebo lidar  --/scan-->  scan_monitor --/scan_summary (ScanSummary)--> cmd_vel_safety, teleop_keyboard
                                       \--/scan_markers (MarkerArray)--> RViz

  Gazebo camera --/camera/image_raw--> strip_detector --/strip_detection (StripDetection)--> teleop_keyboard
                                                     \--/strip_debug_image, /strip_mask--> RViz / rqt_image_view
```

`cmd_vel_safety` is the **only** node that publishes `/cmd_vel`. Any future autonomous
controller should publish to `/cmd_vel_in` (or a second input) so it gets the same
limits, ramps, watchdog and e-stop.

### Nodes

| Node | Subscribes | Publishes | Purpose |
|---|---|---|---|
| `teleop_keyboard` | `scan_summary`, `strip_detection` | `cmd_vel_in`, `estop` | Sticky-key driving, speed scaling, precision mode, e-stop; live status line with sector distances and strip offset |
| `cmd_vel_safety` | `cmd_vel_in`, `estop`, `scan_summary` | `cmd_vel` | Speed clamp, accel/decel ramps, 0.5 s command watchdog, e-stop, optional front slowdown |
| `scan_monitor` | `scan` | `scan_summary`, `scan_markers` | Closest range in front/left/right/rear sectors; coloured arcs in RViz (green / amber / red) |
| `strip_detector` | `image` | `strip_detection`, `strip_debug_image`, `strip_mask` | HSV threshold → largest contour → offset, size, distance proxy, angle of the yellow strip |

### Custom messages

`StripDetection`: `header`, `detected`, `offset` (−1 left … +1 right), `area_fraction`,
`bottom_fraction` (how low in the image = how close), `angle` (strip tilt; 0 = facing it squarely).

`ScanSummary`: `header`, `front_min`, `left_min`, `right_min`, `rear_min`, `nearest_range`, `nearest_angle`.

These are the inputs an autonomous "align with the bay opening" behaviour would need:
steer to drive `offset → 0` and `angle → 0`, use `bottom_fraction` to know when the strip
is reached, and use the lidar summary to keep away from walls and the grey obstacles.

### Design decisions

* **Smooth ramps** (default 0.4 m/s² accel): sudden starts make the spheres roll off the
  pusher, which costs repositioning moves (the brief marks efficiency on corrections).
* **Front slowdown off by default**: when pushing, the object is always close in front,
  so a lidar stop would block the task. It can be enabled for free driving.
* **Watchdog**: if teleop crashes or the terminal closes, the robot ramps to a stop.
* **ROI on the lower image**: the strip is on the floor; ignoring the top 40 % stops
  wall-level colours triggering detections.
* **No cv_bridge**: images are converted with NumPy (rgb8/bgr8), which avoids cv_bridge
  build/NumPy-version issues and keeps the dependency list short.
* **Logic separated from ROS** (`pde4430_tools/core/`): detection, scan maths and velocity
  limiting are pure Python, unit-tested without ROS (`pytest test/`).
* **No ground-truth topics** are used anywhere: everything comes from the robot's own
  camera and lidar.

### Third-party nodes used

| Node | Why |
|---|---|
| `ros_gz_bridge/parameter_bridge` | Gazebo Harmonic talks gz-transport, not ROS; the bridge converts `cmd_vel`, `scan`, camera, `odom`, `clock` |
| `rviz2` | Visualising the scan, sector markers, robot model and annotated camera image outside Gazebo |
| `rqt_reconfigure`, `rqt_image_view` (optional) | Live HSV tuning while watching the debug image |

## Requirements on your robot URDF

The topics in `config/gz_bridge.yaml` must match your URDF's Gazebo tags, e.g.:

```xml
<gazebo>
  <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
    <left_joint>left_wheel_joint</left_joint>
    <right_joint>right_wheel_joint</right_joint>
    <wheel_separation>0.36</wheel_separation>
    <wheel_radius>0.05</wheel_radius>
    <topic>/cmd_vel</topic>
    <odom_topic>/odom</odom_topic>
    <frame_id>odom</frame_id>
    <child_frame_id>base_link</child_frame_id>
  </plugin>
</gazebo>

<gazebo reference="lidar_link">
  <sensor name="lidar" type="gpu_lidar">
    <topic>/scan</topic>
    <gz_frame_id>lidar_link</gz_frame_id>   <!-- otherwise frame is "robot/base_link/lidar" -->
    <update_rate>10</update_rate>
    <lidar><scan><horizontal>
      <samples>360</samples><min_angle>-3.14159</min_angle><max_angle>3.14159</max_angle>
    </horizontal></scan><range><min>0.12</min><max>8.0</max></range></lidar>
  </sensor>
</gazebo>

<gazebo reference="camera_link">
  <sensor name="camera" type="camera">
    <topic>/camera/image_raw</topic>
    <gz_frame_id>camera_link</gz_frame_id>
    <update_rate>15</update_rate>
    <camera><horizontal_fov>1.2</horizontal_fov>
      <image><width>640</width><height>480</height><format>R8G8B8</format></image>
    </camera>
  </sensor>
</gazebo>
```

Sensors only publish if the Sensors system (`gz-sim-sensors-system`) is loaded. If
`gz topic -l` shows no `/scan` or camera topic, check whether `worlds/assessment_bay.sdf`
loads it. Don't edit the world for submission; ask your tutor if it's missing.

Tilt the camera down (about 20–30°) so the floor strip is in view while the pusher is near
an object. Mount the lidar above the pusher so it sees walls and obstacles, not the plough.

## Build

```bash
cd ~/ros2_ws/src     # alongside assessment_bay and your robot package
# copy pde4430_interfaces/ and pde4430_tools/ here
cd ~/ros2_ws
colcon build --packages-select pde4430_interfaces pde4430_tools
source install/setup.bash
```

## Run

```bash
# 1. World + your robot (your own launch file spawns the robot)
ros2 launch assessment_bay assessment_bay.launch.py

# 2. Support nodes (+ bridge if your robot launch doesn't start one)
ros2 launch pde4430_tools tools.launch.py start_bridge:=true

# 3. In its own terminal: keyboard teleop
ros2 run pde4430_tools teleop_keyboard
```

Launch arguments: `scan_topic`, `image_topic`, `cmd_vel_topic`, `use_rviz`, `use_sim_time`,
`start_bridge`, `bridge_config`, `params_file`.

### Teleop keys

```
   q   w   e        w/x forward/back, a/d rotate, q/e/z/c arcs
   a   s   d        s or SPACE stop
   z   x   c        +/- linear speed, ]/[ angular speed
                    p precision mode (30 %), b toggle E-STOP, Ctrl-C quit
```

### Tuning the strip detector

```bash
ros2 run rqt_image_view rqt_image_view /strip_debug_image   # or the RViz Image panel
ros2 run rqt_reconfigure rqt_reconfigure                     # adjust h_low/h_high/s_low/v_low...
ros2 topic echo /strip_detection
```

Gazebo lighting can darken the yellow; if detection is patchy, lower `s_low` / `v_low`
before widening the hue band. When it's right, copy the values into `config/tools.yaml`.

## Tests

```bash
cd ~/ros2_ws/src/pde4430_tools && python3 -m pytest test
# or: colcon test --packages-select pde4430_tools && colcon test-result --verbose
```
