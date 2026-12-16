# PDE4430 Mobile Robotics: pusher_bot

A differential-drive robot with a pusher plate and two crab claws that moves a large
sphere, a small sphere and an upright cylinder through the opening of the loading bay in the
`assessment_bay` world (ROS 2 Jazzy, Gazebo Harmonic).

It can be driven by keyboard teleoperation with live sensor feedback, or switched into an
autonomous mode. In autonomous mode it finds the objects and the bay with its camera,
remembers them in the odometry frame, plans straight pushes and delivers a chosen object.

**Video:** _add your link here_

---

## Contents

1. [Quick start](#1-quick-start)
2. [Robot design (approach)](#2-robot-design-approach)
3. [Software architecture](#3-software-architecture)
4. [Perception](#4-perception)
5. [Autonomy strategy](#5-autonomy-strategy)
6. [Safety features](#6-safety-features)
7. [Third-party nodes used](#7-third-party-nodes-used)
8. [Testing](#8-testing)
9. [Tuning and known limitations](#9-tuning-and-known-limitations)
10. [Repository layout and git workflow](#10-repository-layout-and-git-workflow)

---

## 1. Quick start

### Requirements

* Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic
* `sudo apt install ros-jazzy-ros-gz ros-jazzy-xacro ros-jazzy-robot-state-publisher python3-opencv`
* The world package [`assessment_bay`](https://github.com/sameerkishore/ros2_assessment_world) in the same workspace

### Build

```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/sameerkishore/ros2_assessment_world.git
git clone <this repository> pde4430
cd ~/ros2_ws
colcon build --symlink-install
source install/setup.bash
```

### Run: teleoperation

```bash
# Terminal 1: world + robot + bridge + safety filter + sensor monitors + RViz
ros2 launch pde4430_robot sim.launch.py            # add render_engine:=ogre2 on native Ubuntu

# Terminal 2: keyboard driving (needs its own terminal)
ros2 run pde4430_tools teleop_keyboard
```

```
   q   w   e        w/x forward/back, a/d rotate, q/e/z/c arcs, s/SPACE stop
   a   s   d        +/- linear speed, ]/[ angular speed, p precision mode (30 %)
   z   x   c        b toggle E-STOP, Ctrl-C quit (robot stops)
   1/2/3 target large sphere / small sphere / cylinder, m start/stop autonomy
   o/g/h/f claws open / grip / hug (guide, for the large sphere) / fold
   k/u     large sphere: fingertips curl round it (cage) / straighten to let go (unhook)
```

The teleop status line shows the commanded speed, the closest lidar return in each
direction, the strip detector's offset and the autonomy state.

### Run: autonomous delivery

```bash
ros2 launch pde4430_robot sim.launch.py autonomy:=true
ros2 run pde4430_tools teleop_keyboard     # press 1, 2 or 3 to choose, then m
```

Without teleop:

```bash
ros2 topic pub --once /autonomy/target std_msgs/String "data: large_sphere"
ros2 topic pub --once /autonomy/enable std_msgs/Bool "data: true"
ros2 topic echo /autonomy/status
```

Any movement key takes control back immediately. Deliver the large sphere first (see §5).

Reset the objects without restarting Gazebo:
`ros2 launch assessment_bay spawn_objects.launch.py`, then
`ros2 topic pub --once /world_model/reset std_msgs/msg/Empty`.

---

## 2. Robot design (approach)

![Claw modes](docs/claw_states.png)

| Requirement from the task | Design choice |
|---|---|
| Fit in 0.5 × 0.5 m at spawn | Claws and fingertips folded at spawn: footprint 0.493 × 0.454 m, computed from the URDF by forward kinematics (`docs/make_claw_figure.py`). The claws swing out only after spawning. |
| Move the 0.6 m large sphere through a 1.0 m opening | A narrow, tall pusher plate (0.01–0.40 m) pushes the sphere at and above its equator, so it is not lifted over the robot. An earlier low V-plough pushed below the equator and the ball flew over it in testing. The sphere is light (1 kg) and grippy (mu 0.8), so the claws and fingertips are also 0.40 m tall: when they only reached its equator (0.31 m) it could roll up and over them; above the equator the contact pushes it down onto the floor. In *guide* mode the claws run along the sphere's sides with 2 cm of play. The claws only reach 0.36 m ahead, though, and the sphere's widest point is 0.45 m ahead, so in Gazebo it could still roll forward out of them when the robot slowed or turned. Each claw therefore has a **fingertip** on a second hinge: in *cage* mode the fingertips curl round the **front** of the sphere and stop about 1 cm short of it (6 cm in front of its widest point), so it sits loosely in a cage of claws, plate and fingertips. A first version curled the fingertips past contact to press it onto the plate; the light, grippy sphere was squeezed and squirted out sideways, so the fingertips are a barrier, never a clamp. Contact only: nothing is attached. 0.40 m is also the limit: the camera looks over the folded claws, and taller claws would hide too much of the floor ahead. |
| Also handle a 0.2 m sphere and an upright 0.4 m cylinder | In *grip* mode the claws close past the object's centre and hold it against the plate. Their torque is capped at 3 N·m (about 12 N at the contact), so they squeeze gently. The plate starts 0.01 m above the floor, so the small sphere cannot pass under it. The push on the cylinder acts at about 0.17 m, below its centre of mass (0.2 m), so it does not tip: tipping needs μ·h > r. |
| Objects are moved by contact only | Claws are ordinary revolute joints driven by Gazebo's `JointPositionController`. Nothing is attached or teleported. |
| Drive around obstacles | Claws *fold* into a compact V while driving, *open* (0.76 m mouth) only when lined up behind an object. |
| Know which way it faces | IMU (gyro) on the chassis. Wheel odometry alone drifted about 45° in a minute of searching (the wheels slip when spinning on the spot), which sent a push across the arena; the gyro measures the turn directly. |
| See the bay walls with a laser | 2D lidar at 0.46 m: below the 0.5 m bay walls, above the claws (0.31 m). A camera pole behind it hides only the rear 28°, so the scan covers ±166°. |
| See the floor strip and objects | Camera at 0.58 m pitched 29° down (640 × 480, 69° HFOV). |
| Drive precisely while pushing | Differential drive (wheel separation 0.33 m, radius 0.05 m). Two ball casters, with the centre of mass close to the axle. |

**Claw modes** (joint angle, 0 = folded):

| Mode | Angle | Used for |
|---|---|---|
| fold | 0.00 rad | Driving around (compact) |
| open | 1.60 rad | Lined up behind an object, about to push |
| grip | 0.10 rad | Holding the small sphere or the cylinder |
| guide | 1.33 rad | Hugging the large sphere's sides while pushing |
| release | 0.90 rad | Letting go of a small object inside the bay (fits between the walls) |
| cage | 1.33 rad + fingertips 3.68 rad | Large sphere: fingertips curled round its front (1 cm clear of it) while pushing and turning |
| unhook | 1.33 rad + fingertips 3.35 rad | Large sphere: fingertips nearly straight to let go inside the bay (0.39 m reach, 11 cm from the walls, 3.8 cm clear of the sphere) |

The fingertips (joint 0 = folded back along the outside of the claw) stay folded in every
other mode, so the robot still fits the start pad at spawn (0.493 m × 0.454 m). Unfolding
them sweeps 0.58 m out to the side, so autonomy only does it with room on both sides
(lidar) and folds them again only once it has reversed clear of the bay.

The robot is defined in [`pde4430_robot/urdf/pusher_bot.urdf.xacro`](pde4430_robot/urdf/pusher_bot.urdf.xacro).
Every link has collision and inertial properties. Sensors and the drive use the
Gazebo Harmonic systems `DiffDrive`, `JointStatePublisher`, `JointPositionController` (claws and fingertips),
`gpu_lidar` and `camera`.

---

## 3. Software architecture

Six packages, each with one responsibility:

| Package | Type | Responsibility |
|---|---|---|
| `pde4430_interfaces` | ament_cmake | Custom messages |
| `pde4430_robot` | ament_cmake | URDF, ros_gz bridge configuration, simulation launch |
| `pde4430_tools` | ament_python | Teleoperation, safety filter, gripper controller, lidar monitor, strip detector, RViz config |
| `pde4430_perception` | ament_python | Camera model, object and strip localisation |
| `pde4430_autonomy` | ament_python | World model, push state machine, push controller |
| `integration_test/` | scripts | Closed-loop test of all nodes without ROS (§8) |

All algorithmic code lives in `core/` sub-packages that do not import ROS. The nodes are
thin wrappers that convert messages and parameters. This keeps the logic unit-testable
and the nodes readable.

### Information flow

```mermaid
flowchart LR
    subgraph Gazebo[Gazebo Harmonic]
        DD[DiffDrive]
        LID[gpu_lidar]
        CAM[camera]
    end
    BR[ros_gz_bridge]
    DD <--> BR
    LID --> BR
    CAM --> BR

    BR -- /scan --> SM[scan_monitor]
    BR -- /camera/image_raw --> SD[strip_detector]
    BR -- /camera/image_raw<br>/camera/camera_info --> OD[object_detector]
    BR -- /wheel_odom<br>/imu --> OF[odom_fusion]
    OF -- /odom, TF --> WM[world_model]
    OF -- /odom --> PC[push_controller]

    SM -- /scan_summary --> SAF[cmd_vel_safety]
    SM -- /scan_summary --> PC
    SM -- /scan_summary --> TEL[teleop_keyboard]
    SM -- /scan_markers --> RV[RViz]
    SD -- /strip_detection --> TEL
    OD -- /detections --> WM
    WM -- /world_model --> PC
    WM -- /world_model/markers --> RV
    PC -- /autonomy/status --> TEL
    PC -- /autonomy/plan --> RV
    TEL -- /autonomy/enable<br>/autonomy/target --> PC
    TEL -- /cmd_vel_in --> SAF
    TEL -- /estop --> SAF
    PC -- /cmd_vel_auto --> SAF
    SAF -- /cmd_vel --> BR
```

`cmd_vel_safety` is the only node that publishes `/cmd_vel`. Teleop and autonomy both
go through it, and a non-zero teleop command always wins.

<!-- Add the RQT graph from the running system: ros2 run rqt_graph rqt_graph -> save as docs/rqt_graph.png -->
![RQT graph](docs/rqt_graph.png)

### Nodes

| Node | Package | Subscribes | Publishes | Role |
|---|---|---|---|---|
| `teleop_keyboard` | tools | `scan_summary`, `strip_detection`, `autonomy/status`, `gripper/state` | `cmd_vel_in`, `estop`, `autonomy/enable`, `autonomy/target`, `gripper/command` | Sticky-key driving, speed scaling, precision mode, e-stop, autonomy control, live status line |
| `cmd_vel_safety` | tools | `cmd_vel_in`, `cmd_vel_auto`, `estop`, `scan_summary` | `cmd_vel` | Picks the command source (teleop over autonomy), clamps speed, ramps acceleration, watchdog, e-stop, optional front slowdown |
| `odom_fusion` | tools | `wheel_odom`, `imu` | `odom`, TF `odom → base_footprint` | Wheel distance + gyro heading, so wheel slip while spinning does not turn the map |
| `gripper_controller` | tools | `gripper/command` | `claw_left/cmd_pos`, `claw_right/cmd_pos`, `finger_left/cmd_pos`, `finger_right/cmd_pos`, `gripper/state` | Turns a claw mode (fold/open/grip/guide/release/cage/unhook) into claw and fingertip targets, ramped so nothing swings fast; re-sends them at 2 Hz |
| `scan_monitor` | tools | `scan` | `scan_summary`, `scan_markers` | Closest return per sector (front/left/right/rear); colour-coded arcs in RViz |
| `strip_detector` | tools | `image` | `strip_detection`, `strip_debug_image`, `strip_mask` | Yellow strip: image offset, size and angle, for steering and display. HSV thresholds can be tuned live |
| `object_detector` | perception | `image`, `camera_info` | `detections`, `detections/debug_image` | All three objects and the strip, located in metres in `base_footprint` |
| `world_model` | autonomy | `detections`, `odom`, `world_model/reset` | `world_model`, `world_model/markers` | Smoothed object and bay positions in `odom` |
| `push_controller` | autonomy | `odom`, `world_model`, `scan_summary`, `scan`, `autonomy/enable`, `autonomy/target` | `cmd_vel_auto`, `autonomy/status`, `autonomy/plan`, `gripper/command` | Runs the push state machine |

### Custom messages (`pde4430_interfaces`)

| Message | Fields | Used for |
|---|---|---|
| `StripDetection` | `header`, `detected`, `offset` (−1…1), `area_fraction`, `bottom_fraction`, `angle` | Image-space strip information for the teleop display |
| `ScanSummary` | `header`, `front_min`, `left_min`, `right_min`, `rear_min`, `nearest_range`, `nearest_angle` | Compact obstacle information for safety, autonomy and display |
| `Detection` | `label`, `reliable`, `x`, `y`, `yaw`, `range`, `bearing`, `area_fraction`, `last_seen` | One located object or landmark |
| `DetectionArray` | `header`, `detections[]` | Detector output (`base_footprint`) and world model (`odom`) |

Standard messages are used for everything else: `geometry_msgs/Twist`, `std_msgs/Bool`,
`std_msgs/String`, `nav_msgs/Odometry`, `sensor_msgs/LaserScan`, `Image`, `CameraInfo`,
and `visualization_msgs/MarkerArray`.

### Frames

`odom → base_footprint` comes from `odom_fusion`: distance from the DiffDrive wheel
odometry (`/wheel_odom`), heading from integrating the IMU gyro (`/imu`). `base_footprint
→ base_link → {wheels, pusher, left_claw, right_claw, lidar_link, camera_link → camera_optical_frame}` comes from
`robot_state_publisher`. The world model and all plans are in `odom`.

---

## 4. Perception

Each object has a unique colour: blue large sphere, red small sphere, green cylinder,
yellow strip. The grey obstacles and the light-blue start pad are rejected by the
saturation threshold.

1. **Segmentation.** Each target is found with an HSV threshold, a morphological
   open/close and the largest contour. Red wraps around hue 0, which is handled by
   allowing `h_low > h_high`.
2. **Objects: size from silhouette.** The object's radius is known, so its distance
   follows from how wide it looks. For a sphere, the two silhouette rays on the widest
   image row are tangent to it. The angle between them is 2α, with sin α = r / d, and the
   centre lies on their bisector. For an upright cylinder, the horizontal bearings of its
   two edges give the same relation. This still works when the top of the large sphere
   is above the image, which is the normal case because the camera is lower than the
   sphere.
3. **Strip: ground projection.** The strip lies on the floor, so every contour pixel is
   projected onto the ground plane using the camera height and pitch. A principal-axis fit
   gives the strip centre and direction in metres. The estimate is marked reliable only if
   the projected length is close to the known 1 m, i.e. the whole strip is in view.
4. Estimates cut off by the image edge are flagged `reliable = false` and ignored by the
   world model.

Synthetic-image tests (`pde4430_perception/test`) render the objects with the robot's
real camera geometry. Positions are recovered within 8 % of range for 0.75–3 m, and the
strip within 5 cm and 3°.

![Synthetic camera frame from the integration test](docs/synthetic_camera_debug.png)
_Synthetic frame from the integration test (not Gazebo): the cylinder and strip are
located about 5 m away. The light-blue start pad and the dark plough of the earlier design are correctly ignored._

---

## 5. Autonomy strategy

![Push strategy](docs/bay_strategy.png)

**Why straight legs:** the brief marks efficiency by the number of corrections, and the
large sphere has only 0.2 m clearance each side of the opening. The robot therefore makes
at most two straight pushes:

1. **Leg 1:** object → **stage point** 0.9 m in front of the opening, on the object's slot
   line. This leg is skipped if the object is already lined up.
2. **Leg 2:** stage point → the object's **slot** in the bay, straight along the bay normal.

**Slots:** large sphere first, at the back wall on the centre line (0.88 m deep); then the
small sphere and the cylinder side by side in front of it (0.35 m deep, ±0.19 m). All three
sit completely past the strip. The layout was chosen so that **delivering the small objects
can never disturb the large sphere**: placing the robot at each small slot in the URDF
geometry, every part of it (body, claws gripping, opening to let go, folding) stays at
least 8.9 cm from the large sphere, even if the sphere settled 8 cm off centre, and 9.5 cm
from the bay walls. (With the first layout, 0.82 m / 0.40 m, the inner claw opening to let
go of the small sphere reached 2 cm into the large sphere.) The large sphere must go
first: once small objects are in the front row, there is no room for it to pass them.

**Why odometry during pushes, not visual servoing:** the 0.6 m sphere fills the camera
view while it is being pushed. The push line is planned from camera observations
beforehand. The push then follows that line on wheel odometry with cross-track correction,
and the object's new position is predicted from the gripper geometry. The claws switch
mode with the state: folded while driving, open when lined up, grip (small objects) or
cage (large sphere) while pushing and turning, release/unhook to let go before reversing,
and folded only once the claws and fingertips are clear.

### State machine

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> PLAN: enable
    PLAN --> SEARCH: object or bay unknown
    SEARCH --> PLAN: both found
    SEARCH --> FAILED: all lookouts visited
    PLAN --> DONE: already in bay
    PLAN --> FAILED: another object on the push path
    PLAN --> APPROACH: legs planned
    APPROACH --> APPROACH: new object on route, re-route
    APPROACH --> BLOCKED: lidar obstacle less than 0.35 m
    APPROACH --> ALIGN: at pre-push pose
    ALIGN --> PLAN: estimate moved more than 0.15 m (replan)
    ALIGN --> FAILED: object on push path
    ALIGN --> PUSH: aligned
    PUSH --> BACK_OFF: leg complete / object slipped
    PUSH --> BLOCKED: wall less than 0.15 m
    BACK_OFF --> APPROACH: next leg
    BACK_OFF --> PLAN: after a slip
    BACK_OFF --> DONE: last leg
```

* **APPROACH** drives to a pre-push pose 0.25 m behind the object. It goes around the
  object and any other known object, adding waypoints where a straight path would pass
  too close.
* **ALIGN** turns to the push heading and then checks the plan against the latest
  observation. Facing the push line, the camera can also see whether anything else is
  in the way.
* **SEARCH** spins a full turn. If something is still missing, it drives to a lookout
  point (1.7 m ahead, or 3.2 m ahead and 1.8 m to either side, relative to the start)
  and spins again.
* Autonomy switches itself off on DONE, BLOCKED or FAILED, and the reason is shown in teleop.

What the robot does **not** use: Gazebo pose topics, set-pose services or attachments.
Only the camera, lidar, IMU and wheel odometry are used. Objects move only by contact with the pusher plate and claws.

---

## 6. Safety features

* **Single command gate.** Only `cmd_vel_safety` drives the wheels. It clamps speed
  (0.3 m/s, 1.2 rad/s) and limits acceleration (0.4 m/s² up, 0.8 m/s² down). Gentle
  starts keep spheres seated against the pusher.
* **Watchdog.** If no command arrives within 0.5 s (teleop closed, node crashed), the
  robot ramps to a stop.
* **E-stop.** The `b` key stops the robot immediately, bypassing the ramp, until released.
  The robot never resumes moving on release.
* **Operator override.** A non-zero teleop command beats autonomy, and any movement key
  switches autonomy off.
* **Autonomy guards.** It stops for lidar obstacles during approach and for wall contact
  during pushes. It refuses to push when another object is on the path, and treats
  missing lidar data (more than 1 s old) as blocked. It never drives through a known object.
* **Input validation.** HSV parameters are range-checked. NaN or infinite velocities
  become 0. Unknown targets and unsupported image encodings are rejected with an error.

---

## 7. Third-party nodes used

| Node | What it gives | Why it fits |
|---|---|---|
| `ros_gz_bridge/parameter_bridge` | Converts Gazebo transport messages to ROS 2 (`cmd_vel`, `wheel_odom`, `imu`, `joint_states`, `scan`, camera, claw commands, `clock`) | Gazebo Harmonic does not speak ROS; the bridge is the standard connection. Ground-truth pose topics are deliberately **not** bridged. |
| `ros_gz_sim/create` | Spawns the URDF from `robot_description` | The world package's documented spawn method |
| `robot_state_publisher` | TF for the robot's links from the URDF and joint states | Needed for RViz and for sensor frames |
| `rviz2` | Shows the scan, sector arcs, world model, plan and camera debug images outside Gazebo | Standard visualisation; the config is in `pde4430_tools/rviz/tools.rviz` |
| `rqt_reconfigure`, `rqt_image_view`, `rqt_graph` (optional) | Live HSV tuning, image viewing, graph | Tuning colour thresholds under Gazebo lighting |

No navigation stack is used: the task needs straight, precisely aligned pushes rather
than general path planning, and a small state machine is easier to explain, test and tune.

---

## 8. Testing

| Level | What | How to run |
|---|---|---|
| Unit | Velocity ramps and command selection, scan sectors, strip detection (25 tests) | `cd pde4430_tools && python3 -m pytest test` |
| Unit | Camera model; object and strip localisation on images rendered with the robot's camera geometry (23 tests) | `cd pde4430_perception && python3 -m pytest test` |
| Logic simulation | World model and push state machine in a 2D kinematic simulator with a pusher contact model, camera field-of-view visibility, detection noise, the world's pillars and the claw-mode sequence (82 tests) | `cd pde4430_autonomy && python3 -m pytest test` |
| Integration | All nodes' real callbacks in a closed loop with fake rclpy, rendered camera images and ray-cast lidar | `python3 integration_test/run_integration.py large_sphere` |
| Gazebo | Full system | §1 |

Logic-simulation results over 100 random layouts, with 3 cm detection noise:

* One object at a time: every object was delivered in all 100 layouts, with 0 corrections.
* All three in sequence (large sphere first): all three delivered in 76 of 100. The rest
  stop safely with BLOCKED or FAILED when one object lies on another's push path. In 30
  further layouts, the robot never drove into an object and never looped.

These tests check the logic, not physics. Friction, rolling and contact dynamics are
only tested in Gazebo.

---

## 9. Tuning and known limitations

**Tuning in Gazebo**

* Colour thresholds: `ros2 run rqt_reconfigure rqt_reconfigure` while watching
  `/detections/debug_image`. If detection is patchy under Gazebo lighting, lower `s_low`
  and `v_low` before widening the hue band. Copy the final values into
  `pde4430_perception/config/perception.yaml`.
* Seated offsets (`OBJECTS` in `push_fsm.py`): if the object sits at a different distance
  from the robot than predicted, adjust `seated`.
* Push speed: lower `push_speed` if spheres roll ahead of the pusher. Claw angles are parameters of
  `gripper_controller` in `pde4430_tools/config/tools.yaml`; the squeeze is limited by `claw_effort`
  in the URDF.

**Limitations**

* Obstacle avoidance uses only the lidar stop. The grey cylinders are not mapped, so a
  route through them ends in BLOCKED and the operator takes over.
* Pillars are mapped from the raw lidar all the time (`core/pillars.py`): a short run of
  returns whose middle bulges towards the robot is a pillar candidate (walls are long or
  straight, inside corners bulge away), within 3 m, and it is only mapped once seen in the
  same place in 3 scans. The first version, without the bulge test and the confirmation,
  mapped dozens of "pillars" along the arena walls in Gazebo (the lidar has 1 cm noise),
  which sent routes the wrong way. With the same noise in the closed-loop test, 8 of the
  9 pillars are mapped and at most one false one (the large sphere before the camera has
  placed it; the planner ignores pillars on top of known objects).
* The plan follows the bay. The push plan is made once, but the camera keeps refining the
  bay (the strip is seen best close up); while pushing, the rest of the plan moves with
  it. While driving into the bay, the lidar also measures the side walls (sideways) and
  the back wall either side of the large sphere (depth). In Gazebo the small sphere had
  been let go on the strip because of exactly this kind of error.
* Mapped pillar centres are estimates (~0.1 m off). When a route built on them still meets
  a pillar, the point where it was met is added to the map (it used to be ignored as
  "already known", so re-planning repeated the same route until the robot gave up), and if
  no route fits with the normal berth, one with 85 % of it is tried before asking for help.
  With pillar estimates 0.10-0.15 m off in the kinematic test, all three objects were
  delivered in 12/12 runs (before: 9/12, stuck 4 times). In Gazebo the cylinder had
  stopped with "no clear route to the pre-push pose".
* Look before declaring success: after backing out of the bay the robot stands for 2.5 s
  and checks with the camera that the object really is in place; if not, it pushes again
  (straight down its slot line). The large sphere must be at least 0.75 m deep to count,
  so the front row stays free for the small objects; the planner refuses to place a small
  object where it would touch the large sphere.
* The small objects' places in the bay are 0.19 m either side of the centre line (was
  0.22 m): with the claws the robot reaches 0.41 m from the centre line, leaving ~9 cm to
  the bay walls, which it scraped in Gazebo. While driving into the bay the lidar wall
  check also slides the line sideways onto the real opening.
* If a pillar the lidar has seen lies on the push line, the planner first tries other
  turning points in front of the opening (0.9, 0.6, 1.3, 1.7 m), then pushes the object
  round the pillar through a side-step point (3 legs) instead of giving up. In Gazebo the
  cylinder used to stop with "push path blocked by an obstacle".
* Pushing the heavy sphere makes the wheels slip, so odometry over-reads distance and the
  plan drifts sideways relative to the bay (the camera cannot see the strip past the
  sphere). While pushing along the front of the bay, `push_controller` checks the bay's
  side wall with the raw lidar (`core/bay_align.py`) and moves the rest of the plan by the
  measured error. In the closed-loop test with 20 % slip this takes the sphere from 0.45 m
  off (against the wall) to 0.09 m from the slot centre.
* Dead reckoning still drifts slowly (gyro heading is good; distance comes from the
  wheels). Re-observing the bay before the final push limits the effect, but long
  missions accumulate error.
* Delivery order matters (large sphere first), and blocked push paths are reported, not
  solved.
* Lookout points assume the 8 m arena described in the brief.

---

## 10. Repository layout and git workflow

```
pde4430_interfaces/   custom messages
pde4430_robot/        urdf/, config/bridge.yaml, launch/sim.launch.py
pde4430_tools/        teleop, safety, scan monitor, strip detector, RViz config, tests
pde4430_perception/   camera model, object/strip localisation, object_detector, tests
pde4430_autonomy/     world model, controllers, push state machine, nodes, tests
integration_test/     fake-rclpy closed-loop test
docs/                 figures (make_figures.py regenerates them), video plan
```

Development used feature branches merged with `--no-ff`, so the history shows each strand
of work: `feature/perception` (camera localisation) and `feature/autonomy` (world model
and state machine), alongside work on `main` for the robot and tools. See `git log --graph`.
