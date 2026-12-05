# 5-minute video plan

Record with a screen recorder (e.g. OBS or SimpleScreenRecorder), voice-over live or
added afterwards. Keep Gazebo, RViz and the teleop terminal visible together.
Target timings in brackets.

## 1. Introduction (0:00–0:30)
* Name, module, and the task in one sentence: push three different objects into a
  three-walled bay through a 1 m opening.
* Show the world in Gazebo: the bay, the yellow strip, the three objects and the obstacles.

## 2. Robot design (0:30–1:20)
* Show `docs/robot_design.png` and the robot in Gazebo.
* Footprint 0.494 × 0.467 m fits the start pad.
* V-plough: centres round objects. Low edge stops the small sphere slipping under it.
  Pushing low keeps the cylinder from tipping.
* Sensors: lidar below the bay-wall height, camera pitched down to see the floor strip.

## 3. Architecture (1:20–2:00)
* Show the flow diagram from the README and the live RQT graph.
* One sentence per package. Emphasise that `cmd_vel_safety` is the only node that
  drives the wheels, and that the logic lives in ROS-free `core/` modules with tests.

## 4. Teleoperation demo (2:00–3:00)
* Launch `sim.launch.py`, start `teleop_keyboard`.
* Drive and point out the status line (sector distances, strip offset), the RViz sector
  arcs and the strip debug image.
* Push the **large sphere** through the opening and into the bay. Show precision mode,
  and the e-stop once.
* Briefly push the small sphere or cylinder to show the V centring it.

## 5. Autonomy demo (3:00–4:20)
* `sim.launch.py autonomy:=true`, then press `1` and `m`.
* While it runs, narrate the states shown in teleop and in RViz (world model markers,
  planned route and push legs): search → plan → approach → align → push leg 1 → back off
  → leg 2 → done.
* Mention that only the camera, lidar and wheel odometry are used. No ground-truth topics.
* If time allows, speed the recording up 2–4× during the long drives, and say so.

## 6. Testing, limitations, git (4:20–5:00)
* Show a test run (`pytest`) and the integration test output.
* Be honest about the limitations: no obstacle mapping, the delivery order matters, and
  the robot stops and hands over when blocked.
* Show `git log --graph --oneline` with the feature branches.
