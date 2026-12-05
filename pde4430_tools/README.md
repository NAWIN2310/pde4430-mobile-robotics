# pde4430_tools

Teleoperation and monitoring for pusher_bot:

* `teleop_keyboard`: keyboard driving, e-stop, autonomy control, live status line
* `cmd_vel_safety`: the only node publishing `/cmd_vel` (command selection, limits, ramps, watchdog, e-stop)
* `scan_monitor`: per-sector lidar summary and RViz markers
* `strip_detector`: yellow floor-strip detection in image space, with live HSV tuning

Launch: `launch/tools.launch.py` (normally started by `pde4430_robot/sim.launch.py`).
Parameters: `config/tools.yaml`. RViz: `rviz/tools.rviz`. Tests: `python3 -m pytest test`.

See the [main README](../README.md) for the architecture, topics and messages.
