# Compact summary of a LaserScan, split into sectors around the robot.
# Published by scan_monitor. Ranges are in metres; inf means nothing valid seen in that sector.

std_msgs/Header header        # stamp/frame copied from the source scan

float32 front_min             # closest return in the front sector
float32 left_min              # closest return in the left sector
float32 right_min             # closest return in the right sector
float32 rear_min              # closest return in the rear sector

float32 nearest_range         # closest valid return anywhere in the scan
float32 nearest_angle         # bearing of that return in the robot frame (rad, +ve = left)
