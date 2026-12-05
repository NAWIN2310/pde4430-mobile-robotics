# Result of looking for the coloured floor strip that marks the bay opening.
# Published by strip_detector on every processed camera frame.

std_msgs/Header header        # stamp/frame copied from the source image

bool detected                 # true if a strip region above the minimum area was found

# Horizontal position of the strip centroid in the image:
# -1.0 = left edge, 0.0 = centre, +1.0 = right edge. Steer toward 0 to centre on it.
float32 offset

# Fraction of the whole image covered by the strip (0..1). Grows as the robot approaches.
float32 area_fraction

# Lowest image row containing the strip, as a fraction of image height
# (0 = top, 1 = bottom). Close to 1 means the strip is just in front of the robot.
float32 bottom_fraction

# Angle of the strip's long axis relative to image horizontal, in radians (-pi/2..pi/2).
# Near 0 means the robot is facing the strip squarely.
float32 angle
