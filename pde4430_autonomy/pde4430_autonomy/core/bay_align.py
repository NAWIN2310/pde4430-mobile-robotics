"""Correct the bay's sideways position from lidar returns off its side walls.

Wheel odometry slips a little while pushing the heavy sphere, and the camera cannot
see the strip past it, so by the time the sphere reaches the bay the robot's idea of
where the opening is can be ~0.5 m off along the strip. The lidar (0.46 m high) sees
the bay walls (0.5 m high) directly, though: while the robot pushes along the front of
the bay, a side wall is right beside it.

The side walls run along the bay normal from the strip line (depth 0) to the back wall
(depth ~1.3), with faces at +-0.50 m (inside) and +-0.55 m (outside) from the centre
line. Returns in that depth band near either face give the lateral error directly:
    error = measured lateral position - nearest face position
The median error over all such returns is how far the bay really is from where it is
believed to be, along the strip.
"""

import math

from .geometry import dot

INNER, OUTER = 0.50, 0.55     # side wall faces, lateral distance from the bay centre line


def lateral_offset(points, bay, robot=None, depth_range=(0.10, 1.25), band=0.25, min_points=8):
    """Median lateral error (m, along bay.axis) of side-wall returns, or None.

    points: lidar returns in the odom frame [(x, y), ...]
    bay:    object with cx, cy, nx, ny and an `axis` (unit vector along the strip)
    robot:  robot (x, y) in odom. A robot outside a wall sees its outside face, one between
            the walls sees the inside face. Without it, the nearer face is assumed (can be
            off by the 0.05 m wall thickness).
    band:   how far from a wall face a return may be and still count as that wall
    """
    robot_lat = None
    if robot is not None:
        robot_lat = dot((robot[0] - bay.cx, robot[1] - bay.cy), bay.axis)
    ax = bay.axis
    errors = []
    for px, py in points:
        rel = (px - bay.cx, py - bay.cy)
        depth = dot(rel, (bay.nx, bay.ny))
        if not depth_range[0] <= depth <= depth_range[1]:
            continue
        lat = dot(rel, ax)
        side = 1.0 if lat >= 0 else -1.0
        e_in, e_out = lat - side * INNER, lat - side * OUTER
        if robot_lat is not None:
            err = e_out if robot_lat * side > (INNER + OUTER) / 2 else e_in
        else:
            err = e_in if abs(e_in) < abs(e_out) else e_out
        if abs(err) <= band:
            errors.append(err)
    if len(errors) < min_points:
        return None
    errors.sort()
    return errors[len(errors) // 2]


def scan_to_points(pose, ranges, angle_min, angle_inc, lidar_x=-0.10, r_min=0.12, r_max=4.0,
                   step=2):
    """LaserScan ranges -> odom-frame points (every `step`-th beam)."""
    x, y, th = pose
    lx = x + lidar_x * math.cos(th)
    ly = y + lidar_x * math.sin(th)
    out = []
    for i in range(0, len(ranges), step):
        r = ranges[i]
        if not (r_min <= r <= r_max) or math.isnan(r):
            continue
        a = th + angle_min + i * angle_inc
        out.append((lx + r * math.cos(a), ly + r * math.sin(a)))
    return out
