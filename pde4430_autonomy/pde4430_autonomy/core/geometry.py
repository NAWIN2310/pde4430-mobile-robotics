"""Small 2D geometry helpers. Poses are (x, y, theta) tuples; points are (x, y)."""

import math


def wrap(a: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """Yaw (rotation about z) of a quaternion."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def local_to_world(pose, px: float, py: float):
    """Point in the robot frame -> world (odom) frame."""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    return x + c * px - s * py, y + s * px + c * py


def world_to_local(pose, wx: float, wy: float):
    """Point in the world (odom) frame -> robot frame."""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    dx, dy = wx - x, wy - y
    return c * dx + s * dy, -s * dx + c * dy


def unit(dx: float, dy: float):
    n = math.hypot(dx, dy)
    if n < 1e-12:
        return 1.0, 0.0
    return dx / n, dy / n


def dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1]


def cross(a, b) -> float:
    """z component of a x b (positive if b is to the left of a)."""
    return a[0] * b[1] - a[1] * b[0]


def dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def point_segment_distance(p, a, b) -> float:
    """Shortest distance from point p to the segment a-b."""
    abx, aby = b[0] - a[0], b[1] - a[1]
    ab2 = abx * abx + aby * aby
    if ab2 < 1e-12:
        return dist(p, a)
    t = max(0.0, min(1.0, ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / ab2))
    return math.hypot(a[0] + t * abx - p[0], a[1] + t * aby - p[1])
