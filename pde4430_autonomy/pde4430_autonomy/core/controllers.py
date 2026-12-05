"""Motion controllers for a differential-drive robot. All return (v, w, ...) commands."""

import math

from .geometry import wrap


def rotate_to(theta: float, target: float, k: float = 2.0, w_max: float = 0.8,
              w_min: float = 0.12, tol: float = 0.03):
    """Turn on the spot to a heading. Returns (w, done)."""
    err = wrap(target - theta)
    if abs(err) <= tol:
        return 0.0, True
    w = max(w_min, min(w_max, k * abs(err)))
    return math.copysign(w, err), False


def drive_to(pose, target, v_max: float = 0.2, w_max: float = 0.8, k_w: float = 2.0,
             k_v: float = 1.0, tol: float = 0.05, turn_in_place: float = 0.5):
    """Go to a point: turn first if the heading error is large, then drive while steering.

    Returns (v, w, done).
    """
    x, y, th = pose
    dx, dy = target[0] - x, target[1] - y
    d = math.hypot(dx, dy)
    if d <= tol:
        return 0.0, 0.0, True
    err = wrap(math.atan2(dy, dx) - th)
    w = max(-w_max, min(w_max, k_w * err))
    if abs(err) > turn_in_place:
        return 0.0, w, False
    v = min(v_max, k_v * d) * math.cos(err)
    return v, w, False


def follow_line(pose, origin, u, v_nom: float, k_heading: float = 2.0, k_cross: float = 2.5,
                w_max: float = 0.6):
    """Drive along the line origin + s*u (u a unit vector), correcting sideways drift.

    Steering combines heading error and cross-track error (Stanley-style).
    Returns (v, w, progress along the line, signed cross-track error, +ve = left of line).
    """
    x, y, th = pose
    rx, ry = x - origin[0], y - origin[1]
    progress = rx * u[0] + ry * u[1]
    cross_err = u[0] * ry - u[1] * rx
    line_heading = math.atan2(u[1], u[0])
    desired = line_heading - math.atan(k_cross * cross_err)
    err = wrap(desired - th)
    w = max(-w_max, min(w_max, k_heading * err))
    v = v_nom * max(0.0, math.cos(err))
    return v, w, progress, cross_err
