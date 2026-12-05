"""Velocity limiting helpers used by the cmd_vel safety filter.

Smooth acceleration matters for this task: a sudden start or stop makes the
spheres roll away from the pusher, which costs extra repositioning moves.
"""

import math


def clamp(value: float, limit: float) -> float:
    """Clamp value to [-limit, limit]. NaN/inf inputs become 0 (fail safe)."""
    if not math.isfinite(value):
        return 0.0
    return max(-limit, min(limit, value))


def ramp(current: float, target: float, accel: float, decel: float, dt: float) -> float:
    """Move current toward target, limited by acceleration.

    'decel' applies whenever speed magnitude is reducing or the direction reverses,
    so the robot can always slow down faster than it speeds up if decel > accel.
    """
    if dt <= 0:
        return current
    slowing = abs(target) < abs(current) or (current * target < 0)
    max_step = (decel if slowing else accel) * dt
    delta = target - current
    if abs(delta) <= max_step:
        return target
    return current + math.copysign(max_step, delta)


def select_command(teleop, teleop_fresh: bool, auto, auto_fresh: bool):
    """Choose which (v, w) request drives the robot.

    Priority: a fresh, non-zero teleop command always wins (the operator can take over at
    any time); otherwise a fresh autonomy command; otherwise a fresh teleop zero; otherwise
    stop. Returns ((v, w), source) with source in {'teleop', 'auto', 'none'}.
    """
    if teleop_fresh and (teleop[0] != 0.0 or teleop[1] != 0.0):
        return teleop, 'teleop'
    if auto_fresh:
        return auto, 'auto'
    if teleop_fresh:
        return teleop, 'teleop'
    return (0.0, 0.0), 'none'
