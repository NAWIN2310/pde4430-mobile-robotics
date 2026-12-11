"""Claw gripper modes (ROS-independent).

Joint angle convention (both claws): 0 = folded inwards (spawn pose), positive = swung
outwards. Angles come from the claw geometry in pusher_bot.urdf.xacro
(docs/claw_states.png shows each pose).
"""

# Default target angle per mode (rad). Overridable through ROS parameters.
MODES = {
    'fold': 0.0,    # compact V, used while driving around
    'open': 1.60,   # 0.76 m wide mouth, used to take an object
    'grip': 0.10,   # closes past a 0.1 m object's centre; the torque limit makes it a gentle squeeze
    'guide': 1.33,  # runs along the large sphere's sides with ~2 cm play
    'release': 0.90,  # wide enough to let go cleanly (0.44 m span); still fits inside the bay
}

LOWER, UPPER = 0.0, 1.75   # joint limits in the URDF


def target_for(mode: str, modes: dict = None) -> float:
    """Target joint angle for a mode name; raises ValueError for unknown modes."""
    modes = modes or MODES
    if mode not in modes:
        raise ValueError(f'unknown gripper mode {mode!r}; use one of {sorted(modes)}')
    return min(UPPER, max(LOWER, float(modes[mode])))


def step_toward(current: float, target: float, max_rate: float, dt: float) -> float:
    """Move a commanded angle toward its target by at most max_rate * dt.

    A step change of target makes Gazebo's position controller swing the claw at full
    torque, and a claw tip swinging past a ball bats it away. Ramping the command keeps
    every swing slow, so a claw that meets an object nudges it instead.
    """
    step = max_rate * dt
    if abs(target - current) <= step:
        return target
    return current + step if target > current else current - step
