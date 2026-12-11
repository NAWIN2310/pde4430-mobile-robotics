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
}

LOWER, UPPER = 0.0, 1.75   # joint limits in the URDF


def target_for(mode: str, modes: dict = None) -> float:
    """Target joint angle for a mode name; raises ValueError for unknown modes."""
    modes = modes or MODES
    if mode not in modes:
        raise ValueError(f'unknown gripper mode {mode!r}; use one of {sorted(modes)}')
    return min(UPPER, max(LOWER, float(modes[mode])))
