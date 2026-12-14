"""Claw gripper modes (ROS-independent).

Each mode sets two joint targets per side: the claw hinge and the fingertip hinge.

Claw angle convention (both claws): 0 = folded inwards (spawn pose), positive = swung
outwards. Fingertip convention: 0 = folded back along the outside of the claw (spawn pose),
3.05 = straight on from the claw, more = curled inwards. Angles come from the geometry in
pusher_bot.urdf.xacro (docs/claw_states.png shows each pose).
"""

# Default target angle per mode (rad). Overridable through ROS parameters.
MODES = {
    'fold': 0.0,    # compact V, used while driving around
    'open': 1.60,   # 0.76 m wide mouth, used to take an object
    'grip': 0.10,   # closes past a 0.1 m object's centre; the torque limit makes it a gentle squeeze
    'guide': 1.33,  # runs along the large sphere's sides with ~2 cm play
    'release': 0.75,  # lets go of a small object (8.5 cm play) without the inner claw reaching
                      # the large sphere already in the bay (>= 8.9 cm clear); fits the bay
    'cage': 1.33,   # guide, with the fingertips curled round the front of the large sphere
    'unhook': 1.33,  # guide, fingertips straight: lets go of the large sphere inside the bay
}

# Fingertip targets (rad). Every mode not listed in MODE_FINGER keeps them folded.
FINGERS = {
    'stow': 0.0,       # folded back along the claw (spawn pose, inside the start pad)
    'straight': 3.35,  # nearly straight on from the claw, angled 0.3 rad inwards: lets go of
                       # the sphere (3.8 cm clear) and keeps 11 cm from the bay walls (dead
                       # straight, 3.05, left only 4.4 cm)
    'curl': 3.68,      # just SHORT of touching the sphere (3.75): about 1 cm in front of it,
                       # ~6 cm in front of its widest point. A barrier, not a clamp: curling
                       # past contact squeezed the light (1 kg) sphere and it squirted out
                       # sideways in Gazebo.
}
MODE_FINGER = {'cage': 'curl', 'unhook': 'straight'}

LOWER, UPPER = 0.0, 1.75   # claw joint limits in the URDF
F_LOWER, F_UPPER = 0.0, 4.45   # fingertip joint limits in the URDF


def target_for(mode: str, modes: dict = None) -> float:
    """Target joint angle for a mode name; raises ValueError for unknown modes."""
    modes = modes or MODES
    if mode not in modes:
        raise ValueError(f'unknown gripper mode {mode!r}; use one of {sorted(modes)}')
    return min(UPPER, max(LOWER, float(modes[mode])))


def finger_target_for(mode: str, fingers: dict = None) -> float:
    """Fingertip target for a gripper mode (folded unless the mode needs them)."""
    fingers = fingers or FINGERS
    if mode not in MODES:
        raise ValueError(f'unknown gripper mode {mode!r}; use one of {sorted(MODES)}')
    return min(F_UPPER, max(F_LOWER, float(fingers[MODE_FINGER.get(mode, 'stow')])))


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
