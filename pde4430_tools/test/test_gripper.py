"""Tests for core.gripper (claw mode -> joint target)."""

import pytest

from pde4430_tools.core.gripper import step_toward, LOWER, MODES, UPPER, target_for


def test_all_modes_within_joint_limits():
    for mode in MODES:
        assert LOWER <= target_for(mode) <= UPPER


def test_mode_order_matches_geometry():
    # fold (closed) < grip (just past a small object) < guide (along the big ball) < open
    assert MODES['fold'] < MODES['grip'] < MODES['guide'] < MODES['open']


def test_unknown_mode_rejected_and_values_clamped():
    with pytest.raises(ValueError):
        target_for('crush')
    assert target_for('open', {'open': 5.0}) == UPPER


def test_step_toward_ramps_and_lands():
    a, n = 0.0, 0
    while a != 1.6:
        a = step_toward(a, 1.6, 1.2, 0.05)
        n += 1
    assert n == 27                        # 1.6 rad at 1.2 rad/s ~ 1.3 s
    assert step_toward(1.0, 0.1, 1.2, 0.05) == 1.0 - 0.06


def test_fingertips_only_unfold_for_the_large_sphere_modes():
    from pde4430_tools.core.gripper import MODES, finger_target_for
    for mode in MODES:
        f = finger_target_for(mode)
        if mode == 'cage':
            assert 3.5 < f < 3.75                # curled round the front, just short of touching
        elif mode == 'unhook':
            assert 3.05 <= f < 3.75              # about straight: lets go, clear of the walls
        else:
            assert f == 0.0, mode                # folded back along the claw


def test_cage_and_unhook_keep_the_claws_in_the_hug_position():
    from pde4430_tools.core.gripper import target_for
    assert target_for('cage') == target_for('unhook') == target_for('guide')


def test_teleop_has_cage_and_unhook_keys():
    import importlib.util, pathlib
    src = (pathlib.Path(__file__).parents[1] / 'pde4430_tools' / 'teleop_keyboard.py').read_text()
    assert "'k': 'cage'" in src and "'u': 'unhook'" in src
