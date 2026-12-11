"""Tests for core.gripper (claw mode -> joint target)."""

import pytest

from pde4430_tools.core.gripper import LOWER, MODES, UPPER, target_for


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
