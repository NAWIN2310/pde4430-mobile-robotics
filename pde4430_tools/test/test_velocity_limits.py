"""Tests for core.velocity_limits."""

import math

from pde4430_tools.core.velocity_limits import clamp, ramp


def test_clamp():
    assert clamp(0.5, 0.3) == 0.3
    assert clamp(-0.5, 0.3) == -0.3
    assert clamp(0.1, 0.3) == 0.1
    assert clamp(float('nan'), 0.3) == 0.0
    assert clamp(float('inf'), 0.3) == 0.0


def test_ramp_accelerates_gradually():
    v, steps = 0.0, 0
    while v < 0.3 and steps < 1000:
        v = ramp(v, 0.3, accel=0.4, decel=0.8, dt=0.05)
        steps += 1
    assert math.isclose(v, 0.3)
    assert steps == 15  # 0.3 / (0.4 * 0.05)


def test_ramp_decelerates_faster():
    v = ramp(0.3, 0.0, accel=0.4, decel=0.8, dt=0.05)
    assert math.isclose(v, 0.26)


def test_ramp_reversal_uses_decel():
    v = ramp(0.2, -0.2, accel=0.4, decel=0.8, dt=0.05)
    assert math.isclose(v, 0.16)


def test_ramp_reaches_target_exactly():
    assert ramp(0.29, 0.3, 0.4, 0.8, 0.05) == 0.3


def test_ramp_zero_dt_noop():
    assert ramp(0.1, 0.3, 0.4, 0.8, 0.0) == 0.1


def test_select_command_priorities():
    from pde4430_tools.core.velocity_limits import select_command
    assert select_command((0.1, 0.0), True, (0.2, 0.3), True) == ((0.1, 0.0), 'teleop')
    assert select_command((0.0, 0.0), True, (0.2, 0.3), True) == ((0.2, 0.3), 'auto')
    assert select_command((0.0, 0.0), True, (0.2, 0.3), False) == ((0.0, 0.0), 'teleop')
    assert select_command((0.1, 0.0), False, (0.2, 0.3), False) == ((0.0, 0.0), 'none')
