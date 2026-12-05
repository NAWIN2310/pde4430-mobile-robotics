"""Tests for core.scan_sectors."""

import math

import numpy as np

from pde4430_tools.core.scan_sectors import summarise, wrap_angle

N = 360
A_MIN = -math.pi
INC = 2 * math.pi / N


def make_scan(default=3.0):
    return np.full(N, default)


def idx(deg):
    """Index of the beam nearest a bearing in degrees."""
    return int(round((math.radians(deg) - A_MIN) / INC)) % N


def test_wrap_angle():
    assert math.isclose(float(wrap_angle(3 * math.pi / 2)), -math.pi / 2)
    assert math.isclose(float(wrap_angle(-3 * math.pi / 2)), math.pi / 2)


def test_sectors_pick_correct_obstacles():
    r = make_scan()
    r[idx(0)] = 0.4
    r[idx(90)] = 0.7
    r[idx(-90)] = 1.1
    r[idx(180)] = 0.9
    s = summarise(r, A_MIN, INC, 0.1, 10.0)
    assert s['front'][0] == 0.4
    assert s['left'][0] == 0.7
    assert s['right'][0] == 1.1
    assert s['rear'][0] == 0.9   # rear sector straddles the +/-pi wrap
    assert s['nearest'][0] == 0.4
    assert abs(s['nearest'][1]) < math.radians(1.5)


def test_invalid_returns_ignored():
    r = make_scan()
    r[idx(0)] = 0.01        # below range_min
    r[idx(5)] = float('nan')
    r[idx(-5)] = float('inf')
    s = summarise(r, A_MIN, INC, 0.1, 10.0)
    assert s['front'][0] == 3.0


def test_empty_sector_is_inf():
    r = np.full(N, np.inf)
    s = summarise(r, A_MIN, INC, 0.1, 10.0)
    assert math.isinf(s['front'][0]) and math.isnan(s['front'][1])
    assert math.isinf(s['nearest'][0])


def test_yaw_offset_rotates_sectors():
    r = make_scan()
    r[idx(90)] = 0.5         # in laser frame, at +90 deg
    # Laser mounted rotated -90 deg on the robot: that beam points straight ahead.
    s = summarise(r, A_MIN, INC, 0.1, 10.0, yaw_offset=-math.pi / 2)
    assert s['front'][0] == 0.5
