"""Tests for core.world_model and core.geometry."""

import math

from pde4430_autonomy.core.geometry import (local_to_world, point_segment_distance, world_to_local,
                                            wrap, yaw_from_quaternion)
from pde4430_autonomy.core.world_model import WorldModel


def test_local_world_round_trip():
    pose = (1.0, -2.0, 0.7)
    wx, wy = local_to_world(pose, 0.5, 0.3)
    lx, ly = world_to_local(pose, wx, wy)
    assert math.isclose(lx, 0.5) and math.isclose(ly, 0.3)


def test_yaw_from_quaternion():
    th = 1.2
    assert math.isclose(yaw_from_quaternion(0, 0, math.sin(th / 2), math.cos(th / 2)), th)


def test_wrap_and_segment_distance():
    assert math.isclose(wrap(3 * math.pi), -math.pi)
    assert math.isclose(point_segment_distance((0, 1), (-1, 0), (1, 0)), 1.0)
    assert math.isclose(point_segment_distance((3, 0), (-1, 0), (1, 0)), 2.0)


def test_object_smoothing_converges():
    wm = WorldModel(alpha=0.3)
    for i in range(30):
        wm.update_object('cylinder', 1.0 + (0.05 if i % 2 else -0.05), 2.0, float(i))
    tr = wm.objects['cylinder']
    assert abs(tr.x - 1.0) < 0.05 and math.isclose(tr.y, 2.0)
    assert tr.last_seen == 29.0


def test_single_outlier_rejected_but_real_move_accepted():
    wm = WorldModel(alpha=0.3, jump_gate=0.8, jump_confirm=3)
    for i in range(5):
        wm.update_object('small_sphere', 0.0, 0.0, float(i))
    wm.update_object('small_sphere', 3.0, 0.0, 5.0)          # one wild measurement
    assert wm.objects['small_sphere'].x < 0.1
    for i in range(3):
        wm.update_object('small_sphere', 2.0, 0.0, 6.0 + i)  # it really moved
    assert math.isclose(wm.objects['small_sphere'].x, 2.0)


def test_bay_normal_points_away_from_robot_and_stays_consistent():
    wm = WorldModel()
    # Strip along x at y = 1.6; robot below it -> normal must be +y.
    wm.update_strip(0.0, 1.6, 0.0, (0.0, -2.0), 0.0)
    assert math.isclose(wm.bay.ny, 1.0, abs_tol=1e-9)
    # Same strip observed with the axis reported the other way round, from inside the bay.
    wm.update_strip(0.0, 1.6, math.pi, (0.0, 2.5), 1.0)
    assert wm.bay.ny > 0.99
    gx, gy = wm.bay.point(0.6)
    assert math.isclose(gy, 2.2, abs_tol=1e-6)
