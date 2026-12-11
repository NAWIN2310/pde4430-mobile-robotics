import math

from pde4430_tools.core.heading_fusion import HeadingFusion


def drive(f, steps, v, w_true, w_wheel, dt=0.01, gyro=True, start=(0.0, 0.0, 0.0), t0=0.0):
    """Robot turns at w_true; the (slipping) wheels report w_wheel. Returns the true pose."""
    x, y, yaw = start
    wx, wy, wyaw = start
    t = t0
    for _ in range(steps):
        t += dt
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += w_true * dt
        wx += v * math.cos(wyaw) * dt
        wy += v * math.sin(wyaw) * dt
        wyaw += w_wheel * dt
        if gyro:
            f.gyro(t, w_true)
        f.wheel(t, wx, wy, wyaw)
    return x, y, yaw, t


def test_straight_line_matches_wheels():
    f = HeadingFusion()
    x, y, yaw, _ = drive(f, 300, 0.2, 0.0, 0.0)
    assert abs(f.pose.x - x) < 1e-6 and abs(f.pose.y) < 1e-6


def test_gyro_corrects_wheel_slip_while_spinning():
    f = HeadingFusion()
    # Two full turns on the spot: the wheels over-report the turn by 15 percent.
    _, _, yaw_true, t = drive(f, 1257, 0.0, 1.0, 1.15)
    # Then drive 2 m straight.
    x, y, yaw, _ = drive(f, 1000, 0.2, 0.0, 0.0, start=(0.0, 0.0, yaw_true), t0=t)
    assert abs(math.atan2(math.sin(f.pose.yaw - yaw), math.cos(f.pose.yaw - yaw))) < 0.01
    assert math.hypot(f.pose.x - x, f.pose.y - y) < 0.03


def test_falls_back_to_wheels_without_gyro():
    f = HeadingFusion()
    drive(f, 100, 0.0, 0.5, 0.5, gyro=False)
    assert abs(f.pose.yaw - 0.5) < 1e-6


def test_reverse_is_negative_distance():
    f = HeadingFusion()
    x, _, _, _ = drive(f, 100, -0.1, 0.0, 0.0)
    assert f.pose.x < 0 and abs(f.pose.x - x) < 1e-6
