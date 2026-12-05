"""Tests for the camera model and object/strip estimation.

Synthetic images are rendered with the same camera model and mount as pusher_bot
(0.58 m high, 0.5 rad down, 1.2 rad HFOV, 640x480), then run through the real
HSV blob detector and estimators.
"""

import math

import cv2
import numpy as np
import pytest

from pde4430_perception.core.camera_model import CameraModel
from pde4430_perception.core.object_estimation import estimate_object, estimate_strip
from pde4430_tools.core.strip_detection import StripThresholds, detect_strip

W, H = 640, 480
CAM = CameraModel.from_fov(W, H, 1.2, x=-0.135, y=0.0, z=0.58, pitch=0.5)
BLUE = (255, 0, 0)
YELLOW = (0, 230, 230)
BLUE_T = StripThresholds(h_low=100, h_high=130, s_low=120, v_low=50, roi_top_fraction=0.0,
                         min_area_fraction=0.0003)
YELLOW_T = StripThresholds(h_low=20, h_high=35, s_low=100, v_low=80, roi_top_fraction=0.0,
                           min_area_fraction=0.0002)


def blank():
    return np.full((H, W, 3), (110, 110, 110), np.uint8)


def draw_points(img, pts3d, colour):
    """Fill the convex hull of the projections of 3D points."""
    px = [CAM.project(*p) for p in pts3d]
    px = np.array([p for p in px if p is not None], np.float32)
    hull = cv2.convexHull(px).astype(np.int32)
    cv2.fillConvexPoly(img, hull, colour)


def sphere_points(cx, cy, r, n=40):
    pts = []
    for i in range(n):
        th = math.pi * i / (n - 1)
        for j in range(n):
            ph = 2 * math.pi * j / n
            pts.append((cx + r * math.sin(th) * math.cos(ph), cy + r * math.sin(th) * math.sin(ph),
                        r + r * math.cos(th)))
    return pts


def cylinder_points(cx, cy, r, h, n=60):
    pts = []
    for z in (0.0, h):
        for j in range(n):
            ph = 2 * math.pi * j / n
            pts.append((cx + r * math.cos(ph), cy + r * math.sin(ph), z))
    return pts


# ---------------------------------------------------------------- camera model

def test_centre_pixel_hits_ground_at_expected_distance():
    gx, gy = CAM.ground_point(CAM.cx, CAM.cy)
    assert math.isclose(gx, CAM.x + CAM.z / math.tan(CAM.pitch), rel_tol=1e-6)
    assert abs(gy) < 1e-9


def test_project_and_ground_point_round_trip():
    for X, Y in [(1.0, 0.0), (2.0, 0.5), (0.8, -0.3)]:
        u, v = CAM.project(X, Y, 0.0)
        gx, gy = CAM.ground_point(u, v)
        assert math.isclose(gx, X, abs_tol=1e-6) and math.isclose(gy, Y, abs_tol=1e-6)


def test_above_horizon_returns_none():
    assert CAM.ground_point(CAM.cx, -2000) is None


def test_left_pixel_has_positive_bearing():
    assert CAM.ray_bearing(0, CAM.cy) > 0 > CAM.ray_bearing(W - 1, CAM.cy)


# ---------------------------------------------------------------- objects

@pytest.mark.parametrize('ox,oy', [(0.75, 0.0), (1.5, 0.0), (2.0, 0.4), (1.2, -0.3), (3.0, 0.5)])
def test_large_sphere_position(ox, oy):
    img = blank()
    draw_points(img, sphere_points(ox, oy, 0.3), BLUE)
    res, _ = detect_strip(img, BLUE_T)
    assert res.detected
    est = estimate_object(res.contour, CAM, 0.3, 'sphere', W, H)
    assert est.reliable
    assert math.hypot(est.x - ox, est.y - oy) < 0.08 * math.hypot(ox, oy)


@pytest.mark.parametrize('ox,oy', [(1.0, 0.0), (1.8, 0.3), (1.2, -0.4)])
def test_cylinder_position(ox, oy):
    img = blank()
    draw_points(img, cylinder_points(ox, oy, 0.1, 0.4), BLUE)
    res, _ = detect_strip(img, BLUE_T)
    est = estimate_object(res.contour, CAM, 0.1, 'cylinder', W, H)
    assert est.reliable
    assert math.hypot(est.x - ox, est.y - oy) < 0.08 * math.hypot(ox, oy)


def test_object_cut_by_image_edge_is_unreliable():
    img = blank()
    draw_points(img, sphere_points(1.0, 0.75, 0.3), BLUE)   # off to the left: cut by image edge
    res, _ = detect_strip(img, BLUE_T)
    est = estimate_object(res.contour, CAM, 0.3, 'sphere', W, H)
    assert not est.reliable


# ---------------------------------------------------------------- strip

@pytest.mark.parametrize('sx,sy,yaw', [(2.0, 0.0, math.pi / 2), (2.5, 0.3, math.pi / 2 + 0.3),
                                       (1.5, -0.2, math.pi / 2 - 0.2)])
def test_strip_pose(sx, sy, yaw):
    """Strip 1.0 x 0.1 m on the floor; yaw is the direction of its long axis."""
    img = blank()
    ax, ay = math.cos(yaw), math.sin(yaw)
    nx, ny = -ay, ax
    corners = [(sx + a * 0.5 * ax + b * 0.05 * nx, sy + a * 0.5 * ay + b * 0.05 * ny, 0.0)
               for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    px = np.array([CAM.project(*c) for c in corners], np.int32)
    cv2.fillPoly(img, [px], YELLOW)
    res, _ = detect_strip(img, YELLOW_T)
    est = estimate_strip(res.contour, CAM, W, H)
    assert est.reliable
    assert math.hypot(est.x - sx, est.y - sy) < 0.05
    err = (est.yaw - yaw + math.pi / 2) % math.pi - math.pi / 2   # axis is 180-deg ambiguous
    assert abs(err) < math.radians(3)


def test_partial_strip_unreliable():
    img = blank()
    corners = [(1.2, -1.5, 0), (1.2, 0.0, 0), (1.3, 0.0, 0), (1.3, -1.5, 0)]  # runs off the right
    px = np.array([CAM.project(*c) for c in corners], np.int32)
    cv2.fillPoly(img, [px], YELLOW)
    res, _ = detect_strip(img, YELLOW_T)
    est = estimate_strip(res.contour, CAM, W, H)
    assert not est.reliable
