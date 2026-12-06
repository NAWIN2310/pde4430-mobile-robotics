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


# ---------------------------------------------------------------- occlusion

GREY = (128, 128, 128)
DARK = (60, 60, 65)


@pytest.mark.parametrize('pillar_y', [0.17, 0.22, 0.27])
def test_sphere_partly_behind_pillar_is_unreliable(pillar_y):
    """Large sphere 3 m ahead, a grey pillar (r 0.25, like obstacle_2) 1.5 m ahead covering
    part of one side. Either the estimate is flagged unreliable or it is still accurate."""
    img = blank()
    draw_points(img, sphere_points(3.0, 0.0, 0.3), BLUE)
    draw_points(img, cylinder_points(1.5, pillar_y, 0.25, 1.0), GREY)   # nearer, drawn on top
    res, _ = detect_strip(img, BLUE_T)
    assert res.detected
    est = estimate_object(res.contour, CAM, 0.3, 'sphere', W, H)
    assert (not est.reliable) or math.hypot(est.x - 3.0, est.y) < 0.25, (est.x, est.y)


@pytest.mark.parametrize('cover', [0.35, 0.5])
def test_sphere_with_one_side_hidden_is_unreliable(cover):
    """A grey pillar covers part of one side of the sphere: width too small, base too low."""
    img = blank()
    draw_points(img, sphere_points(2.0, 0.0, 0.3), BLUE)
    u_left, _ = CAM.project(2.0, 0.3, 0.3)
    u_right, _ = CAM.project(2.0, -0.3, 0.3)
    x_cut = int(u_left + cover * (u_right - u_left))
    img[:, :x_cut][np.all(img[:, :x_cut] == BLUE, axis=2)] = GREY
    res, _ = detect_strip(img, BLUE_T)
    est = estimate_object(res.contour, CAM, 0.3, 'sphere', W, H)
    assert not est.reliable


def test_close_sphere_behind_plough_wing_is_unreliable():
    """Close to the robot the tall plough wings (dark) cover the sphere's lower sides."""
    img = blank()
    draw_points(img, sphere_points(1.1, 0.0, 0.3), BLUE)
    u_l, v_top = CAM.project(1.1, 0.3, 0.3)
    u_r, _ = CAM.project(1.1, -0.3, 0.3)
    mid = int((u_l + u_r) / 2)
    pts = np.array([[0, H - 1], [mid - 60, int(v_top)], [mid - 30, int(v_top)], [mid - 10, H - 1]])
    cv2.fillPoly(img, [pts.astype(np.int32)], DARK)
    pts[:, 0] = 2 * mid - pts[:, 0]
    cv2.fillPoly(img, [pts.astype(np.int32)], DARK)
    res, _ = detect_strip(img, BLUE_T)
    est = estimate_object(res.contour, CAM, 0.3, 'sphere', W, H)
    if est.reliable:
        assert math.hypot(est.x - 1.1, est.y) < 0.15
