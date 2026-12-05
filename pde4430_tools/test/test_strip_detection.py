"""Tests for core.strip_detection using synthetic scenes resembling the assessment world."""

import math

import cv2
import numpy as np
import pytest

from pde4430_tools.core.strip_detection import StripThresholds, annotate, detect_strip

W, H = 640, 480
YELLOW = (0, 220, 230)   # BGR
BLUE, RED, GREEN, GREY = (200, 60, 30), (30, 30, 210), (40, 180, 40), (128, 128, 128)


def scene(strip_x0=None, strip_x1=None, y0=330, y1=360, tilt=0, distractors=True):
    """Grey floor, optional yellow strip band, and the three coloured objects."""
    img = np.full((H, W, 3), GREY, np.uint8)
    img[:H // 3] = (90, 90, 90)  # darker wall band at top
    if distractors:
        cv2.circle(img, (100, 250), 60, BLUE, -1)
        cv2.circle(img, (560, 400), 25, RED, -1)
        cv2.rectangle(img, (470, 200), (500, 300), GREEN, -1)
    if strip_x0 is not None:
        pts = np.array([[strip_x0, y0 + tilt], [strip_x1, y0 - tilt],
                        [strip_x1, y1 - tilt], [strip_x0, y1 + tilt]], np.int32)
        cv2.fillPoly(img, [pts], YELLOW)
    return img


def test_no_strip_only_distractors():
    res, mask = detect_strip(scene(), StripThresholds())
    assert not res.detected
    assert mask.shape == (H, W)


def test_centred_strip():
    res, _ = detect_strip(scene(170, 470), StripThresholds())
    assert res.detected
    assert abs(res.offset) < 0.05
    assert abs(res.angle) < math.radians(3)
    assert 0.74 < res.bottom_fraction < 0.77   # bottom row 360 of 480


@pytest.mark.parametrize('x0,x1,sign', [(20, 220, -1), (420, 620, 1)])
def test_offset_sign(x0, x1, sign):
    res, _ = detect_strip(scene(x0, x1), StripThresholds())
    assert res.detected
    assert np.sign(res.offset) == sign


def test_tilted_strip_angle():
    # Left end lower than right end -> line rises to the right in image -> negative angle (y down)
    res, _ = detect_strip(scene(170, 470, tilt=40), StripThresholds())
    assert res.detected
    assert res.angle < -math.radians(5)


def test_strip_above_roi_ignored():
    res, _ = detect_strip(scene(170, 470, y0=40, y1=70), StripThresholds(roi_top_fraction=0.4))
    assert not res.detected


def test_tiny_blob_rejected():
    res, _ = detect_strip(scene(300, 306, y0=400, y1=404), StripThresholds())
    assert not res.detected


def test_red_hue_wraparound():
    t = StripThresholds(h_low=170, h_high=10)
    res, _ = detect_strip(scene(distractors=True), t)
    assert res.detected  # the red sphere is found when thresholds wrap
    assert res.offset > 0.5


def test_annotate_returns_same_shape():
    img = scene(170, 470)
    t = StripThresholds()
    res, _ = detect_strip(img, t)
    out = annotate(img, res, t)
    assert out.shape == img.shape and out is not img


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        detect_strip(np.zeros((10, 10), np.uint8), StripThresholds())
