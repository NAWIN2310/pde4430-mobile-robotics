"""Colour-based detection of the floor strip that marks the loading-bay opening.

Pipeline: BGR image -> crop to floor region (ROI) -> HSV threshold -> morphological
clean-up -> largest contour -> centroid / extent / orientation.

Hue wrap-around is supported: if the lower hue bound is greater than the upper
bound (e.g. 170..10 for red), the two hue bands are combined.
"""

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass
class StripThresholds:
    """HSV thresholds and filtering parameters (OpenCV HSV: H 0-179, S/V 0-255)."""

    h_low: int = 20
    h_high: int = 35
    s_low: int = 100
    s_high: int = 255
    v_low: int = 100
    v_high: int = 255
    roi_top_fraction: float = 0.4     # ignore rows above this (walls, sky); 0 = use full image
    min_area_fraction: float = 0.002  # smaller blobs are treated as noise
    morph_kernel: int = 5             # size of the open/close kernel in pixels (0 = off)


@dataclass
class StripResult:
    """Detection outcome. Field meanings match pde4430_interfaces/StripDetection."""

    detected: bool = False
    offset: float = 0.0
    area_fraction: float = 0.0
    bottom_fraction: float = 0.0
    angle: float = 0.0
    centroid_px: tuple = (0, 0)       # (x, y) in full-image pixels, for drawing
    contour: np.ndarray = None        # contour in full-image pixels, for drawing


def build_mask(hsv: np.ndarray, t: StripThresholds) -> np.ndarray:
    """Return a binary mask (uint8, 0/255) of pixels inside the HSV thresholds."""
    lo_sv = (t.s_low, t.v_low)
    hi_sv = (t.s_high, t.v_high)
    if t.h_low <= t.h_high:
        mask = cv2.inRange(hsv, np.array((t.h_low, *lo_sv), np.uint8),
                           np.array((t.h_high, *hi_sv), np.uint8))
    else:
        # Hue band wraps past 179 (typical for red): OR the two halves together.
        upper = cv2.inRange(hsv, np.array((t.h_low, *lo_sv), np.uint8),
                            np.array((179, *hi_sv), np.uint8))
        lower = cv2.inRange(hsv, np.array((0, *lo_sv), np.uint8),
                            np.array((t.h_high, *hi_sv), np.uint8))
        mask = cv2.bitwise_or(upper, lower)

    if t.morph_kernel and t.morph_kernel > 1:
        kernel = np.ones((t.morph_kernel, t.morph_kernel), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # remove speckle
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # fill small gaps
    return mask


def _line_angle(points: np.ndarray) -> float:
    """Angle of the best-fit line through contour points, folded into [-pi/2, pi/2]."""
    vx, vy, _, _ = cv2.fitLine(points.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    angle = math.atan2(float(vy), float(vx))
    if angle > math.pi / 2:
        angle -= math.pi
    elif angle < -math.pi / 2:
        angle += math.pi
    return angle


def detect_strip(bgr: np.ndarray, t: StripThresholds) -> tuple:
    """Find the largest strip-coloured region in a BGR image.

    Returns (StripResult, mask) where mask covers the full image (ROI rows are zero).
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError('detect_strip expects an HxWx3 BGR image')

    h, w = bgr.shape[:2]
    roi_top = int(np.clip(t.roi_top_fraction, 0.0, 0.95) * h)

    hsv = cv2.cvtColor(bgr[roi_top:], cv2.COLOR_BGR2HSV)
    roi_mask = build_mask(hsv, t)
    full_mask = np.zeros((h, w), np.uint8)
    full_mask[roi_top:] = roi_mask

    contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return StripResult(), full_mask

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    area_fraction = area / float(w * h)
    if area_fraction < t.min_area_fraction:
        return StripResult(area_fraction=area_fraction), full_mask

    # shift ROI coords back to full image; keep int32, which every OpenCV version accepts
    largest = (largest + np.array([[[0, roi_top]]])).astype(np.int32)
    m = cv2.moments(largest)
    if m['m00'] == 0:
        return StripResult(), full_mask
    cx = m['m10'] / m['m00']
    cy = m['m01'] / m['m00']

    pts = largest.reshape(-1, 2)
    result = StripResult(
        detected=True,
        offset=float((cx - w / 2.0) / (w / 2.0)),
        area_fraction=float(area_fraction),
        bottom_fraction=float((pts[:, 1].max() + 1) / h),
        angle=_line_angle(pts),
        centroid_px=(int(round(cx)), int(round(cy))),
        contour=largest,
    )
    return result, full_mask


def annotate(bgr: np.ndarray, result: StripResult, t: StripThresholds) -> np.ndarray:
    """Draw ROI line, contour, centroid and a text read-out on a copy of the image."""
    out = bgr.copy()
    h, w = out.shape[:2]
    roi_top = int(np.clip(t.roi_top_fraction, 0.0, 0.95) * h)
    cv2.line(out, (0, roi_top), (w - 1, roi_top), (255, 255, 0), 1)
    cv2.line(out, (w // 2, 0), (w // 2, h - 1), (200, 200, 200), 1)

    if result.detected:
        cv2.drawContours(out, [result.contour], -1, (0, 255, 0), 2)
        cv2.circle(out, result.centroid_px, 6, (0, 0, 255), -1)
        text = (f'off {result.offset:+.2f}  area {result.area_fraction * 100:.1f}%  '
                f'bot {result.bottom_fraction:.2f}  ang {math.degrees(result.angle):+.0f}deg')
        colour = (0, 255, 0)
    else:
        text = 'strip: not detected'
        colour = (0, 0, 255)
    cv2.putText(out, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
    cv2.putText(out, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1)
    return out
