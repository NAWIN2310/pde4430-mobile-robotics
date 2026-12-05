"""Sector-based summary of 2D laser scans.

A sector is defined by a centre bearing and a half-width (radians, robot frame,
+ve anticlockwise / to the left). Invalid returns (NaN, inf, outside the sensor's
range limits) are ignored.
"""

import math

import numpy as np


def wrap_angle(a):
    """Wrap angle(s) to [-pi, pi). Works on floats and NumPy arrays."""
    return (np.asarray(a) + math.pi) % (2 * math.pi) - math.pi


def beam_angles(n: int, angle_min: float, angle_increment: float, yaw_offset: float = 0.0):
    """Bearing of each beam in the robot frame (yaw_offset = laser yaw on the robot)."""
    return wrap_angle(angle_min + np.arange(n) * angle_increment + yaw_offset)


def valid_mask(ranges: np.ndarray, range_min: float, range_max: float) -> np.ndarray:
    """True for finite returns within the sensor's valid range."""
    return np.isfinite(ranges) & (ranges >= range_min) & (ranges <= range_max)


def sector_min(ranges, angles, valid, centre: float, half_width: float):
    """Closest valid return in a sector.

    Returns (range, bearing); (inf, nan) if the sector has no valid returns.
    """
    in_sector = np.abs(wrap_angle(angles - centre)) <= half_width
    sel = in_sector & valid
    if not np.any(sel):
        return math.inf, math.nan
    idx = np.flatnonzero(sel)
    best = idx[np.argmin(ranges[idx])]
    return float(ranges[best]), float(angles[best])


# Default sector layout: (centre, half-width) in radians.
DEFAULT_SECTORS = {
    'front': (0.0, math.radians(20)),
    'left': (math.pi / 2, math.radians(30)),
    'right': (-math.pi / 2, math.radians(30)),
    'rear': (math.pi, math.radians(30)),
}


def summarise(ranges, angle_min, angle_increment, range_min, range_max,
              sectors=None, yaw_offset=0.0):
    """Summarise a scan.

    Returns a dict: {sector_name: (range, bearing), ..., 'nearest': (range, bearing)}.
    """
    sectors = sectors or DEFAULT_SECTORS
    r = np.asarray(ranges, dtype=float)
    angles = beam_angles(len(r), angle_min, angle_increment, yaw_offset)
    valid = valid_mask(r, range_min, range_max)

    out = {name: sector_min(r, angles, valid, c, hw) for name, (c, hw) in sectors.items()}
    if np.any(valid):
        idx = np.flatnonzero(valid)
        best = idx[np.argmin(r[idx])]
        out['nearest'] = (float(r[best]), float(angles[best]))
    else:
        out['nearest'] = (math.inf, math.nan)
    return out
