"""Pinhole camera model for a forward-facing camera pitched down on a ground robot.

Robot frame: base_footprint, x forward, y left, z up, origin on the ground.
The camera sits at (x, y, z) in that frame, pitched down by `pitch` radians, with no roll
or yaw. Image coordinates: u to the right, v downwards (pixels).

Two uses:
  * ground_point(u, v): where a pixel ray hits the floor. Exact for things lying on the
    floor, such as the yellow strip.
  * ray_bearing(u, v): horizontal bearing of a pixel ray, used to measure how wide an
    object looks.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class CameraModel:
    fx: float
    fy: float
    cx: float
    cy: float
    x: float = 0.0       # camera position in base_footprint (m)
    y: float = 0.0
    z: float = 0.5
    pitch: float = 0.0   # rad, positive = looking down

    @classmethod
    def from_fov(cls, width: int, height: int, hfov: float, **mount) -> 'CameraModel':
        """Build from image size and horizontal field of view (square pixels)."""
        f = (width / 2.0) / math.tan(hfov / 2.0)
        return cls(fx=f, fy=f, cx=(width - 1) / 2.0, cy=(height - 1) / 2.0, **mount)

    # Unit axes of the camera expressed in the robot frame.
    def _axes(self):
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        forward = np.array([cp, 0.0, -sp])
        left = np.array([0.0, 1.0, 0.0])
        up = np.array([sp, 0.0, cp])
        return forward, left, up

    def ray(self, u: float, v: float) -> np.ndarray:
        """Direction (not normalised) of the ray through pixel (u, v), in the robot frame."""
        forward, left, up = self._axes()
        return forward - left * (u - self.cx) / self.fx - up * (v - self.cy) / self.fy

    def origin(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])

    def ground_point(self, u: float, v: float):
        """(x, y) where the pixel ray meets the floor, or None if it points above the horizon."""
        d = self.ray(u, v)
        if d[2] >= -1e-9:
            return None
        t = -self.z / d[2]
        p = self.origin() + t * d
        return float(p[0]), float(p[1])

    def ray_bearing(self, u: float, v: float) -> float:
        """Horizontal bearing of the pixel ray (rad, +ve to the left)."""
        d = self.ray(u, v)
        return math.atan2(d[1], d[0])

    def project(self, X: float, Y: float, Z: float):
        """Pixel (u, v) of a 3D point in the robot frame, or None if behind the camera."""
        forward, left, up = self._axes()
        rel = np.array([X, Y, Z]) - self.origin()
        a, b, c = rel @ forward, rel @ left, rel @ up
        if a <= 1e-9:
            return None
        return self.cx - self.fx * b / a, self.cy - self.fy * c / a
