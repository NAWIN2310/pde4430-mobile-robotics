"""Estimate where coloured objects and the floor strip are, from blob contours in one image.

Objects (spheres, upright cylinder) of known radius:
    The two horizontal rays through the left and right edges of the blob give the
    object's angular width. With a known radius r:
        cylinder: horizontal distance to axis       D = r / sin(width / 2)
        sphere:   3D distance to centre             D3 = r / sin(width / 2),
                  horizontal distance               D = sqrt(D3^2 - (camera_z - r)^2)
    The bearing is the mean of the two edge bearings. This works however high or low
    the object appears in the image, but needs both edges in view. If the blob touches
    the image edge, the floor point under the blob's bottom-centre is used instead and
    the result is marked unreliable (e.g. an object right in front of the plough).

Floor strip:
    All contour pixels are projected onto the floor (exact, since the strip lies on it).
    A principal-axis fit gives the strip centre and long-axis direction. The estimate is
    reliable only if the projected strip is close to its known 1 m length (i.e. fully in view).
"""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .camera_model import CameraModel


@dataclass
class Estimate:
    x: float
    y: float
    range: float
    bearing: float
    reliable: bool
    yaw: float = 0.0


def _blob_mask(contour: np.ndarray, width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    return mask


def _row_extent(mask: np.ndarray, row: int):
    """Leftmost/rightmost blob pixel edges on one image row (silhouette edges), or None."""
    cols = np.flatnonzero(mask[row])
    if len(cols) < 2:
        return None
    return float(cols[0]) - 0.5, float(cols[-1]) + 0.5


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def estimate_object(contour: np.ndarray, cam: CameraModel, radius: float, shape: str,
                    width: int, height: int, margin: int = 2) -> Estimate:
    """Estimate an object's centre (robot frame) from its image contour.

    shape: 'sphere' or 'cylinder' (upright).

    The silhouette is measured on one image row: the widest row for a sphere (its
    outline there is closest to a pair of opposite tangent rays; the top of the large
    sphere is usually above the image), the centroid row for a cylinder. The result
    is reliable if that row is fully inside the image.
    """
    mask = _blob_mask(contour, width, height)
    row_widths = (mask > 0).sum(axis=1)
    if shape == 'sphere':
        row = int(np.argmax(row_widths))
    else:
        m = cv2.moments(contour)
        row = int(round(m['m01'] / m['m00'])) if m['m00'] else int(np.argmax(row_widths))
    extent = _row_extent(mask, row)
    row_ok = (extent is not None and margin < row < height - 1 - margin
              and extent[0] > margin and extent[1] < width - 1 - margin)

    if row_ok:
        u_left, u_right = extent
        r_left, r_right = _unit(cam.ray(u_left, row)), _unit(cam.ray(u_right, row))
        if shape == 'sphere':
            # The two silhouette rays are tangent to the sphere; the angle between them
            # is 2*alpha with sin(alpha) = r / distance-to-centre. The centre lies on the bisector.
            alpha = 0.5 * math.acos(float(np.clip(r_left @ r_right, -1.0, 1.0)))
            if alpha > 1e-4:
                d3 = radius / math.sin(alpha)
                c = cam.origin() + d3 * _unit(r_left + r_right)
                rng = math.hypot(c[0] - cam.x, c[1] - cam.y)
                return Estimate(float(c[0]), float(c[1]), rng,
                                math.atan2(c[1] - cam.y, c[0] - cam.x), True)
        else:
            # Upright cylinder: silhouette edges are tangent to a vertical circle, so their
            # horizontal bearings differ by 2*alpha with sin(alpha) = r / horizontal distance.
            b_left = math.atan2(r_left[1], r_left[0])
            b_right = math.atan2(r_right[1], r_right[0])
            alpha = 0.5 * abs(b_left - b_right)
            if alpha > 1e-4:
                d = radius / math.sin(alpha)
                bearing = 0.5 * (b_left + b_right)
                return Estimate(cam.x + d * math.cos(bearing), cam.y + d * math.sin(bearing),
                                d, bearing, True)

    bx, by, bw, bh = cv2.boundingRect(contour)
    bearing = cam.ray_bearing(bx + bw / 2.0, by + bh / 2.0)

    # Fallback: floor point under the bottom-centre of the blob, pushed back by the radius.
    gp = cam.ground_point(bx + bw / 2.0, by + bh)
    if gp is None:
        return Estimate(math.nan, math.nan, math.nan, bearing, False)
    gx, gy = gp
    d = math.hypot(gx - cam.x, gy - cam.y) + radius
    x = cam.x + d * math.cos(bearing)
    y = cam.y + d * math.sin(bearing)
    return Estimate(x, y, d, bearing, False)


def estimate_strip(contour: np.ndarray, cam: CameraModel, width: int, height: int,
                   strip_length: float = 1.0, min_length_fraction: float = 0.8) -> Estimate:
    """Estimate strip centre and long-axis direction (robot frame) from its contour."""
    pts = contour.reshape(-1, 2).astype(float)
    ground = [cam.ground_point(u, v) for u, v in pts]
    ground = np.array([g for g in ground if g is not None])
    if len(ground) < 3:
        return Estimate(math.nan, math.nan, math.nan, math.nan, False)

    centre = ground.mean(axis=0)
    cov = np.cov((ground - centre).T)
    evals, evecs = np.linalg.eigh(cov)
    axis = evecs[:, np.argmax(evals)]
    yaw = math.atan2(axis[1], axis[0])
    # Fold to (-pi/2, pi/2]: a line's direction is ambiguous by 180 degrees.
    if yaw > math.pi / 2:
        yaw -= math.pi
    elif yaw <= -math.pi / 2:
        yaw += math.pi

    along = (ground - centre) @ axis
    length = along.max() - along.min()
    bx, by, bw, bh = cv2.boundingRect(contour)
    cut_sideways = bx <= 2 or bx + bw >= width - 2
    reliable = bool(length >= min_length_fraction * strip_length) and not cut_sideways

    rng = math.hypot(centre[0] - cam.x, centre[1] - cam.y)
    bearing = math.atan2(centre[1] - cam.y, centre[0] - cam.x)
    return Estimate(float(centre[0]), float(centre[1]), rng, bearing, reliable, yaw)
