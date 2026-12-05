"""World model: remembered object and bay positions in the odometry frame.

Camera detections arrive in the robot frame. They are transformed into the odom frame
with the current wheel-odometry pose and smoothed with an exponential moving average,
so the robot remembers where things are after they leave the camera view.

The bay is described by the strip: its centre c and the unit normal n pointing INTO
the bay. The normal's direction is fixed the first time the strip is seen (pointing
away from the robot, because the robot starts outside the bay) and kept consistent
afterwards. From these:
    goal  = c + n * goal_depth        where an object should end up
    stage = c - n * stage_distance    a point straight in front of the opening
"""

from dataclasses import dataclass
import math

from .geometry import unit


@dataclass
class Track:
    x: float
    y: float
    last_seen: float   # time of the last accepted update (s)
    updates: int = 1


@dataclass
class Bay:
    cx: float
    cy: float
    nx: float          # unit normal into the bay
    ny: float
    last_seen: float
    updates: int = 1

    def point(self, depth: float):
        """Point `depth` metres along the normal from the strip centre (negative = in front)."""
        return self.cx + self.nx * depth, self.cy + self.ny * depth

    @property
    def axis(self):
        """Unit vector along the strip (normal rotated -90 deg)."""
        return self.ny, -self.nx


class WorldModel:
    """Smoothed object tracks and bay estimate."""

    def __init__(self, alpha: float = 0.3, jump_gate: float = 0.8, jump_confirm: int = 3):
        self.alpha = alpha              # EMA weight of a new measurement
        self.jump_gate = jump_gate      # measurements further than this are suspicious...
        self.jump_confirm = jump_confirm  # ...unless this many in a row agree (object moved)
        self.objects = {}
        self.bay = None
        self._jumps = {}

    def update_object(self, label: str, x: float, y: float, t: float) -> None:
        tr = self.objects.get(label)
        if tr is None:
            self.objects[label] = Track(x, y, t)
            return
        if math.hypot(x - tr.x, y - tr.y) > self.jump_gate and tr.updates >= 3:
            n = self._jumps.get(label, 0) + 1
            self._jumps[label] = n
            if n < self.jump_confirm:
                return
            self.objects[label] = Track(x, y, t)   # consistent jump: object really moved
            self._jumps[label] = 0
            return
        self._jumps[label] = 0
        a = self.alpha
        tr.x += a * (x - tr.x)
        tr.y += a * (y - tr.y)
        tr.last_seen = t
        tr.updates += 1

    def set_object(self, label: str, x: float, y: float, t: float) -> None:
        """Overwrite a track (e.g. with the predicted position after a push)."""
        self.objects[label] = Track(x, y, t, updates=3)

    def update_strip(self, cx: float, cy: float, axis_yaw: float, robot_xy, t: float) -> None:
        """Update the bay from a strip observation (centre and long-axis direction, odom frame)."""
        nx, ny = -math.sin(axis_yaw), math.cos(axis_yaw)   # perpendicular to the strip
        if self.bay is None:
            # Into the bay = away from the robot.
            if (cx - robot_xy[0]) * nx + (cy - robot_xy[1]) * ny < 0:
                nx, ny = -nx, -ny
            self.bay = Bay(cx, cy, nx, ny, t)
            return
        b = self.bay
        if nx * b.nx + ny * b.ny < 0:   # keep the established direction
            nx, ny = -nx, -ny
        a = self.alpha
        b.cx += a * (cx - b.cx)
        b.cy += a * (cy - b.cy)
        b.nx, b.ny = unit(b.nx + a * (nx - b.nx), b.ny + a * (ny - b.ny))
        b.last_seen = t
        b.updates += 1
