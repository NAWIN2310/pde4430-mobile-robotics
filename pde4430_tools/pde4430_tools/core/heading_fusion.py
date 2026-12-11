"""Wheel odometry + gyro: dead reckoning that does not drift when the wheels slip.

Wheel odometry gets distance travelled about right, but its heading comes from the
difference between the two wheel speeds, so every slip while spinning on the spot
adds a heading error that never goes away. A 45 degree error turns a push toward
the bay into a push across the arena.

The IMU's gyro measures the turn rate of the chassis directly, independent of the
wheels. This module takes:
    heading  from integrating the gyro z rate (falls back to the wheel heading change
             while no gyro data is arriving, so it still works without an IMU)
    distance from the wheel odometry, projected onto the wheels' own direction of travel
and integrates the position along the fused heading.
"""

from dataclasses import dataclass, field
import math


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class FusedPose:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


@dataclass
class HeadingFusion:
    gyro_timeout: float = 0.5      # s without gyro data before falling back to wheel heading
    max_gyro_dt: float = 0.2       # s; longer gaps between gyro samples are not integrated
    pose: FusedPose = field(default_factory=FusedPose)
    _last_gyro_t: float = None
    _last_gyro_rate: float = 0.0
    _gyro_yaw: float = 0.0         # integrated gyro heading
    _gyro_used: float = 0.0        # part of _gyro_yaw already applied to the pose
    _wheel: tuple = None           # last wheel pose (x, y, yaw)

    def gyro(self, t: float, rate_z: float) -> None:
        """Gyro sample: chassis turn rate about z (rad/s) at time t (s)."""
        if self._last_gyro_t is not None:
            dt = t - self._last_gyro_t
            if 0.0 < dt <= self.max_gyro_dt:
                # Trapezoidal integration between samples.
                self._gyro_yaw += 0.5 * (rate_z + self._last_gyro_rate) * dt
        self._last_gyro_t = t
        self._last_gyro_rate = rate_z

    def gyro_alive(self, t: float) -> bool:
        return self._last_gyro_t is not None and t - self._last_gyro_t <= self.gyro_timeout

    def wheel(self, t: float, x: float, y: float, yaw: float) -> FusedPose:
        """Wheel-odometry pose sample; returns the updated fused pose."""
        if self._wheel is None:
            # Start where the wheel odometry starts (the spawn pose, normally the origin).
            self._wheel = (x, y, yaw)
            self._gyro_used = self._gyro_yaw
            self.pose = FusedPose(x, y, yaw)
            return self.pose
        wx, wy, wyaw = self._wheel
        # Distance driven, signed, along the wheels' own heading (sideways slip ignored).
        ds = (x - wx) * math.cos(wyaw) + (y - wy) * math.sin(wyaw)
        if self.gyro_alive(t):
            dyaw = self._gyro_yaw - self._gyro_used
        else:
            dyaw = wrap(yaw - wyaw)
        self._gyro_used = self._gyro_yaw
        mid = self.pose.yaw + 0.5 * dyaw
        self.pose.x += ds * math.cos(mid)
        self.pose.y += ds * math.sin(mid)
        self.pose.yaw = wrap(self.pose.yaw + dyaw)
        self._wheel = (x, y, yaw)
        return self.pose
