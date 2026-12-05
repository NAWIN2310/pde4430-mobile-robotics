"""Very small 2D simulator for testing the push state machine without Gazebo.

* Robot: unicycle model integrated at 20 Hz.
* Plough contact: an object inside the V region in front of the robot is pushed so it
  sits at the seated offset, and the V slowly centres it sideways.
* Camera: an object (or the strip) is "seen" if it is within +/-0.6 rad of the camera
  axis and 0.3-5 m away; seen positions (with optional noise) go into the real
  WorldModel, exactly as the world_model node does.
* Bay: strip centre (0, 1.6), opening facing -y, walls at x = +/-0.55 (as in the world file).

It is a logic test, not a physics test: friction, rolling and collisions with walls
and obstacles are not modelled (wall hits are only counted).
"""

import math
import random

from pde4430_autonomy.core.geometry import local_to_world, world_to_local, wrap
from pde4430_autonomy.core.push_fsm import OBJECTS, Params, PushStateMachine, Snapshot
from pde4430_autonomy.core.world_model import WorldModel

STRIP = (0.0, 1.6)
CAM_X = -0.135
FOV = 0.6
DT = 0.05


def world_params(robot=(0.0, -2.677, math.pi / 2), **overrides) -> Params:
    """Params whose odom-frame lookout points are converted to this sim's world frame.

    On the real robot odom starts at the spawn pose; the sim works in world coordinates.
    """
    p = Params(**overrides)
    p.lookouts = tuple(local_to_world(robot, ox, oy) for ox, oy in p.lookouts)
    return p


class KinematicSim:
    def __init__(self, objects, robot=(0.0, -2.677, math.pi / 2), noise=0.0, seed=0,
                 see_everything=False):
        self.pose = list(robot)
        self.objects = {k: list(v) for k, v in objects.items()}
        self.wm = WorldModel()
        self.noise = noise
        self.rng = random.Random(seed)
        self.see_everything = see_everything
        self.t = 0.0
        self.body_hits = 0
        self.wall_hits = 0

    # -------------------------------------------------------------- sensing
    def _visible(self, wx, wy):
        cx, cy = local_to_world(self.pose, CAM_X, 0.0)
        d = math.hypot(wx - cx, wy - cy)
        b = wrap(math.atan2(wy - cy, wx - cx) - self.pose[2])
        return self.see_everything or (0.3 < d < 5.0 and abs(b) < FOV)

    def sense(self):
        for label, (x, y) in self.objects.items():
            if self._visible(x, y):
                n = lambda: self.rng.gauss(0.0, self.noise)  # noqa: E731
                self.wm.update_object(label, x + n(), y + n(), self.t)
        if self._visible(*STRIP):
            self.wm.update_strip(STRIP[0], STRIP[1], 0.0, self.pose[:2], self.t)

    # -------------------------------------------------------------- physics
    def move(self, v, w):
        x, y, th = self.pose
        self.pose = [x + v * math.cos(th) * DT, y + v * math.sin(th) * DT, wrap(th + w * DT)]
        for label, obj in self.objects.items():
            spec = OBJECTS[label]
            lx, ly = world_to_local(self.pose, *obj)
            mouth = 0.23 + 0.3 * spec.radius
            if 0.0 < lx < spec.seated and abs(ly) < mouth:
                lx, ly = spec.seated, ly * 0.9               # pushed and centred by the V
                obj[0], obj[1] = local_to_world(self.pose, lx, ly)
            elif -0.2 < lx < 0.13 and abs(ly) < 0.24 + spec.radius:
                self.body_hits += 1                          # object overlapping the chassis
            if abs(obj[0]) < 0.6 + spec.radius and 1.6 < obj[1] < 2.9 and abs(abs(obj[0]) - 0.55) < 0.05 + spec.radius:
                self.wall_hits += 1

    def front_min(self):
        return math.inf

    def snapshot(self):
        return Snapshot(t=self.t, pose=tuple(self.pose), objects=dict(self.wm.objects),
                        bay=self.wm.bay, front_min=self.front_min())

    def run(self, fsm: PushStateMachine, label: str, t_max: float = 400.0):
        """Run until the state machine stops. Lookouts in fsm.p must be in world frame."""
        fsm.start(label)
        while self.t < t_max:
            self.sense()
            v, w = fsm.step(self.snapshot())
            self.move(v, w)
            self.t += DT
            if not fsm.active:
                break
        return fsm


def overlapping(objects):
    """Pairs of objects whose footprints overlap (the sim does not stop this happening)."""
    labels = list(objects)
    out = []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            gap = math.hypot(objects[a][0] - objects[b][0], objects[a][1] - objects[b][1])
            if gap < OBJECTS[a].radius + OBJECTS[b].radius:
                out.append((a, b))
    return out


def in_bay(label, xy):
    r = OBJECTS[label].radius
    return abs(xy[0]) <= 0.5 - r and xy[1] - r >= 1.65 and xy[1] + r <= 2.8
