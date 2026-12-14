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
                 see_everything=False, pillars=(), bay_walls=False):
        self.pose = list(robot)
        self.objects = {k: list(v) for k, v in objects.items()}
        self.wm = WorldModel()
        self.noise = noise
        self.rng = random.Random(seed)
        self.see_everything = see_everything
        self.t = 0.0
        self.body_hits = 0
        self.wall_hits = 0
        self.pillars = list(pillars)     # (x, y, r) grey obstacles, unknown to the robot
        # Bay walls as chains of small circles: seen by the lidar and counted when the robot
        # body touches them (bay_walls=True; older checks ran without them).
        self.walls = []
        if bay_walls:
            n = 33
            for k in range(n):
                y = 1.6 + 1.3 * k / (n - 1)
                self.walls += [(-0.525, y, 0.03), (0.525, y, 0.03)]
            for k in range(28):
                self.walls.append((-0.55 + 1.1 * k / 27, 2.85, 0.03))
        self.robot_wall_hits = 0
        self._touching_wall = False
        self.pillar_hits = 0          # contacts while driving (APPROACH/SEARCH/...): must be 0
        self.push_contacts = 0        # contacts while pushing (lidar view blocked by the object)
        self._touching = False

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
            for px, py, pr in self.pillars:            # pillars do not move; count overlaps
                if math.hypot(obj[0] - px, obj[1] - py) < pr + spec.radius - 0.02:
                    self.wall_hits += 1
            if abs(obj[0]) < 0.6 + spec.radius and 1.6 < obj[1] < 2.9 and abs(abs(obj[0]) - 0.55) < 0.05 + spec.radius:
                self.wall_hits += 1

    def front_scan(self, centre=0.0, half=35):
        """(closest range, its bearing relative to the robot heading) in a lidar sector."""
        best, best_a = math.inf, 0.0
        x, y, th = self.pose
        lx, ly = x - 0.10 * math.cos(th), y - 0.10 * math.sin(th)
        circles = list(self.pillars) + self.walls
        if 'large_sphere' in self.objects:
            ox, oy = self.objects['large_sphere']
            circles.append((ox, oy, math.sqrt(0.3 ** 2 - 0.16 ** 2)))
        for k in range(-half, half + 1, 2):
            a = th + centre + math.radians(k)
            dx, dy = math.cos(a), math.sin(a)
            for cx, cy, r in circles:
                fx, fy = lx - cx, ly - cy
                b = fx * dx + fy * dy
                disc = b * b - (fx * fx + fy * fy - r * r)
                if disc >= 0:
                    t = -b - math.sqrt(disc)
                    if 0 < t < best:
                        best, best_a = t, centre + math.radians(k)
        return best, best_a

    def front_min(self, centre=0.0, half=35):
        """Closest lidar return in a sector (default: +/-35 deg front): pillars and the large sphere."""
        x, y, th0 = self.pose
        lx, ly = x - 0.10 * math.cos(th0), y - 0.10 * math.sin(th0)   # lidar 0.10 m behind base
        th = th0 + centre
        circles = list(self.pillars) + self.walls
        if 'large_sphere' in self.objects:
            ox, oy = self.objects['large_sphere']
            circles.append((ox, oy, math.sqrt(0.3 ** 2 - 0.16 ** 2)))   # slice at lidar height
        best = math.inf
        for k in range(-half, half + 1, 2):
            a = th + math.radians(k)
            dx, dy = math.cos(a), math.sin(a)
            for cx, cy, r in circles:
                fx, fy = lx - cx, ly - cy
                b = fx * dx + fy * dy
                disc = b * b - (fx * fx + fy * fy - r * r)
                if disc >= 0:
                    t = -b - math.sqrt(disc)
                    if t > 0:
                        best = min(best, t)
        return best

    def robot_hits_wall(self):
        return self.robot_hits_pillar(self.walls)

    def robot_hits_pillar(self, circles=None):
        """Exact overlap test between the robot footprint rectangle and each pillar circle."""
        for px, py, pr in (self.pillars if circles is None else circles):
            lx, ly = world_to_local(self.pose, px, py)
            cx = min(max(lx, -0.17), 0.324)          # closest point of the footprint rectangle
            cy = min(max(ly, -0.234), 0.234)
            if math.hypot(lx - cx, ly - cy) < pr:
                return True
        return False

    def snapshot(self):
        return Snapshot(t=self.t, pose=tuple(self.pose), objects=dict(self.wm.objects),
                        bay=self.wm.bay, front_min=self.front_min(),
                        rear_min=self.front_min(math.pi, 30),
                        left_min=self.front_min(math.pi / 2, 30),
                        right_min=self.front_min(-math.pi / 2, 30),
                        nearest_range=self.front_scan()[0], nearest_angle=self.front_scan()[1])

    def run(self, fsm: PushStateMachine, label: str, t_max: float = 400.0):
        """Run until the state machine stops. Lookouts in fsm.p must be in world frame."""
        fsm.start(label)
        while self.t < t_max:
            self.sense()
            v, w = fsm.step(self.snapshot())
            self.move(v, w)
            hit = self.robot_hits_pillar()
            if hit and not self._touching:          # count where each contact begins
                if fsm.state.value == 'PUSH':
                    self.push_contacts += 1
                else:
                    self.pillar_hits += 1
            self._touching = hit
            whit = bool(self.walls) and self.robot_hits_wall()
            if whit and not self._touching_wall:
                self.robot_wall_hits += 1
            self._touching_wall = whit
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
