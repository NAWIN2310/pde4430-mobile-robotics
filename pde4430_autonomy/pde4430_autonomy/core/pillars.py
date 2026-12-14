"""Find pillars in a lidar scan, so routes and pushes can avoid them before getting close.

Before this, a pillar only became known to the planner after the robot had nearly hit it
(the obstacle-ahead reflex), so a route or a push could clip one it had not been close to.
The lidar sees every pillar all the time, though:

  * consecutive returns closer together than `max_gap` form a segment;
  * a pillar is a short, compact segment (at most `max_extent` across) whose middle BULGES
    TOWARDS THE ROBOT by at least `min_bulge`. Walls are long, or (a wall split up by pillars
    in front of it) short but straight; the lidar's 1 cm noise makes them look slightly bumpy
    but not bulged on average. Inside corners bulge away from the robot. Only returns within
    `max_range` are used, where the beams are dense enough to tell the difference;
  * returns on the bay (its walls) and on the objects (the large sphere reaches the lidar
    height) are removed first, so they are not mistaken for pillars.

The centre is estimated from the visible arc: the point of the segment nearest the robot,
pushed away from the robot by the pillar radius (half the segment's width, 0.1-0.25 m).
"""

import math

from .geometry import dist, dot


def segments(points, max_gap=0.12):
    """Split an ordered list of scan points into runs of nearby points."""
    out, cur = [], []
    for p in points:
        if cur and dist(p, cur[-1]) > max_gap:
            out.append(cur)
            cur = []
        cur.append(p)
    if cur:
        out.append(cur)
    return out


def on_bay(p, bay, margin=0.15):
    """True if p is on or next to the bay walls (inside the bay's outer rectangle)."""
    rel = (p[0] - bay.cx, p[1] - bay.cy)
    depth = dot(rel, (bay.nx, bay.ny))
    lat = dot(rel, bay.axis)
    return -margin <= depth <= 1.35 + margin and abs(lat) <= 0.55 + margin


def bulge(seg, robot):
    """Mean distance by which the segment's interior points stand out from the straight line
    between its ends, towards the robot (negative = away from it)."""
    (x0, y0), (x1, y1) = seg[0], seg[-1]
    L = math.hypot(x1 - x0, y1 - y0)
    if L < 1e-9 or len(seg) < 3:
        return 0.0
    nx, ny = -(y1 - y0) / L, (x1 - x0) / L                # a normal of the chord
    if (robot[0] - x0) * nx + (robot[1] - y0) * ny < 0:   # make it point at the robot
        nx, ny = -nx, -ny
    inner = seg[1:-1]
    return sum((px - x0) * nx + (py - y0) * ny for px, py in inner) / len(inner)


def find_pillars(points, robot, bay=None, objects=(), max_gap=0.12, max_extent=0.6,
                 min_points=4, min_range=0.35, max_range=3.0, min_bulge=0.03):
    """Pillar centres [(x, y, r)] from ordered scan points (odom frame).

    objects: [(x, y, radius)] to ignore (returns within radius + 0.15 of them).
    """
    keep = []
    for p in points:
        if not min_range <= dist(p, robot) <= max_range:
            keep.append(None)
            continue
        if bay is not None and on_bay(p, bay):
            keep.append(None)               # break the run so a wall does not join a pillar
            continue
        if any(dist(p, (ox, oy)) < r + 0.15 for ox, oy, r in objects):
            keep.append(None)
            continue
        keep.append(p)
    runs, cur = [], []
    for p in keep:
        if p is None:
            if cur:
                runs.append(cur)
            cur = []
        else:
            cur.append(p)
    if cur:
        runs.append(cur)

    pillars = []
    for run in runs:
        for seg in segments(run, max_gap):
            if len(seg) < min_points:
                continue
            width = dist(seg[0], seg[-1])
            if width > max_extent:
                continue                    # a wall, not a pillar
            if bulge(seg, robot) < min_bulge:
                continue                    # straight (wall) or hollow (corner)
            near = min(seg, key=lambda q: dist(q, robot))
            r = min(0.25, max(0.1, width / 2.0))
            d = dist(near, robot)
            ux, uy = (near[0] - robot[0]) / d, (near[1] - robot[1]) / d
            pillars.append((near[0] + ux * r, near[1] + uy * r, r))
    return pillars


def merge(known, found, same=0.3, cap=40, objects=()):
    """Add newly found pillar centres to the known list (no duplicates within `same` m).

    Known entries on top of an object (radius + 0.2) are dropped: before the camera has
    placed the large sphere, the lidar can take it for a pillar.
    """
    out = [k for k in known
           if all(math.hypot(k[0] - ox, k[1] - oy) > r + 0.2 for ox, oy, r in objects)]
    for x, y, _r in found:
        if all(math.hypot(x - kx, y - ky) > same for kx, ky in out):
            out.append((x, y))
    return out[-cap:]


class PillarMap:
    """Pillars confirmed by repeated sightings.

    A single noisy scan can make a short piece of wall look bulged; a real pillar shows up
    in the same place scan after scan. A candidate is promoted to a mapped pillar once it
    has been seen `confirm` times within `same` m.
    """

    def __init__(self, confirm=3, same=0.2, cap=40):
        self.confirm, self.same, self.cap = confirm, same, cap
        self.candidates = []          # [x, y, count]

    def update(self, known, found, objects=()):
        """Count new sightings; return the known list plus newly confirmed pillars, minus
        entries on top of objects."""
        for x, y, _r in found:
            for c in self.candidates:
                if math.hypot(x - c[0], y - c[1]) <= self.same:
                    n = c[2]
                    c[0], c[1], c[2] = (c[0] * n + x) / (n + 1), (c[1] * n + y) / (n + 1), n + 1
                    break
            else:
                self.candidates.append([x, y, 1])
        self.candidates = self.candidates[-200:]
        confirmed = [(c[0], c[1], 0.0) for c in self.candidates if c[2] >= self.confirm]
        return merge(known, confirmed, same=0.3, cap=self.cap, objects=objects)
