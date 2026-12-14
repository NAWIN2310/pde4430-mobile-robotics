import math

from pde4430_autonomy.core.pillars import find_pillars, merge
from pde4430_autonomy.core.world_model import Bay


def scan_of(circles=(), walls=(), robot=(0.0, 0.0), n=720):
    """Ordered ray-cast scan from `robot` against circles [(x, y, r)] and wall segments."""
    pts = []
    for i in range(n):
        a = -math.pi + 2 * math.pi * i / n
        dx, dy = math.cos(a), math.sin(a)
        best = 6.0
        for cx, cy, r in circles:
            fx, fy = robot[0] - cx, robot[1] - cy
            b = fx * dx + fy * dy
            c = fx * fx + fy * fy - r * r
            disc = b * b - c
            if disc >= 0:
                t = -b - math.sqrt(disc)
                if 0 < t < best:
                    best = t
        for (x0, y0), (x1, y1) in walls:
            ex, ey = x1 - x0, y1 - y0
            den = dx * ey - dy * ex
            if abs(den) < 1e-9:
                continue
            t = ((x0 - robot[0]) * ey - (y0 - robot[1]) * ex) / den
            s = ((x0 - robot[0]) * dy - (y0 - robot[1]) * dx) / den
            if 0 < t < best and 0 <= s <= 1:
                best = t
        if best < 6.0:
            pts.append((robot[0] + best * dx, robot[1] + best * dy))
    return pts


def test_finds_a_pillar_near_its_centre():
    pts = scan_of(circles=[(1.5, 0.5, 0.15)])
    found = find_pillars(pts, (0.0, 0.0))
    assert len(found) == 1
    x, y, r = found[0]
    assert math.hypot(x - 1.5, y - 0.5) < 0.1 and 0.1 <= r <= 0.25


def test_long_walls_are_not_pillars():
    pts = scan_of(walls=[((-3, 2), (3, 2)), ((3, -2), (3, 2))])
    assert find_pillars(pts, (0.0, 0.0)) == []


def test_bay_walls_and_objects_are_ignored():
    bay = Bay(0.0, 2.0, 0.0, 1.0, 0.0)              # opening at y=2, bay towards +y
    walls = [((-0.55, 2.0), (-0.55, 3.3)), ((0.55, 2.0), (0.55, 3.3)), ((-0.55, 3.3), (0.55, 3.3))]
    ball = (1.0, -0.8, 0.3)
    pts = scan_of(circles=[ball, (-1.4, 0.3, 0.2)], walls=walls)
    found = find_pillars(pts, (0.0, 0.0), bay=bay, objects=[ball])
    assert len(found) == 1 and math.hypot(found[0][0] + 1.4, found[0][1] - 0.3) < 0.12


def test_merge_skips_duplicates():
    known = merge([], [(1.0, 1.0, 0.2)])
    known = merge(known, [(1.1, 1.05, 0.2), (3.0, 0.0, 0.1)])
    assert len(known) == 2


def test_wall_pieces_between_pillars_are_not_pillars():
    # A wall seen past two pillars comes in short straight pieces.
    pts = scan_of(circles=[(0.0, 1.2, 0.15), (0.6, 1.2, 0.15)], walls=[((-0.4, 2.0), (1.0, 2.0))])
    found = find_pillars(pts, (0.0, 0.0))
    assert len(found) == 2


def test_known_object_removes_a_pillar_mistaken_for_it():
    known = merge([], [(2.65, -2.14, 0.25)])
    known = merge(known, [], objects=[(2.68, -2.21, 0.3)])
    assert known == []
