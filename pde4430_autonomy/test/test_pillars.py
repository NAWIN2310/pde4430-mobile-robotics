import math

from pde4430_autonomy.core.pillars import PillarMap, find_pillars, merge
from pde4430_autonomy.core.world_model import Bay


def scan_of(circles=(), walls=(), robot=(0.0, 0.0), n=720, noise=0.0, seed=0, heading=0.0,
            fov=2 * math.pi):
    """Ordered ray-cast scan from `robot` against circles [(x, y, r)] and wall segments."""
    import random
    rng = random.Random(seed)
    pts = []
    for i in range(n):
        a = heading - fov / 2 + fov * i / (n - 1 if fov < 2 * math.pi else n)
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
            best += rng.gauss(0.0, noise)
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



ARENA = [((-4, -4), (4, -4)), ((4, -4), (4, 4)), ((4, 4), (-4, 4)), ((-4, 4), (-4, -4))]
PILLARS = [(-1.5, 1.2, .15), (1, -1.5, .25), (1.8, 1, .1), (-1.2, -0.8, .175), (-2.6, 0.6, .2),
           (-2.8, -2.5, .125), (2.5, -2, .225), (-0.5, -3.2, .15), (3, 1.5, .175)]


def test_real_lidar_noise_and_resolution_finds_pillars_not_walls():
    """Gazebo: with the lidar's 1 cm noise the first version mapped dozens of 'pillars' along
    the arena walls. Real resolution (333 beams over 5.8 rad), real noise, real layout."""
    false = 0
    for seed, (rx, ry, th) in enumerate([(0, -2.6, 1.57), (-2.0, -1.0, 0.5), (1.5, 0.0, 2.5),
                                          (-1.0, 0.5, -1.0), (2.0, -3.0, 2.0)]):
        pts = scan_of(circles=PILLARS, walls=ARENA, robot=(rx, ry), n=333, noise=0.01,
                      seed=seed, heading=th, fov=5.8)
        for x, y, _r in find_pillars(pts, (rx, ry)):
            if min(math.hypot(x - px, y - py) for px, py, _ in PILLARS) > 0.15:
                false += 1
    assert false == 0


def test_real_lidar_sees_nearby_pillars():
    found_any = 0
    for seed, (rx, ry, th) in enumerate([(0, -2.6, 1.57), (-2.0, -1.0, 0.5), (-1.0, 0.5, -1.0)]):
        pts = scan_of(circles=PILLARS, walls=ARENA, robot=(rx, ry), n=333, noise=0.01,
                      seed=seed, heading=th, fov=5.8)
        near = [p for p in PILLARS if math.hypot(p[0] - rx, p[1] - ry) < 2.0]
        found = find_pillars(pts, (rx, ry))
        for px, py, _ in near:
            found_any += any(math.hypot(x - px, y - py) < 0.15 for x, y, _ in found)
    assert found_any >= 4



def test_pillar_needs_repeated_sightings():
    pm = PillarMap(confirm=3)
    known = pm.update([], [(1.0, 1.0, 0.2)])
    known = pm.update(known, [(1.05, 1.0, 0.2), (3.0, -2.0, 0.1)])   # one-off noise at (3, -2)
    assert known == []
    known = pm.update(known, [(1.02, 0.98, 0.2)])
    assert len(known) == 1 and math.hypot(known[0][0] - 1.02, known[0][1] - 0.99) < 0.05
