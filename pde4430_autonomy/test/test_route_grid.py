import math

from pde4430_autonomy.core.geometry import dist, point_segment_distance
from pde4430_autonomy.core.route_grid import grid_route


def _clear(path, start, circles):
    prev = start
    for wp in path:
        for c, k in circles:
            assert point_segment_distance(c, prev, wp) >= k - 1e-6
        prev = wp


def test_straight_line_when_nothing_in_the_way():
    path = grid_route((0.0, 0.0), (2.0, 0.0), [((0.0, 2.0), 0.5)])
    assert path == [(2.0, 0.0)]


def test_goes_round_a_wall_of_circles():
    wall = [((1.0, y / 10), 0.3) for y in range(-15, 16)]
    path = grid_route((0.0, 0.0), (2.0, 0.0), wall)
    assert path is not None and path[-1] == (2.0, 0.0)
    _clear(path, (0.0, 0.0), wall)
    assert max(abs(p[1]) for p in path) > 1.5          # had to go round the end


def test_no_way_through_returns_none():
    ring = [((math.cos(a / 20 * 2 * math.pi) * 1.0, math.sin(a / 20 * 2 * math.pi) * 1.0), 0.3)
            for a in range(20)]
    assert grid_route((0.0, 0.0), (3.0, 0.0), ring) is None


def test_circles_round_start_or_goal_are_ignored():
    path = grid_route((0.0, 0.0), (2.0, 0.0), [((0.0, 0.0), 0.5), ((2.0, 0.0), 0.5)])
    assert path == [(2.0, 0.0)]
