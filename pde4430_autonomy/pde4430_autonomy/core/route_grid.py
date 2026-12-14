"""Shortest route around keep-out circles: A* on a 0.1 m grid, then straightened.

The planner's first choice is still `detour()` (insert a waypoint beside each circle the
straight line clips). With many circles close together (pillars, the bay walls, the other
objects in the bay) that local fix can flail: in Gazebo it routed the robot past the end of
a bay wall and it stopped there. When the detour is not clear, this search is used instead:
it always finds a way through if one exists.

ROS-free, plain Python.
"""

import heapq
import math

from .geometry import dist, point_segment_distance

CELL = 0.1
BOUND = 3.6          # arena walls at +/-4 m: robot centre stays 0.4 m off them
MARGIN = 0.04        # grid cells are blocked slightly wider than the circles


def _free(p, circles, margin=0.0):
    return all(dist(p, c) >= k + margin for c, k in circles)


def _clear_segment(a, b, circles, margin=0.0):
    return all(point_segment_distance(c, a, b) >= k + margin for c, k in circles)


def grid_route(start, goal, circles, cell=CELL, bound=BOUND):
    """Waypoints from start to goal (goal included, start not) staying out of the circles,
    or None if there is no way. circles: [((x, y), radius)]. Circles that contain the start
    or the goal are ignored (the robot is leaving or entering them on purpose)."""
    circles = [(c, k) for c, k in circles if dist(c, start) >= k and dist(c, goal) >= k]
    n = int(round(2 * bound / cell)) + 1

    def to_cell(p):
        return (min(n - 1, max(0, int(round((p[0] + bound) / cell)))),
                min(n - 1, max(0, int(round((p[1] + bound) / cell)))))

    def to_xy(ij):
        return (ij[0] * cell - bound, ij[1] * cell - bound)

    blocked = set()
    for (cx, cy), k in circles:
        r = k + MARGIN
        i0, j0 = to_cell((cx - r, cy - r))
        i1, j1 = to_cell((cx + r, cy + r))
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                x, y = to_xy((i, j))
                if math.hypot(x - cx, y - cy) < r:
                    blocked.add((i, j))
    s, g = to_cell(start), to_cell(goal)
    blocked.discard(s)
    blocked.discard(g)

    steps = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    best = {s: 0.0}
    came = {}
    heap = [(math.hypot(g[0] - s[0], g[1] - s[1]), 0.0, s)]
    while heap:
        _, cost, cur = heapq.heappop(heap)
        if cur == g:
            break
        if cost > best.get(cur, math.inf):
            continue
        for di, dj, c in steps:
            nb = (cur[0] + di, cur[1] + dj)
            if not (0 <= nb[0] < n and 0 <= nb[1] < n) or nb in blocked:
                continue
            nc = cost + c
            if nc < best.get(nb, math.inf):
                best[nb] = nc
                came[nb] = cur
                heapq.heappush(heap, (nc + math.hypot(g[0] - nb[0], g[1] - nb[1]), nc, nb))
    if g not in best:
        return None
    cells = [g]
    while cells[-1] != s:
        cells.append(came[cells[-1]])
    pts = [tuple(start)] + [to_xy(ij) for ij in reversed(cells[:-1])][:-1] + [tuple(goal)]

    # Straighten: from each kept point jump to the furthest point still in clear sight.
    out, i = [], 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not _clear_segment(pts[i], pts[j], circles, 0.01):
            j -= 1
        out.append(pts[j])
        i = j
    return out
