import math

from pde4430_autonomy.core.bay_align import depth_offset, lateral_offset, scan_to_points
from pde4430_autonomy.core.world_model import Bay


def wall_points(true_cx, faces=(0.55,), depths=None, side=1.0):
    """Points on a bay side wall face of a bay centred at (true_cx, 0), normal +y."""
    depths = depths or [0.2 + 0.05 * i for i in range(20)]
    return [(true_cx + side * f, d) for f in faces for d in depths]


def test_zero_when_bay_is_where_we_think():
    bay = Bay(0.0, 0.0, 0.0, 1.0, 0.0)          # normal +y, axis = (1, 0)
    assert abs(lateral_offset(wall_points(0.0), bay)) < 1e-9


def test_measures_sideways_error_from_either_wall_face():
    bay = Bay(0.0, 0.0, 0.0, 1.0, 0.0)
    for true_cx in (-0.2, 0.15):
        # Robot outside the +x wall sees its outside face; robot between the walls sees the
        # inside face of the -x wall.
        for faces, side, robot in (((0.55,), 1.0, (1.2, -0.6)), ((0.50,), -1.0, (0.0, -0.6))):
            err = lateral_offset(wall_points(true_cx, faces, side=side), bay, robot=robot)
            assert abs(err - true_cx) < 1e-6, (true_cx, faces, err)


def test_ignores_points_outside_the_wall_band_and_needs_enough_points():
    bay = Bay(0.0, 0.0, 0.0, 1.0, 0.0)
    far = [(2.0, 0.5)] * 30                      # something else in the arena
    in_front = [(0.55, -0.5)] * 30               # in front of the strip, not a side wall
    assert lateral_offset(far + in_front, bay) is None
    assert lateral_offset(wall_points(0.0)[:5], bay) is None


def test_scan_to_points_places_returns_in_odom():
    # Robot at (1, 2) facing +x; one beam straight ahead at 1 m from the lidar (-0.1 m).
    pts = scan_to_points((1.0, 2.0, 0.0), [1.0], 0.0, 0.01, lidar_x=-0.10, step=1)
    assert abs(pts[0][0] - 1.9) < 1e-9 and abs(pts[0][1] - 2.0) < 1e-9
    pts = scan_to_points((0.0, 0.0, math.pi / 2), [1.0], 0.0, 0.01, lidar_x=0.0, step=1)
    assert abs(pts[0][0]) < 1e-9 and abs(pts[0][1] - 1.0) < 1e-9



def test_back_wall_gives_the_real_depth_beside_the_large_sphere():
    bay = Bay(0.0, 0.0, 0.0, 1.0, 0.0)          # normal +y
    for true_shift in (0.0, -0.3, 0.2):
        # back wall at depth 1.2 + true_shift, seen either side of the sphere (|x| 0.3-0.47)
        pts = [(x, 1.2 + true_shift) for x in [-0.46, -0.42, -0.38, -0.34, -0.30,
                                                0.30, 0.34, 0.38, 0.42, 0.46]]
        sphere = [(0.25 * math.cos(a), 0.88 + true_shift - 0.25 * math.sin(a)) for a in
                  [i * 0.3 for i in range(11)]]
        err = depth_offset(pts + sphere, bay)
        assert abs(err - true_shift) < 1e-6, (true_shift, err)
