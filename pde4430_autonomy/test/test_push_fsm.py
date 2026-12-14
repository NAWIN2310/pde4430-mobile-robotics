"""End-to-end logic tests of the push state machine in the kinematic simulator."""

import math
from types import SimpleNamespace
import random

import pytest

from kinematic_sim import KinematicSim, in_bay, overlapping, world_params
from pde4430_autonomy.core.geometry import dist, point_segment_distance
from pde4430_autonomy.core.push_fsm import PushStateMachine, State

# Default object positions in the assessment_bay world (README of the world package).
DEFAULT = {'large_sphere': (2.2, 0.0), 'small_sphere': (-2.2, -1.5), 'cylinder': (-2.5, 2.5)}


@pytest.mark.parametrize('label', list(DEFAULT))
def test_delivers_each_object_from_default_layout(label):
    sim = KinematicSim(DEFAULT)
    fsm = sim.run(PushStateMachine(world_params()), label)
    assert fsm.state == State.DONE, fsm.message
    assert in_bay(label, sim.objects[label]), sim.objects[label]
    assert sim.body_hits == 0
    assert sim.wall_hits == 0


@pytest.mark.parametrize('label', list(DEFAULT))
def test_delivers_with_noisy_detections(label):
    sim = KinematicSim(DEFAULT, noise=0.03, seed=1)
    fsm = sim.run(PushStateMachine(world_params()), label)
    assert fsm.state == State.DONE, fsm.message
    assert in_bay(label, sim.objects[label]), sim.objects[label]


def test_object_already_lined_up_uses_one_leg():
    sim = KinematicSim({'small_sphere': (-0.20, 0.0)})   # on its slot line (x = -0.22)
    fsm = sim.run(PushStateMachine(world_params()), 'small_sphere')
    assert fsm.state == State.DONE
    assert len(fsm.legs) == 1
    assert in_bay('small_sphere', sim.objects['small_sphere'])


def test_random_layouts():
    rng = random.Random(42)
    failures = []
    for i in range(15):
        while True:
            x, y = rng.uniform(-3.2, 3.2), rng.uniform(-1.8, 3.2)
            if not (abs(x) < 1.3 and y > 1.0) and math.hypot(x, y + 2.6) > 1.0:
                break
        label = rng.choice(list(DEFAULT))
        sim = KinematicSim({label: (x, y)}, noise=0.02, seed=i)
        fsm = sim.run(PushStateMachine(world_params()), label)
        if fsm.state != State.DONE or not in_bay(label, sim.objects[label]) or sim.body_hits:
            failures.append((label, (round(x, 2), round(y, 2)), fsm.state, fsm.message))
    assert not failures, failures


def test_search_finds_object_behind_robot():
    # Object behind the start pose: must rotate to find it.
    sim = KinematicSim({'small_sphere': (0.5, -3.6)})
    fsm = PushStateMachine(world_params())
    fsm.start('small_sphere')
    states = set()
    for _ in range(2000):
        sim.sense()
        v, w = fsm.step(sim.snapshot())
        states.add(fsm.state)
        sim.move(v, w)
        sim.t += 0.05
        if fsm.state == State.APPROACH:
            break
    assert State.SEARCH in states and fsm.state == State.APPROACH


def test_search_gives_up_when_nothing_found():
    sim = KinematicSim({})          # no objects at all
    fsm = sim.run(PushStateMachine(world_params()), 'cylinder', t_max=600)
    assert fsm.state == State.FAILED
    assert 'cylinder' in fsm.message or 'bay' in fsm.message


def test_blocked_by_obstacle_during_approach():
    class Blocked(KinematicSim):
        def front_min(self, centre=0.0, half=35):
            return 0.2 if (self.t > 3.0 and centre == 0.0) else math.inf

    sim = Blocked(DEFAULT)
    fsm = sim.run(PushStateMachine(world_params()), 'large_sphere', t_max=60)
    assert fsm.state == State.BLOCKED


def test_unknown_target_fails():
    fsm = PushStateMachine()
    fsm.start('teapot')
    assert fsm.state == State.FAILED


def test_already_in_bay_is_done_immediately():
    sim = KinematicSim({'cylinder': (0.0, 2.2)}, see_everything=True)
    fsm = sim.run(PushStateMachine(world_params()), 'cylinder', t_max=5)
    assert fsm.state == State.DONE
    assert 'in the bay' in fsm.message


@pytest.mark.parametrize('layout_seed', [None, 3, 11, 19, 29, 47])
def test_deliver_all_three_in_sequence(layout_seed):
    """Deliver every object (large sphere first), without driving through the others."""
    objects = random_layout(layout_seed)
    sim = KinematicSim(objects, noise=0.02)
    fsm = PushStateMachine(world_params())   # one instance, as in the push_controller node
    for label in ('large_sphere', 'small_sphere', 'cylinder'):
        sim.run(fsm, label, t_max=sim.t + 600)
        assert fsm.state == State.DONE, (label, fsm.message)
    assert all(in_bay(label, sim.objects[label]) for label in objects), sim.objects
    assert not overlapping(sim.objects), sim.objects   # each object has its own slot
    assert sim.body_hits == 0


def test_refuses_to_plough_through_blocking_object():
    """Known limitation: the small sphere sits on the large sphere's push path (seed 7).

    The state machine stops with a clear message instead of pushing both at once;
    the operator moves the blocker (teleop) and restarts.
    """
    sim = KinematicSim(random_layout(7), noise=0.02)
    fsm = sim.run(PushStateMachine(world_params()), 'large_sphere', t_max=600)
    assert fsm.state == State.FAILED
    assert 'blocked by small_sphere' in fsm.message
    assert sim.body_hits == 0


@pytest.mark.parametrize('layout_seed', range(60, 90))
def test_never_drives_through_objects(layout_seed):
    """Whatever the outcome (delivered, blocked, failed), the robot never hits an object
    with its body, never leaves objects overlapping, and never loops forever."""
    sim = KinematicSim(random_layout(layout_seed), noise=0.02, seed=layout_seed)
    fsm = PushStateMachine(world_params())
    for label in ('large_sphere', 'small_sphere', 'cylinder'):
        sim.run(fsm, label, t_max=sim.t + 900)
        assert not fsm.active, (label, fsm.state, fsm.message)
    assert sim.body_hits == 0
    assert not overlapping(sim.objects)


def random_layout(seed):
    """Default layout, or three random object positions away from the bay, start and each other."""
    objects = dict(DEFAULT)
    if seed is None:
        return objects
    rng = random.Random(seed)
    for label in objects:
        while True:
            x, y = rng.uniform(-3.2, 3.2), rng.uniform(-1.8, 3.2)
            far = all(math.hypot(x - ox, y - oy) > 1.2 for ox, oy in objects.values())
            if not (abs(x) < 1.3 and y > 1.0) and math.hypot(x, y + 2.6) > 1.0 and far:
                objects[label] = (x, y)
                break
    return objects


# ---------------------------------------------------------------- unknown obstacles (pillars)

def test_goes_around_pillar_on_route():
    """A grey pillar sits on the straight route from the start to the large sphere's pre-push pose."""
    pillar = (1.46, -1.45, 0.2)
    sim = KinematicSim(DEFAULT, pillars=[pillar])
    fsm = sim.run(PushStateMachine(world_params()), 'large_sphere', t_max=900)
    assert fsm.state == State.DONE, fsm.message
    assert in_bay('large_sphere', sim.objects['large_sphere'])
    assert fsm.obstacles, 'the pillar should have been recorded'
    assert sim.pillar_hits == 0 and sim.body_hits == 0


def test_large_sphere_ahead_is_not_recorded_as_obstacle():
    """Robot starts right behind the large sphere, facing it: lidar sees the sphere itself."""
    sim = KinematicSim({'large_sphere': (0.0, -1.9)}, robot=(0.0, -2.677, math.pi / 2),
                       see_everything=True)
    fsm = PushStateMachine(world_params())
    fsm.start('large_sphere')
    for _ in range(400):
        sim.sense()
        v, w = fsm.step(sim.snapshot())
        sim.move(v, w)
        sim.t += 0.05
    assert fsm.obstacles == []
    assert fsm.state not in (State.BLOCKED, State.FAILED), fsm.message


@pytest.mark.parametrize('seed', range(100, 120))
def test_random_pillars_never_hit_and_never_hang(seed):
    """Nine random pillars (like the world's obstacles): the robot may deliver, or stop with
    BLOCKED/FAILED, but it must never drive into a pillar or loop forever.

    Known limitation: while pushing the large sphere the lidar cannot see past it, so a pillar
    right beside the push line can be brushed (counted separately in push_contacts)."""
    rng = random.Random(seed)
    objects = random_layout(seed)
    pillars = []
    while len(pillars) < 9:
        x, y = rng.uniform(-3.5, 3.5), rng.uniform(-2.0, 3.5)
        clear = all(math.hypot(x - ox, y - oy) > 0.8 for ox, oy in objects.values())
        if clear and not (abs(x) < 1.0 and y > 0.3) and math.hypot(x, y + 2.68) > 1.0:
            pillars.append((x, y, 0.2))
    sim = KinematicSim({'large_sphere': objects['large_sphere']}, noise=0.02, seed=seed,
                       pillars=pillars)
    fsm = sim.run(PushStateMachine(world_params()), 'large_sphere', t_max=1500)
    assert not fsm.active, (fsm.state, fsm.message)
    assert sim.pillar_hits == 0, fsm.message


# The nine grey pillars of the assessment_bay world (pose x, y and radius from the world SDF).
WORLD_PILLARS = [(-1.5, 1.2, 0.15), (1.0, -1.5, 0.25), (1.8, 1.0, 0.1), (-1.2, -0.8, 0.175),
                 (-2.6, 0.6, 0.2), (-2.8, -2.5, 0.125), (2.5, -2.0, 0.225), (-0.5, -3.2, 0.15),
                 (3.0, 1.5, 0.175)]


def test_real_world_default_layout_all_three():
    """The actual arena: default object positions and the world's pillars."""
    sim = KinematicSim(dict(DEFAULT), noise=0.02, pillars=WORLD_PILLARS)
    fsm = PushStateMachine(world_params())
    for label in ('large_sphere', 'small_sphere', 'cylinder'):
        sim.run(fsm, label, t_max=sim.t + 1500)
        assert fsm.state == State.DONE, (label, fsm.message)
    assert all(in_bay(label, sim.objects[label]) for label in DEFAULT), sim.objects
    assert sim.pillar_hits == 0
    assert not overlapping(sim.objects)


# ---------------------------------------------------------------- claw gripper sequence

def _claw_trace(label, objects):
    """Run a delivery and record (state, gripper mode, distance backed, time) every step."""
    sim = KinematicSim(objects, see_everything=True)
    fsm = PushStateMachine(world_params())
    fsm.start(label)
    trace = []
    while sim.t < 600:
        sim.sense()
        v, w = fsm.step(sim.snapshot())
        trace.append((fsm.state, fsm.gripper, v))
        sim.move(v, w)
        sim.t += 0.05
        if not fsm.active:
            break
    return fsm, trace


@pytest.mark.parametrize('label,hold', [('small_sphere', 'grip'), ('cylinder', 'grip'),
                                        ('large_sphere', 'cage')])
def test_claw_sequence(label, hold):
    fsm, trace = _claw_trace(label, {label: DEFAULT[label]})
    assert fsm.state == State.DONE, fsm.message
    modes_in = lambda st: {g for s, g, _ in trace if s == st}  # noqa: E731
    # Approach: folded all the way. Align: turn with claws folded, then stop and open.
    assert modes_in(State.APPROACH) == {'fold'}
    align = [(g, v) for s, g, v in trace if s == State.ALIGN]
    assert align[0][0] == 'fold' and align[-1][0] == 'open'
    assert all(v == 0.0 for g, v in align if g == 'open')     # opens only while standing still
    # Open, then hold once it reaches the plate (the large sphere may be hugged ('guide')
    # for a moment until there is room to unfold the fingertips into the cage).
    allowed = {'open', hold} | ({'guide'} if hold == 'cage' else set())
    assert {'open', hold} <= modes_in(State.PUSH) <= allowed
    push = [g for s, g, _ in trace if s == State.PUSH]
    assert push[0] == 'open' and push[-1] == hold
    # Back-off: let go and stand still first, reverse, fold only at the end. Small objects
    # are released with a narrow opening (fits between the bay walls).
    let_go = 'unhook' if label == 'large_sphere' else 'release'
    back = [(g, v) for s, g, v in trace if s == State.BACK_OFF]
    assert back[0] == (let_go, 0.0)
    first_reverse = next(i for i, (_, v) in enumerate(back) if v < 0)
    assert all(g == let_go for g, _ in back[:first_reverse])
    assert back[-1][0] == 'fold'
    assert trace[-1][1] == 'fold'


def test_claws_open_early_only_near_prepush():
    fsm = PushStateMachine(world_params())
    fsm.p.open_early = 1.0               # optional behaviour (off by default)
    fsm.start('small_sphere')
    sim = KinematicSim({'small_sphere': DEFAULT['small_sphere']}, see_everything=True)
    while fsm.state != State.APPROACH and sim.t < 60:
        sim.sense(); v, w = fsm.step(sim.snapshot()); sim.move(v, w); sim.t += 0.05
    snap = sim.snapshot()
    pre = fsm.legs[fsm.leg_i].prepush
    snap.pose = (pre[0] - 3.0, pre[1], 0.0)            # far away: folded
    assert not fsm._opening_early(snap)
    snap.pose = (pre[0] - 0.5, pre[1], 0.0)            # close: open...
    snap.left_min = snap.right_min = 2.0
    assert fsm._opening_early(snap)
    snap.left_min = 0.2                                # ...but not with a pillar alongside
    assert not fsm._opening_early(snap)


def test_claws_do_not_start_opening_next_to_the_object():
    fsm = PushStateMachine(world_params())
    fsm.start('small_sphere')
    sim = KinematicSim({'small_sphere': DEFAULT['small_sphere']}, see_everything=True)
    while fsm.state != State.APPROACH and sim.t < 60:
        sim.sense(); v, w = fsm.step(sim.snapshot()); sim.move(v, w); sim.t += 0.05
    snap = sim.snapshot()
    snap.left_min = snap.right_min = 2.0
    obj = fsm.object_estimate(snap)
    pre = fsm.legs[fsm.leg_i].prepush
    snap.pose = (pre[0], pre[1], 0.0)
    fsm.gripper = 'fold'
    # Put the robot 0.4 m from the ball, still near the pre-push pose: must stay folded.
    fsm.p.open_early = 5.0               # "near the pre-push pose" for sure
    snap.pose = (obj[0] - 0.4, obj[1], 0.0)
    assert dist(snap.pose[:2], pre) <= fsm.p.open_early
    assert not fsm._opening_early(snap)
    fsm.gripper = 'open'                 # already open: stays open
    assert fsm._opening_early(snap)


@pytest.mark.parametrize('label', ['small_sphere', 'cylinder'])
def test_small_objects_are_carried_through_both_legs(label):
    """Grab once, turn while holding at the stage point, push in: no second approach."""
    fsm, trace = _claw_trace(label, {label: DEFAULT[label]})
    assert fsm.state == State.DONE, fsm.message
    states = [s for s, _, _ in trace]
    if len(fsm.legs) == 2:
        assert State.TURN in states
        assert all(g == 'grip' for s, g, _ in trace if s == State.TURN)
        assert states.count(State.ALIGN) and states[states.index(State.TURN):].count(State.APPROACH) == 0
    assert sum(1 for a, b in zip(states, states[1:]) if a != State.BACK_OFF and b == State.BACK_OFF) == 1


def test_large_sphere_carried_through_on_an_arc():
    """The large sphere is hugged (guide) through the turn, which is driven forward on an arc."""
    fsm, trace = _claw_trace('large_sphere', {'large_sphere': DEFAULT['large_sphere']})
    assert fsm.state == State.DONE, fsm.message
    turn = [(g, v) for s, g, v in trace if s == State.TURN]
    if len(fsm.legs) == 2:
        assert turn and all(g == 'cage' for g, _ in turn)   # fingertips round it all the way
        assert all(v > 0 for _, v in turn[1:-1])     # moving forward while turning


def test_cage_waits_for_room_to_unfold_the_fingertips():
    fsm = PushStateMachine(world_params())
    fsm.target = 'large_sphere'
    snap = SimpleNamespace(left_min=0.3, right_min=2.0)
    fsm.gripper = 'guide'
    assert fsm._hold_large(snap) == 'guide'      # a pillar 0.3 m to the side: not yet
    snap.left_min = 1.0
    assert fsm._hold_large(snap) == 'cage'
    snap.left_min = 0.3
    fsm.gripper = 'cage'
    assert fsm._hold_large(snap) == 'cage'       # already round the sphere: keep holding
    fsm.p.cage = 0
    assert fsm._hold_large(snap) == 'guide'      # fingertips switched off


@pytest.mark.parametrize('label', ['large_sphere', 'small_sphere', 'cylinder'])
def test_pillar_on_the_push_line_is_pushed_round_not_failed(label):
    """Gazebo: the cylinder FAILED with 'push path blocked by an obstacle' (a pillar on the
    push line). Now the object is pushed round it (3 legs) and still delivered."""
    probe = PushStateMachine(world_params())
    probe.start(label)
    sim = KinematicSim({label: DEFAULT[label]}, see_everything=True)
    while probe.state in (State.SEARCH, State.PLAN) and sim.t < 60:
        sim.sense(); v, w = probe.step(sim.snapshot()); sim.move(v, w); sim.t += 0.05
    leg = probe.legs[0]
    pillar = ((leg.obj_start[0] + leg.obj_end[0]) / 2, (leg.obj_start[1] + leg.obj_end[1]) / 2)

    fsm = PushStateMachine(world_params())
    fsm.start(label)
    fsm.obstacles = [pillar]
    sim = KinematicSim({label: DEFAULT[label]}, see_everything=True)
    while fsm.active and sim.t < 400:
        sim.sense(); v, w = fsm.step(sim.snapshot()); sim.move(v, w); sim.t += 0.05
    assert fsm.state == State.DONE, fsm.message
    assert len(fsm.legs) == 3
    assert in_bay(label, sim.objects[label])


@pytest.mark.parametrize('offset', [0.2, 0.35, 0.45])
def test_cylinder_mapped_as_a_pillar_does_not_block_its_own_push(offset):
    """Gazebo: 'FAILED | cylinder | no room behind the object (an obstacle in the way)'.
    The lidar sees the cylinder as a pillar; after odometry drift the mapped spot sat more
    than 0.3 m from the camera estimate, so the cylinder blocked its own pre-push pose.
    A mapped pillar that close to the target is the target: it must not block the push."""
    label = 'cylinder'
    probe = PushStateMachine(world_params())
    probe.start(label)
    sim = KinematicSim({label: DEFAULT[label]}, see_everything=True)
    while probe.state in (State.SEARCH, State.PLAN) and sim.t < 60:
        sim.sense(); v, w = probe.step(sim.snapshot()); sim.move(v, w); sim.t += 0.05
    leg = probe.legs[0]
    obj = leg.obj_start
    # stale map entry of the cylinder, shifted towards the pre-push pose (worst case)
    ux, uy = leg.prepush[0] - obj[0], leg.prepush[1] - obj[1]
    n = math.hypot(ux, uy)
    ghost = (obj[0] + ux / n * offset, obj[1] + uy / n * offset)

    fsm = PushStateMachine(world_params())
    fsm.start(label)
    fsm.obstacles = [ghost]
    sim = KinematicSim({label: DEFAULT[label]}, see_everything=True)
    while fsm.active and sim.t < 400:
        sim.sense(); v, w = fsm.step(sim.snapshot()); sim.move(v, w); sim.t += 0.05
    assert fsm.state == State.DONE, fsm.message
    assert in_bay(label, sim.objects[label])


def test_ghost_pillars_on_the_bay_corners_are_ignored():
    """Gazebo: after blue and red, the cylinder stopped. The lidar had mapped the ends of
    the bay walls as pillars (bay estimate off at the time), blocking every push through
    the opening. Mapped points on or next to the bay are wall ends, not pillars."""
    fsm = PushStateMachine(world_params())
    fsm.start('cylinder')
    sim = KinematicSim({'cylinder': DEFAULT['cylinder']}, see_everything=True)
    fsm.obstacles = [(-0.5, 1.65), (0.5, 1.65), (-0.62, 2.3)]
    while fsm.active and sim.t < 400:
        sim.sense(); v, w = fsm.step(sim.snapshot()); sim.move(v, w); sim.t += 0.05
    assert fsm.state == State.DONE, fsm.message
    assert in_bay('cylinder', sim.objects['cylinder'])


@pytest.mark.parametrize('start', [(0.15, 0.9, math.pi), (0.3, 0.7, -math.pi / 2),
                                   (-0.4, 1.1, 2.36), (-0.15, 0.9, math.pi)])
def test_cylinder_after_the_small_sphere_does_not_stop_at_the_bay_wall(start):
    """Gazebo: after blue and red were in, the cylinder run stopped at the front end of the
    bay's side wall ('obstacle 0.54 m ahead and no way around'): the route cut past the wall
    end. Routes now keep clear of the bay walls and pillar-to-wall gaps, and fall back to a
    grid search when the simple detour is not clear."""
    pillars = [(-1.5, 1.2, .15), (1, -1.5, .25), (1.8, 1, .1), (-1.2, -0.8, .175),
               (-2.6, 0.6, .2), (-2.8, -2.5, .125), (2.5, -2, .225), (-0.5, -3.2, .15),
               (3, 1.5, .175)]
    sim = KinematicSim(dict(DEFAULT), noise=0.02, seed=1, pillars=pillars, bay_walls=True)
    fsm = PushStateMachine(world_params())
    fsm.obstacles = [(x, y) for x, y, _ in pillars]
    sim.objects['large_sphere'] = [0.0, 2.48]
    sim.objects['small_sphere'] = [-0.19, 1.95]
    sim.pose = list(start)
    sim.run(fsm, 'cylinder', t_max=600)
    assert fsm.state == State.DONE, fsm.message
    assert in_bay('cylinder', sim.objects['cylinder'])
    assert sim.robot_wall_hits == 0
    assert sim.pillar_hits == 0
