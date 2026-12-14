"""Push state machine: deliver one object into the bay using odometry and the world model.

Strategy
--------
The opening is 1.0 m wide and the large sphere is 0.6 m across, so an object must
enter almost straight. The robot therefore pushes in at most two straight "legs":

    leg 1: object -> stage point 0.9 m in front of the opening (skipped if the object
           is already in the corridor in front of the opening)
    leg 2: stage point -> the object's slot inside the bay, along the bay normal

Each object has its own slot so all three fit in the 1.0 x 1.2 m bay: the large
sphere at the back centre, the small sphere and cylinder side by side in front of it.
Deliver the large sphere first so the others do not block its way in.

For each leg the robot drives to a pre-push pose behind the object (going around it if
needed), turns to face along the push line, checks that the object is still where it
was planned (replans if not), then pushes along the line with cross-track correction,
and backs off. Straight legs mean few corrections, and corrections are the brief's
efficiency measure.

The camera cannot see past the large sphere while pushing it, so pushing is driven
by odometry along a line planned beforehand, not by visual servoing. After a leg the
object's position is predicted from the gripper geometry until a fresh camera
observation replaces it.

States
------
IDLE -> PLAN -> APPROACH -> ALIGN -> PUSH -> BACK_OFF -> (next leg: APPROACH) -> DONE
         ^  |                  |        |
         |  +-> SEARCH (rotate | until object and bay are known)
         +---------------------+--------+ (replan if the estimate moved / object slipped)
APPROACH: if the lidar sees something unknown ahead (a grey pillar), the robot records it
as an obstacle, backs off (AVOID) and re-plans its route around it. After `max_avoid`
attempts it gives up with BLOCKED and the operator takes over.
SEARCH: spin one full turn; if the object or bay is still unknown, drive to the next
lookout point and spin again. FAILED when all lookout points are used up.
"""

from dataclasses import dataclass, field
from enum import Enum
import math

from .controllers import drive_to, follow_line, rotate_to
from .geometry import cross, dist, dot, point_segment_distance, unit, world_to_local, wrap
from .route_grid import grid_route


class State(str, Enum):
    IDLE = 'IDLE'
    SEARCH = 'SEARCH'
    PLAN = 'PLAN'
    APPROACH = 'APPROACH'
    ALIGN = 'ALIGN'
    PUSH = 'PUSH'
    TURN = 'TURN'            # holding the object in the claws, turning onto the next leg
    BACK_OFF = 'BACK_OFF'
    VERIFY = 'VERIFY'        # backed off after the last leg: look again before declaring DONE
    AVOID = 'AVOID'
    DONE = 'DONE'
    BLOCKED = 'BLOCKED'
    FAILED = 'FAILED'


@dataclass
class ObjectSpec:
    radius: float
    seated: float   # distance from base_footprint to object centre when it rests on the pusher


# Seated offsets: every object rests against the pusher plate (front face at x = 0.15 m),
# so its centre is 0.15 m + r in front of base_footprint.
OBJECTS = {
    'large_sphere': ObjectSpec(radius=0.30, seated=0.45),   # against the pusher plate (0.15 + r)
    'small_sphere': ObjectSpec(radius=0.10, seated=0.25),
    'cylinder': ObjectSpec(radius=0.10, seated=0.25),
}


@dataclass
class Params:
    approach_speed: float = 0.20    # m/s, driving to pre-push poses
    push_speed: float = 0.12        # m/s, slow pushes keep objects seated
    w_max: float = 0.8              # rad/s
    standoff: float = 0.25          # gap between pusher plate and object at the pre-push pose
    clearance: float = 0.45         # min distance from object centre (minus radius) when going around it
    # Goal slot per object: (depth past the strip centre, sideways offset along the strip).
    # Bay interior is 1.0 m wide and 1.2 m deep.
    slots: dict = field(default_factory=lambda: {
        'large_sphere': (0.88, 0.0),     # centre line, at the back wall (0.90 is touching it)
        # The large sphere goes first, to the back wall. The small objects then go in the
        # front row either side of it, placed so that delivering them can never disturb it:
        # checked with the URDF geometry (docs: bay layout), every part of the robot (body,
        # claws gripping, opening to 'release', folding) stays >= 8.9 cm from the large
        # sphere even if it settled 8 cm off centre. Depth 0.35: edge 0.25 m past the strip
        # centre, so a small bounce on release does not roll it back out. Lateral 0.19: the
        # robot (claws included) clears the bay walls by ~9.5 cm.
        'small_sphere': (0.35, -0.19),
        'cylinder': (0.35, 0.19),
    })
    stage_distance: float = 0.9     # stage point: this far in front of the strip
    corridor: float = 0.08          # max sideways offset from the bay centre line to push straight in
    opening_half_width: float = 0.5
    replan_distance: float = 0.15   # replan if the object estimate moved more than this
    max_replans: int = 4
    obstacle_stop: float = 0.55     # lidar front distance that triggers avoidance (folded claw tips are 0.41 m ahead of the lidar)
    obstacle_keep: float = 0.55     # keep-out radius around a recorded obstacle (pillar r ~0.2 + robot)
    avoid_back: float = 0.25        # m reversed before re-planning around an obstacle
    rear_stop: float = 0.30         # stop reversing when the rear lidar sector is this close
    side_stop: float = 0.22         # ...or a side sector this close (something at a rear corner;
                                    # bay walls beside the robot are ~0.28 m and do not count)
    max_avoid: int = 6              # avoidance attempts per target before BLOCKED
    push_front_stop: float = 0.15   # lidar front distance that blocks PUSH (wall contact)
    back_off: float = 0.4           # m reversed after each leg
    release_time: float = 1.5       # s standing still with claws opening before reversing
                                    # (they ramp at 1.2 rad/s; reversing early drags the object)
    fold_clear: float = 0.35        # m reversed before folding (claw tips must clear the object)
    cage: int = 1                   # 1 = curl the fingertips round the large sphere while pushing
    cage_side_clear: float = 0.45   # m; unfolding the fingertips sweeps out to 0.58 m to the side,
                                    # so only start when the lidar sides are at least this clear
    fold_clear_cage: float = 0.85   # m reversed before folding after unhooking the large sphere
                                    # (folding sweeps the fingertips out: be clear of the bay first)
    target_pillar_clear: float = 0.5   # m beyond the target's radius: a mapped "pillar" this
                                       # close to the target is the target itself (lidar sees
                                       # the cylinder as a pillar; its map spot and the camera
                                       # estimate can differ by 0.3 m+ after odometry drift)
    bay_pillar_margin: float = 0.35    # m; mapped "pillars" this close to the bay walls are
                                       # the wall ends (seen while the bay estimate was off)
    bay_wall_keep: float = 0.5         # m; routes keep this far from the bay's wall ends
                                       # (robot half-width 0.25 + margin)
    min_gap: float = 0.9               # m; narrower gaps between pillars / bay walls count
                                       # as closed for routes (front-stop reflex fires in them)
    route_keep_scales: tuple = (1.0, 0.85)   # berth around pillars/objects, tried in turn
    max_corrections: int = 2        # extra pushes after a delivery check fails
    verify_time: float = 2.5        # s standing outside the bay, looking, before declaring DONE
    large_min_depth: float = 0.75   # m; the large sphere only counts as delivered this deep
                                    # (else it is pushed further in: the small objects need room)
    stage_options: tuple = (0.6, 1.3, 1.7)   # other turning-point distances (m) to try when the
                                             # push line past the default one is blocked
    carry_through: int = 1          # 1 = keep gripping a small object and turn onto the next leg
                                    # (no release / re-approach between legs)
    carry_turn_speed: float = 0.30  # rad/s while turning on the spot with a small object gripped
    carry_arc_speed: float = 0.12   # m/s forward while turning with the large sphere hugged, the same
                                    # as push_speed: any slow-down lets the rolling ball run ahead
    carry_arc_radius: float = 0.6   # m (turning on the spot would flick the ball off the plate)
    back_off_final: float = 0.9     # m reversed after the last leg (out through the opening)
    open_time: float = 1.6          # s standing still while the claws open (they ramp at 1.2 rad/s)
    target_clear: float = 0.50      # m kept between the robot's centre line and the target's edge
                                    # while driving around it (folded half-width 0.24 + margin)
    open_early: float = 0.0         # m from the pre-push pose at which the claws may open during
                                    # APPROACH (0 = only after stopping and turning to face the object)
    open_side_clear: float = 0.30   # ...only if nothing is this close on either side (open span 0.76 m)
    open_clear: float = 0.60        # ...and the object's edge is at least this far from the robot
                                    # (claw tips sweep up to 0.39 m ahead while opening)
    search_speed: float = 0.4       # rad/s
    search_turns: float = 1.0       # full turns at each search spot
    # Lookout points (odom frame, i.e. relative to the start pose: x forward, y left).
    # Defaults spread over the 8 m arena: 1.7 m ahead, and 3.2 m ahead / 1.8 m to each side.
    lookouts: tuple = ((1.7, 0.0), (3.2, 1.8), (3.2, -1.8))
    grip_half_width: float = 0.234  # swept half-width while gripping: the body (0.234) is wider than the closed claws
    guide_half_width: float = 0.33  # swept half-width while hugging the large sphere (claws in guide)
    slip_lateral: float = 0.15      # object sideways offset in the claws that counts as slipping
    fresh_time: float = 0.5         # s, an observation younger than this is "current"


@dataclass
class Leg:
    obj_start: tuple
    obj_end: tuple
    u: tuple              # unit push direction
    heading: float        # robot heading while pushing
    prepush: tuple        # robot position to start the push from
    push_end: tuple       # robot position when the object reaches obj_end


@dataclass
class Snapshot:
    """Everything the state machine needs for one step."""
    t: float
    pose: tuple                       # (x, y, theta) in odom
    objects: dict = field(default_factory=dict)   # label -> object with x, y, last_seen
    bay: object = None                # world_model.Bay or None
    front_min: float = math.inf       # lidar front sector distance
    left_min: float = math.inf        # lidar left sector distance (used to pick a detour side)
    right_min: float = math.inf       # lidar right sector distance
    rear_min: float = math.inf        # lidar rear sector distance (stop reversing into things)
    nearest_range: float = math.inf   # closest lidar return anywhere...
    nearest_angle: float = 0.0        # ...and its bearing in the robot frame (rad, +ve left)


def _near_bay(p, bay, margin) -> bool:
    """True if p is on the bay walls or within `margin` of their outside (no real pillar
    stands that close to the bay; the nearest is ~0.9 m away)."""
    rel = (p[0] - bay.cx, p[1] - bay.cy)
    depth = rel[0] * bay.nx + rel[1] * bay.ny
    lat = rel[0] * bay.axis[0] + rel[1] * bay.axis[1]
    return -margin <= depth <= 1.35 + margin and abs(lat) <= 0.55 + margin


def _leads_out(start, wp, centre) -> bool:
    """True if driving start -> wp only gets further from centre (never passes closer)."""
    return ((wp[0] - start[0]) * (start[0] - centre[0])
            + (wp[1] - start[1]) * (start[1] - centre[1])) >= 0.0


def _push_out(p, obstacles):
    """Move a waypoint radially out of any keep-out circle it falls inside."""
    for _ in range(3):
        moved = False
        for centre, keep in obstacles:
            d = dist(p, centre)
            if d < keep:
                ux, uy = unit(p[0] - centre[0], p[1] - centre[1]) if d > 1e-6 else (1.0, 0.0)
                p = (centre[0] + ux * keep * 1.15, centre[1] + uy * keep * 1.15)
                moved = True
        if not moved:
            break
    return p


def detour(path, start, obstacles, max_inserts: int = 12):
    """Insert waypoints so no path segment passes closer than each obstacle's keep-out radius.

    path: list of waypoints (the robot drives start -> path[0] -> path[1] ...); the last one
          (the pre-push pose) is never moved.
    obstacles: list of ((x, y), keep) circles to stay out of.
    Intermediate waypoints inside a circle are pushed out of it first. Then each offending
    segment gets a waypoint beside the obstacle, on the side the segment already passes,
    and the check is repeated.
    """
    path = [_push_out(wp, obstacles) for wp in path[:-1]] + list(path[-1:])
    # A circle the robot is already inside (e.g. right after backing away from an obstacle)
    # cannot be avoided on the first segment; ignore it there instead of piling up waypoints.
    inside = [c for c, k in obstacles if dist(c, start) < k]
    for _ in range(max_inserts):
        changed = False
        prev = start
        for i, wp in enumerate(path):
            last = i == len(path) - 1
            for centre, keep in obstacles:
                if i == 0 and centre in inside and _leads_out(start, wp, centre):
                    continue
                if last and dist(centre, wp) < keep:
                    continue      # destination inside this circle: cannot detour around it
                if point_segment_distance(centre, prev, wp) < keep:
                    d = unit(wp[0] - prev[0], wp[1] - prev[1])
                    s = (-d[1], d[0])
                    side = 1.0 if cross(d, (centre[0] - prev[0], centre[1] - prev[1])) < 0 else -1.0
                    off = keep * 1.3 + 0.1     # far enough out that chords between detour points stay clear
                    new_wp = (centre[0] + s[0] * side * off, centre[1] + s[1] * side * off)
                    path.insert(i, _push_out(new_wp, obstacles))
                    changed = True
                    break
            if changed:
                break
            prev = wp
        if not changed:
            break
    deduped = []
    for wp in path:
        if not deduped or dist(wp, deduped[-1]) > 0.1:
            deduped.append(wp)
    if dist(deduped[-1], path[-1]) > 1e-9:
        deduped.append(path[-1])
    return deduped


class PushStateMachine:
    """Plans and executes pushes of one target object into the bay."""

    def __init__(self, params: Params = None):
        self.p = params or Params()
        self.state = State.IDLE
        self.message = 'idle'
        self.target = None
        self.legs = []
        self.leg_i = 0
        self.waypoints = []
        self.wp_i = 0
        self.replans = 0
        self.corrections = 0
        self._straight_in = False
        self._keep_scale = 1.0
        # Where the robot left each object it pushed: label -> (x, y, time). Kept across
        # targets, because the camera often cannot re-observe an object after pushing it.
        self.predictions = getattr(self, 'predictions', {})
        # Unknown obstacles (grey pillars) found by the lidar: list of (x, y). Kept across targets.
        self.obstacles = getattr(self, 'obstacles', [])
        self.avoids = 0
        self._after_avoid = None
        self.gripper = 'fold'          # claw mode requested from the gripper (see _gripper_mode)
        self._near_object = False      # claws around/next to an object: do not fold yet
        self._align_open_t = None      # time the claws started opening in ALIGN
        self._push_progress = 0.0
        self._back_t0 = 0.0
        self._push_start_t = 0.0
        self._back_start = None
        self._replan_after_backoff = False
        self._search_turned = 0.0
        self._last_theta = None
        self._lookout_i = 0
        self._travelling = False

    # ------------------------------------------------------------------ control
    def start(self, label: str) -> None:
        if label not in OBJECTS:
            self._set(State.FAILED, f'unknown target {label!r}')
            return
        self.__init__(self.p)
        self.target = label
        self._set(State.PLAN, f'target {label}')

    def stop(self) -> None:
        self._set(State.IDLE, 'stopped')

    @property
    def active(self) -> bool:
        return self.state not in (State.IDLE, State.DONE, State.BLOCKED, State.FAILED)

    def _set(self, state: State, message: str) -> None:
        if state != State.ALIGN:
            self._align_open_t = None
        self.state = state
        self.message = message

    # ------------------------------------------------------------------ planning
    def position(self, label: str, snap: Snapshot):
        """Best position of an object: an observation newer than our last push of it,
        otherwise where we predicted we left it, otherwise None."""
        tr = snap.objects.get(label)
        pred = self.predictions.get(label)
        if pred is not None and (tr is None or tr.last_seen <= pred[2] + 1.0):
            return pred[0], pred[1]
        if tr is not None:
            return tr.x, tr.y
        return None

    def object_estimate(self, snap: Snapshot):
        """Best estimate of the target's position."""
        return self.position(self.target, snap)

    def delivered(self, obj, bay) -> bool:
        """True if the whole object is past the inner edge of the strip and between the walls."""
        spec = OBJECTS[self.target]
        rel = (obj[0] - bay.cx, obj[1] - bay.cy)
        depth = dot(rel, (bay.nx, bay.ny))
        lateral = dot(rel, bay.axis)
        inside = depth - spec.radius >= 0.05 and abs(lateral) <= self.p.opening_half_width - spec.radius
        if self.target == 'large_sphere':
            # It must also be far enough back to leave the front row free for the small
            # objects (their places were chosen assuming it is at the back wall).
            return inside and depth >= self.p.large_min_depth
        return inside

    def _make_leg(self, start, end) -> Leg:
        spec = OBJECTS[self.target]
        u = unit(end[0] - start[0], end[1] - start[1])
        back = spec.seated + self.p.standoff
        return Leg(obj_start=tuple(start), obj_end=tuple(end), u=u,
                   heading=math.atan2(u[1], u[0]),
                   prepush=(start[0] - u[0] * back, start[1] - u[1] * back),
                   push_end=(end[0] - u[0] * spec.seated, end[1] - u[1] * spec.seated))

    def slot_point(self, bay, depth: float):
        """Point at `depth` along the bay normal, on this object's slot line."""
        lateral = self.p.slots[self.target][1]
        x, y = bay.point(depth)
        ax, ay = bay.axis
        return x + ax * lateral, y + ay * lateral

    def plan_legs(self, obj, bay, stage_distance=None):
        """One straight leg if the object is already lined up with its slot, else two
        (via a turning point `stage_distance` in front of the opening)."""
        stage_distance = self.p.stage_distance if stage_distance is None else stage_distance
        goal = self.slot_point(bay, self.p.slots[self.target][0])
        stage = self.slot_point(bay, -stage_distance)
        rel = (obj[0] - bay.cx, obj[1] - bay.cy)
        depth = dot(rel, (bay.nx, bay.ny))
        lateral = dot(rel, bay.axis) - self.p.slots[self.target][1]
        in_corridor = abs(lateral) <= self.p.corridor and depth <= -stage_distance * 0.5
        in_opening = depth > -0.1 and abs(dot(rel, bay.axis)) < self.p.opening_half_width
        if in_opening:
            # Already at/in the opening (e.g. the large sphere stopped short): push it further
            # straight down its slot line. Inside, the walls box it in, and seen from outside
            # it is partly hidden, so its sideways estimate is poor; the slot line is better.
            return [self._make_leg(self.slot_point(bay, depth), goal)]
        if in_corridor:
            return [self._make_leg(obj, goal)]
        return [self._make_leg(obj, stage), self._make_leg(stage, goal)]

    def _pillars(self, snap: Snapshot):
        """Known pillars, minus any sitting on a known object: before the camera placed the
        large sphere, the lidar mapping can take it for a pillar."""
        objs = []
        for label in OBJECTS:
            if label == self.target:
                pos, extra = self.object_estimate(snap), self.p.target_pillar_clear
            else:
                pos, extra = self.position(label, snap), 0.2
            if pos is not None:
                objs.append((pos, OBJECTS[label].radius + extra))
        out = []
        for ob in self.obstacles:
            if not all(dist(ob, p) > r for p, r in objs):
                continue
            if snap.bay is not None and _near_bay(ob, snap.bay, self.p.bay_pillar_margin):
                continue          # the end of a bay wall seen when the bay estimate was off
            out.append(ob)
        return out

    def _candidate_plans(self, obj, snap: Snapshot):
        """Push plans to try, best first.

        1. Straight to a turning point in front of the opening, then in: the default
           distance first, then the other `stage_options`.
        2. If an obstacle (pillar) sits on the first push line: push round it through a
           side-step point on either side of it, then to the turning point, then in.
        """
        bay = snap.bay
        stages = (self.p.stage_distance,) + tuple(self.p.stage_options)
        for d in stages:
            yield self.plan_legs(obj, bay, d)
        half = self.p.guide_half_width if self.target == 'large_sphere' else self.p.grip_half_width
        half = max(half, OBJECTS[self.target].radius)
        goal = self.slot_point(bay, self.p.slots[self.target][0])
        for d in stages:
            stage = self.slot_point(bay, -d)
            for ob in self._pillars(snap):
                if point_segment_distance(ob, obj, stage) >= half + 0.2:
                    continue
                u = (stage[0] - obj[0], stage[1] - obj[1])
                n = math.hypot(*u)
                if n < 1e-6:
                    continue
                side_dir = (-u[1] / n, u[0] / n)
                off = half + 0.2 + 0.2          # obstacle radius allowance + margin
                for sgn in (1.0, -1.0):
                    via = (ob[0] + side_dir[0] * sgn * off, ob[1] + side_dir[1] * sgn * off)
                    if dist(via, obj) < 0.3 or dist(via, stage) < 0.3:
                        continue
                    yield [self._make_leg(obj, via), self._make_leg(via, stage),
                           self._make_leg(stage, goal)]

    def prepush_blocker(self, snap: Snapshot):
        """Label of something standing where the robot needs to be to start a push."""
        need = 0.45          # robot footprint half-diagonal ~0.3 + margin
        for leg in self.legs:
            for label, spec in OBJECTS.items():
                pos = self.position(label, snap) if label != self.target else None
                if pos is not None and dist(pos, leg.prepush) < spec.radius + need:
                    return label
            for ob in self._pillars(snap):
                if dist(ob, leg.prepush) < 0.2 + need:
                    return 'an obstacle'
        return None

    def push_path_blocker(self, snap: Snapshot):
        """Label of a known non-target object the claws would sweep up on the planned legs."""
        half = self.p.guide_half_width if self.target == 'large_sphere' else self.p.grip_half_width
        half = max(half, OBJECTS[self.target].radius)
        for label in OBJECTS:
            pos = self.position(label, snap) if label != self.target else None
            if pos is None:
                continue
            # The robot body (claws included) sweeps prepush -> push_end, staying behind the
            # object; the object itself sweeps obj_start -> obj_end.
            body_reach = half + OBJECTS[label].radius
            obj_reach = OBJECTS[self.target].radius + OBJECTS[label].radius + 0.03
            for leg in self.legs:
                if (point_segment_distance(pos, leg.prepush, leg.push_end) < body_reach
                        or point_segment_distance(pos, leg.obj_start, leg.obj_end) < obj_reach):
                    return label
        for ob in self._pillars(snap):
            for leg in self.legs:
                if point_segment_distance(ob, leg.obj_start, leg.obj_end) < half + 0.2:
                    return 'an obstacle'
        return None

    def _approach_waypoints(self, robot_xy, leg: Leg):
        """Route to the pre-push pose that does not drive through the object."""
        spec = OBJECTS[self.target]
        obj, u = leg.obj_start, leg.u
        keep = spec.radius + self.p.clearance
        if point_segment_distance(obj, robot_xy, leg.prepush) >= keep:
            return [leg.prepush]
        s = (-u[1], u[0])                                # left of the push direction
        side = 1.0 if cross(u, (robot_xy[0] - obj[0], robot_xy[1] - obj[1])) >= 0 else -1.0
        off = keep + 0.1
        back = spec.seated + self.p.standoff
        w_side = (obj[0] + s[0] * side * off, obj[1] + s[1] * side * off)
        w_behind = (w_side[0] - u[0] * back, w_side[1] - u[1] * back)
        if point_segment_distance(obj, robot_xy, w_behind) >= keep:
            return [w_behind, leg.prepush]
        return [w_side, w_behind, leg.prepush]

    def _other_objects(self, snap: Snapshot):
        """Known non-target objects as keep-out circles."""
        out = []
        for label in OBJECTS:
            pos = self.position(label, snap) if label != self.target else None
            if pos is not None:
                out.append((pos, OBJECTS[label].radius + self.p.clearance * self._keep_scale))
        pillars = self._pillars(snap)
        walls = self._bay_wall_points(snap)
        out += [(ob, self.p.obstacle_keep * self._keep_scale) for ob in pillars]
        out += [(p, self.p.bay_wall_keep * self._keep_scale) for p in walls]
        out += [(b, self.p.obstacle_keep * self._keep_scale) for b in self._narrow_gaps(pillars, walls)]
        return out

    def _narrow_gaps(self, pillars, walls):
        """Midpoints of gaps too narrow to drive through, so routes go round instead.

        The robot (0.47 m wide) fits through a 0.8 m gap, but its front-stop reflex fires on
        the sides of the gap and it stops there (Gazebo: between the pillar at (-1.5, 1.2)
        and the front end of the bay's side wall). Pillars are taken as 0.2 m radius."""
        hazards = [(p, 0.2, 'p') for p in pillars] + [(w, 0.03, 'w') for w in walls]
        out = []
        for i in range(len(hazards)):
            for j in range(i + 1, len(hazards)):
                (a, ra, ka), (b, rb, kb) = hazards[i], hazards[j]
                if ka == kb:
                    continue          # only pillar <-> bay wall gaps: the wall runs alongside
                                      # the robot there (pillar <-> pillar gaps are fine)
                if dist(a, b) - ra - rb < self.p.min_gap:
                    out.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
        return out

    def _bay_wall_points(self, snap: Snapshot):
        """Points along the outside of the bay's side walls and back corners, so routes
        round the bay keep clear of it. Gazebo: going for the cylinder after the small
        sphere, the route cut the front end of a side wall and the robot stopped there."""
        bay = snap.bay
        if bay is None:
            return []
        ax, n = bay.axis, (bay.nx, bay.ny)
        out = []
        for side in (-1.0, 1.0):
            for depth in (0.0, 0.45, 0.9, 1.35):
                out.append((bay.cx + ax[0] * 0.55 * side + n[0] * depth,
                            bay.cy + ax[1] * 0.55 * side + n[1] * depth))
        out.append((bay.cx + n[0] * 1.35, bay.cy + n[1] * 1.35))     # middle of the back wall
        return out

    def _front_hit(self, snap: Snapshot):
        """Rough centre of the thing that triggered the front stop.

        Uses the bearing of the nearest lidar return when that return is the front one
        (it usually is: the robot just stopped because of it); otherwise straight ahead."""
        x, y, th = snap.pose
        lx, ly = x - 0.10 * math.cos(th), y - 0.10 * math.sin(th)   # lidar is 0.10 m behind base
        bearing = 0.0
        if (snap.nearest_range <= snap.front_min + 0.03
                and abs(snap.nearest_angle) <= math.radians(40)):
            bearing = snap.nearest_angle
        d = snap.front_min + 0.15                                      # surface -> rough centre
        return lx + d * math.cos(th + bearing), ly + d * math.sin(th + bearing)

    def _from_the_front(self, snap: Snapshot, leg) -> bool:
        """The object is in the bay opening and the robot is in front of the opening,
        roughly in line with it (so it can drive straight up behind the object)."""
        bay = snap.bay
        if bay is None:
            return False

        def bay_xy(p):
            rel = (p[0] - bay.cx, p[1] - bay.cy)
            return dot(rel, (bay.nx, bay.ny)), dot(rel, bay.axis)

        od, ol = bay_xy(leg.obj_start)
        rd, rl = bay_xy(snap.pose[:2])
        pd, _pl = bay_xy(leg.prepush)
        return (od > -0.1 and abs(ol) < self.p.opening_half_width
                and rd < pd + 0.05 and abs(rl - ol) < 0.45)

    def _target_ahead(self, snap: Snapshot) -> bool:
        """The return that tripped the front stop is the object we are heading for (the large
        sphere reaches the lidar height, and the pre-push pose is ~0.55 m from its surface).
        Then keep going; anything closer than 0.35 m still stops the robot."""
        if snap.front_min < 0.35:
            return False
        obj = self.object_estimate(snap)
        if obj is None:
            return False
        return dist(self._front_hit(snap), obj) < OBJECTS[self.target].radius + 0.35

    def _record_obstacle(self, snap: Snapshot) -> bool:
        """Remember the thing ahead as an obstacle, unless it is one of the known objects
        (the large sphere is tall enough for the lidar to see it). Returns True if recorded."""
        hit = self._front_hit(snap)
        for label, spec in OBJECTS.items():
            pos = self.position(label, snap)
            if pos is not None and dist(hit, pos) < spec.radius + 0.35:
                return False
        # Add what was actually met, even next to an already mapped pillar: a mapped centre
        # is an estimate, and when a route built on it still runs into the pillar, re-planning
        # with the same map would only repeat it. The extra point widens the pillar on the
        # side where it was really met.
        if all(dist(hit, o) > 0.12 for o in self.obstacles):
            self.obstacles.append(hit)
        return True

    def _start_avoid(self, snap: Snapshot, after: str):
        known = not self._record_obstacle(snap)
        self.avoids += 1
        if self.avoids > self.p.max_avoid:
            self._set(State.BLOCKED, f'obstacle {snap.front_min:.2f} m ahead and no way around: '
                                     'take over manually')
            return 0.0, 0.0
        self._after_avoid = after
        self._back_start = snap.pose[:2]
        what = 'too close to a known object' if known else f'obstacle {snap.front_min:.2f} m ahead'
        self._set(State.AVOID, f'{what}: backing off to go around it')
        return 0.0, 0.0

    def _clear_behind(self, snap: Snapshot) -> bool:
        """Safe to reverse: nothing close behind or beside (the rear corners are beside the lidar)."""
        return (snap.rear_min > self.p.rear_stop
                and min(snap.left_min, snap.right_min) > self.p.side_stop)

    def _avoid(self, snap):
        if (dist(snap.pose[:2], self._back_start) < self.p.avoid_back
                and self._clear_behind(snap)):
            return -0.1, 0.0
        if self._after_avoid == 'search':
            self.waypoints = []           # the lookout route is re-planned with the new obstacle
            self._set(State.SEARCH, 'searching: re-routing around an obstacle')
            return 0.0, 0.0
        if not self._replan_route(snap):
            self._set(State.BLOCKED, 'no clear route around the obstacle: take over manually')
            return 0.0, 0.0
        self.message = f'leg {self.leg_i + 1}: re-routing around an obstacle'
        return 0.0, 0.0

    def _grid_waypoints(self, robot, leg: Leg, base, snap: Snapshot):
        """Route found by grid search (see route_grid) to the start of the approach path,
        then the rest of it. The search may not enter the target's circle, so if the path
        is just [pre-push pose] it aims for a point 0.3 m further back on the push line and
        drives the last bit straight in towards the object."""
        circles = [(c, 0.8 * k + 0.02) for c, k in self._route_obstacles(snap)]
        if len(base) == 1:
            u = leg.u
            goal = (leg.prepush[0] - u[0] * 0.3, leg.prepush[1] - u[1] * 0.3)
            rest = [leg.prepush]
        else:
            goal, rest = base[0], list(base[1:])
        path = grid_route(robot, goal, circles)
        if path is None:
            return None
        return path + rest

    def _route_obstacles(self, snap: Snapshot):
        """Everything a route must avoid: other objects, pillars, and the target itself.
        The pre-push pose may lie inside the target's circle; the last segment is exempt."""
        out = self._other_objects(snap)
        if self.legs:
            # (radius + target_clear) / 0.8, so even the 80 % route check keeps the robot's
            # side (and folded claws) well clear of the target: brushing it moves it.
            out.append((self.legs[self.leg_i].obj_start,
                        (OBJECTS[self.target].radius + self.p.target_clear * self._keep_scale) / 0.8))
        return out

    def _replan_route(self, snap: Snapshot) -> bool:
        """Plan the approach route again, with a narrower berth if the normal one finds no
        way through. Mapped pillar centres are estimates (~0.1 m), so a gap that is really
        wide enough can look closed with the full margins. Even at the smallest scale the
        folded robot clears a 0.2 m pillar's surface (85 %: ~0.24 m from the centre to the robot's side)."""
        for scale in self.p.route_keep_scales:
            self._keep_scale = scale
            self._start_leg(snap)
            if self._straight_in or self._route_clear(snap):
                if scale < 1.0:
                    self.message += f' (narrow route, {scale:.0%} berth)'
                return True
        return False

    def _start_leg(self, snap: Snapshot) -> None:
        leg = self.legs[self.leg_i]
        robot = snap.pose[:2]
        self._straight_in = self._from_the_front(snap, leg)
        if self._straight_in:
            # Pushing an object that is already in the opening further in, from just
            # outside it: drive straight up behind it. A detour round it would run into
            # the ends of the bay walls.
            self.waypoints = [leg.prepush]
        else:
            base = self._approach_waypoints(robot, leg)
            self.waypoints = detour(base, robot, self._route_obstacles(snap))
            self.wp_i = 0
            if not self._route_clear(snap):
                grid = self._grid_waypoints(robot, leg, base, snap)
                if grid is not None:
                    self.waypoints = grid
        self.wp_i = 0
        self._set(State.APPROACH, f'leg {self.leg_i + 1}/{len(self.legs)}: to pre-push pose')

    # ------------------------------------------------------------------ main step
    def step(self, snap: Snapshot):
        """Advance the state machine and return the velocity command (v, w)."""
        handler = {
            State.SEARCH: self._search, State.PLAN: self._plan, State.APPROACH: self._approach,
            State.ALIGN: self._align, State.PUSH: self._push, State.TURN: self._turn, State.BACK_OFF: self._back_off, State.VERIFY: self._verify,
            State.AVOID: self._avoid,
        }.get(self.state)
        cmd = (0.0, 0.0) if handler is None else handler(snap)
        self.gripper = self._gripper_mode(snap)
        return cmd

    def _gripper_mode(self, snap: Snapshot) -> str:
        """Claw mode for the current state.

        Folded (compact) while driving around; open when lined up; once the object reaches
        the pusher plate: grip a small object, or hug the large sphere and curl the fingertips
        round its front (cage); let go (release / unhook), and fold only after reversing far
        enough for the claws and fingertips to clear the object and the bay.
        """
        if self.state == State.ALIGN:
            return 'open' if self._align_open_t is not None else 'fold'
        if self.state == State.APPROACH and self._opening_early(snap):
            return 'open'
        large = self.target == 'large_sphere'
        caging = large and bool(self.p.cage)
        if self.state == State.TURN:
            self._near_object = True
            return self._hold_large(snap) if large else 'grip'
        if self.state == State.PUSH:
            self._near_object = True
            if self._push_progress >= self.p.standoff - 0.03:
                return self._hold_large(snap) if large else 'grip'
            return 'open'
        if self.state == State.BACK_OFF:
            backed = dist(snap.pose[:2], self._back_start) if self._back_start else 0.0
            if backed >= (self.p.fold_clear_cage if caging else self.p.fold_clear):
                self._near_object = False
                return 'fold'
            # Let go of a small object by opening only a little: a fully open claw (0.76 m)
            # would hit the bay walls. The large sphere: straighten the fingertips (unhook);
            # without fingertips, open (it is in the middle slot).
            if large:
                return 'unhook' if caging else 'open'
            return 'release'
        # Anywhere else: fold, unless reversing was cut short and the object is still
        # right in front (folding would swing the claw tips into it).
        if self._near_object:
            return 'unhook' if caging else 'open'
        return 'fold'

    def _hold_large(self, snap: Snapshot) -> str:
        """Hug the large sphere; curl the fingertips round its front once there is room."""
        if not self.p.cage:
            return 'guide'
        if self.gripper == 'cage':
            return 'cage'                       # already round the sphere: keep it
        if min(snap.left_min, snap.right_min) > self.p.cage_side_clear:
            return 'cage'
        return 'guide'

    def _opening_early(self, snap: Snapshot) -> bool:
        """Open the claws on the last stretch of the approach, before lining up.

        Only near the pre-push pose (the claws stay folded for the long drive between
        pillars), only when both sides are clear enough for the 0.76 m open span, and only
        while the object is outside the claws' sweep.
        """
        if not self.legs or self.leg_i >= len(self.legs):
            return False
        near = dist(snap.pose[:2], self.legs[self.leg_i].prepush) <= self.p.open_early
        clear = min(snap.left_min, snap.right_min) > self.p.open_side_clear
        obj = self.object_estimate(snap)
        if obj is not None:
            # Never start swinging the claws open with the object inside their sweep: the
            # tips would bat it away. Once open they stay open (see _gripper_mode).
            if dist(snap.pose[:2], obj) - OBJECTS[self.target].radius < self.p.open_clear:
                return self.gripper == 'open'
        return near and clear

    def _search(self, snap):
        if self.object_estimate(snap) is not None and snap.bay is not None:
            self._set(State.PLAN, 'found object and bay')
            return 0.0, 0.0
        missing = 'bay strip' if snap.bay is None else self.target

        if self._travelling:
            if not self.waypoints:
                self.waypoints = detour([self.p.lookouts[self._lookout_i]], snap.pose[:2],
                                        self._other_objects(snap))
                self.wp_i = 0
            if snap.front_min < self.p.obstacle_stop and self.avoids < self.p.max_avoid:
                return self._start_avoid(snap, 'search')
            blocked = snap.front_min < self.p.obstacle_stop
            v, w, done = drive_to(snap.pose, self.waypoints[self.wp_i], self.p.approach_speed,
                                  self.p.w_max, tol=0.1)
            if done and self.wp_i + 1 < len(self.waypoints):
                self.wp_i += 1
                return v, w
            if done or blocked:
                self.waypoints = []
                # Spin here (or where the obstacle stopped us), then try the next lookout.
                self._travelling = False
                self._lookout_i += 1
                self._search_turned, self._last_theta = 0.0, None
                self.message = f'searching for {missing}: spinning'
                return 0.0, 0.0
            return v, w

        th = snap.pose[2]
        if self._last_theta is not None:
            self._search_turned += abs(wrap(th - self._last_theta))
        self._last_theta = th
        if self._search_turned > self.p.search_turns * 2 * math.pi:
            if self._lookout_i >= len(self.p.lookouts):
                self._set(State.FAILED, f'search gave up: {missing} not seen')
                return 0.0, 0.0
            self._travelling = True
            self.waypoints = []
            self.message = f'searching for {missing}: going to lookout {self._lookout_i + 1}'
            return 0.0, 0.0
        return 0.0, self.p.search_speed

    def _plan(self, snap):
        obj = self.object_estimate(snap)
        if obj is None or snap.bay is None:
            self._search_turned, self._last_theta = 0.0, None
            self._set(State.SEARCH, 'looking for ' + ('bay strip' if snap.bay is None else self.target))
            return 0.0, 0.0
        if self.delivered(obj, snap.bay):
            self._set(State.DONE, f'{self.target} is in the bay')
            return 0.0, 0.0
        # Try turning points at several distances in front of the opening: a pillar or an
        # object on one push line is usually clear of another. Use the first clear route.
        problem = None
        for legs in self._candidate_plans(obj, snap):
            self.legs = legs
            blocker = self.push_path_blocker(snap)
            if blocker is not None:
                problem = f'push path blocked by {blocker}: deliver or move it first'
                continue
            blocker = self.prepush_blocker(snap)
            if blocker is not None:
                problem = f'no room behind the object ({blocker} in the way): move it first'
                continue
            problem = None
            break
        if problem is not None:
            self._set(State.FAILED, problem)
            return 0.0, 0.0
        self.leg_i = 0
        self._keep_scale = 1.0
        self._start_leg(snap)
        return 0.0, 0.0

    def _route_clear(self, snap: Snapshot) -> bool:
        """False if a known non-target object or obstacle lies on the remaining route.

        Uses 80 % of the keep-out radius: the detour already adds margin, and a strict check
        would reject routes that only graze a keep-out circle."""
        prev = snap.pose[:2]
        obstacles = self._route_obstacles(snap)
        inside = [c for c, k in obstacles if dist(c, prev) < 0.8 * k]
        remaining = self.waypoints[self.wp_i:]
        for i, wp in enumerate(remaining):
            for centre, keep in obstacles:
                if i == 0 and centre in inside and _leads_out(prev, wp, centre):
                    continue          # already inside it and the route leads straight out
                if i == len(remaining) - 1 and dist(centre, wp) < 0.8 * keep:
                    continue          # destination inside it (checked by prepush_blocker)
                if point_segment_distance(centre, prev, wp) < 0.8 * keep:
                    return False
            prev = wp
        return True

    def _approach(self, snap):
        if snap.front_min < self.p.obstacle_stop and not self._target_ahead(snap):
            return self._start_avoid(snap, 'approach')
        if not self._straight_in and not self._route_clear(snap):
            # Something newly seen is in the way: re-route around it from here.
            if not self._replan_route(snap):
                self._set(State.BLOCKED, 'no clear route to the pre-push pose: take over manually')
                return 0.0, 0.0
            self.message = f'leg {self.leg_i + 1}: re-routing around an object'
        last = self.wp_i == len(self.waypoints) - 1
        v, w, done = drive_to(snap.pose, self.waypoints[self.wp_i], self.p.approach_speed,
                              self.p.w_max, tol=0.03 if last else 0.08)
        if done:
            self.wp_i += 1
            if self.wp_i >= len(self.waypoints):
                self._set(State.ALIGN, f'leg {self.leg_i + 1}: aligning')
        return v, w

    def _align(self, snap):
        leg = self.legs[self.leg_i]
        w, done = rotate_to(snap.pose[2], leg.heading, w_max=self.p.w_max * 0.6)
        if not done:
            self._align_open_t = None
            return 0.0, w
        # Facing the object and standing still: now open the claws, and wait until they are
        # fully open before driving in (they swing slowly, so nothing gets hit).
        if self._align_open_t is None:
            self._align_open_t = snap.t
            self.message = f'leg {self.leg_i + 1}: opening the claws'
        if snap.t - self._align_open_t < self.p.open_time:
            return 0.0, 0.0
        obj = self.object_estimate(snap)
        if (obj is not None and dist(obj, leg.obj_start) > self.p.replan_distance
                and self.replans < self.p.max_replans):
            self.replans += 1
            self.corrections += 1
            self.predictions.pop(self.target, None)   # trust the newer observation
            self._set(State.PLAN, f'object estimate moved {dist(obj, leg.obj_start):.2f} m: replanning')
            return 0.0, 0.0
        # Now facing along the push line, the camera can see what lies on the path.
        blocker = self.push_path_blocker(snap)
        if blocker is not None:
            # Something seen since planning (e.g. a pillar's real position) is on the line:
            # plan again, which tries the other turning points and the routes round pillars.
            self._align_replans = getattr(self, '_align_replans', 0) + 1
            if self._align_replans > 2:
                self._set(State.FAILED, f'push path blocked by {blocker}: deliver or move it first')
            else:
                self._set(State.PLAN, f'push path blocked by {blocker}: replanning')
            return 0.0, 0.0
        self._push_start_t = snap.t
        self._push_progress = 0.0
        self._align_open_t = None
        self._set(State.PUSH, f'leg {self.leg_i + 1}: pushing')
        return 0.0, 0.0

    def _push(self, snap):
        leg = self.legs[self.leg_i]
        if snap.front_min < self.p.push_front_stop:
            self._set(State.BLOCKED, 'too close to a wall while pushing: take over manually')
            return 0.0, 0.0
        length = dot((leg.push_end[0] - leg.prepush[0], leg.push_end[1] - leg.prepush[1]), leg.u)
        v, w, progress, _ = follow_line(snap.pose, leg.prepush, leg.u, self.p.push_speed)
        self._push_progress = progress
        remaining = length - progress
        if remaining <= self._turn_lead() and self._carry_on():
            self.leg_i += 1
            self._set(State.TURN, f'leg {self.leg_i + 1}/{len(self.legs)}: turning with the {self.target} held')
            return self._carry_speed(), 0.0
        if remaining <= 0.0 and not self._carry_on():
            self.predictions[self.target] = (leg.obj_end[0], leg.obj_end[1], snap.t)
            self._back_start = snap.pose[:2]
            self._back_t0 = snap.t
            self._replan_after_backoff = False
            self._set(State.BACK_OFF, f'leg {self.leg_i + 1} complete: releasing and backing off')
            return 0.0, 0.0
        if not self._carry_on():
            # Ease off over the last 0.2 m before letting go. Not when carrying on into a turn:
            # a rolling ball does not slow down with the robot and would roll off the plate.
            v *= min(1.0, 0.3 + remaining / 0.2)

        # Slip check: a fresh observation showing the object off to the side of the claws.
        tr = snap.objects.get(self.target)
        if tr is not None and tr.last_seen > self._push_start_t and snap.t - tr.last_seen < self.p.fresh_time:
            lx, ly = world_to_local(snap.pose, tr.x, tr.y)
            spec = OBJECTS[self.target]
            if lx < spec.seated + 0.3 and abs(ly) > self.p.slip_lateral:
                self.corrections += 1
                self.predictions.pop(self.target, None)
                self._back_start = snap.pose[:2]
                self._back_t0 = snap.t
                self._replan_after_backoff = True
                self._set(State.BACK_OFF, 'object slipped out of the claws: backing off to replan')
                return 0.0, 0.0
        return v, w

    def shift_bay(self, dx: float, dy: float) -> None:
        """The bay is really (dx, dy) from where it was believed to be (lidar wall check).

        Move only what was derived from the bay. On the leg along the front of the bay that
        is its end (along its own line, so the robot just pushes a bit further or less).
        The last leg (into the bay) and all later legs move bodily: while driving in, the
        lidar sees both side walls and the line is slid sideways onto the real opening
        (follow_line steers onto it), so the robot does not scrape a wall.
        """
        if self.state not in (State.PUSH, State.TURN) or not self.legs:
            return
        for i in range(self.leg_i, len(self.legs)):
            leg = self.legs[i]
            last = i == len(self.legs) - 1
            if i == self.leg_i and self.state == State.PUSH and not last:
                k = dot((dx, dy), leg.u)
                leg.obj_end = (leg.obj_end[0] + leg.u[0] * k, leg.obj_end[1] + leg.u[1] * k)
                leg.push_end = (leg.push_end[0] + leg.u[0] * k, leg.push_end[1] + leg.u[1] * k)
            else:
                for name in ('obj_start', 'obj_end', 'prepush', 'push_end'):
                    px, py = getattr(leg, name)
                    setattr(leg, name, (px + dx, py + dy))

    def _turn_lead(self) -> float:
        """How early to start the arc turn with the large sphere, so the arc ends on the next
        leg's line instead of overshooting past it (a fillet: R * tan(turn / 2))."""
        if self.target != 'large_sphere' or self.leg_i + 1 >= len(self.legs):
            return 0.0
        # The robot drives the same lines as the sphere, `seated` behind it, so its arc must
        # start R*tan(turn/2) before the corner; `remaining` is measured to push_end, which is
        # already `seated` before the corner. Negative = keep going a little past push_end.
        u1, u2 = self.legs[self.leg_i].u, self.legs[self.leg_i + 1].u
        turn = abs(math.atan2(cross(u1, u2), dot(u1, u2)))
        fillet = self.p.carry_arc_radius * math.tan(turn / 2.0)
        return max(-0.4, min(fillet - OBJECTS[self.target].seated, 0.8))

    def _carry_on(self) -> bool:
        """Keep hold of the object and turn onto the next leg instead of letting go."""
        return bool(self.p.carry_through) and self.leg_i + 1 < len(self.legs)

    def _turn(self, snap):
        """Turn onto the next leg while still holding the object, then push along it."""
        leg = self.legs[self.leg_i]
        seated = OBJECTS[self.target].seated
        if self.target == 'large_sphere':
            # Drive a gentle arc onto the next leg's line (started early, see _turn_lead), then
            # push along that same line: follow_line removes any small sideways error, so the
            # sphere and robot enter the bay square to the opening.
            v = self.p.carry_arc_speed
            w, done = rotate_to(snap.pose[2], leg.heading, w_max=v / self.p.carry_arc_radius,
                                tol=0.05)
            if not done:
                return v, w
            self._push_start_t = snap.t
            self._push_progress = self.p.standoff
            self._set(State.PUSH, f'leg {self.leg_i + 1}: pushing (still holding the {self.target})')
            return v, 0.0
        # Small objects are gripped: turn on the spot to face the slot.
        heading = math.atan2(leg.obj_end[1] - snap.pose[1], leg.obj_end[0] - snap.pose[0])
        w, done = rotate_to(snap.pose[2], heading, w_max=self.p.carry_turn_speed)
        if not done:
            return 0.0, w
        # The object turned with the robot: it is now just in front of the pusher plate.
        held = (snap.pose[0] + seated * math.cos(snap.pose[2]),
                snap.pose[1] + seated * math.sin(snap.pose[2]))
        self.legs[self.leg_i] = self._make_leg(held, leg.obj_end)
        self._push_start_t = snap.t
        self._push_progress = self.p.standoff
        self._set(State.PUSH, f'leg {self.leg_i + 1}: pushing (still holding the {self.target})')
        return self._carry_speed(), 0.0

    def _carry_speed(self) -> float:
        """Forward speed through the turn: the large sphere is kept rolling, small objects
        are gripped and turned on the spot."""
        return self.p.carry_arc_speed if self.target == 'large_sphere' else 0.0

    def _back_off(self, snap):
        if snap.t - self._back_t0 < self.p.release_time:
            return 0.0, 0.0                    # claws opening: let go before reversing
        final = not self._replan_after_backoff and self.leg_i + 1 >= len(self.legs)
        # Reverse straight back along the push line (the way the robot came, so it is clear).
        # Only the rear sector stops it: inside the bay the walls are close beside the robot.
        limit = self.p.back_off_final if final else self.p.back_off
        clear = snap.rear_min > self.p.rear_stop if final else self._clear_behind(snap)
        if dist(snap.pose[:2], self._back_start) < limit and clear:
            return -0.1, 0.0
        if self._replan_after_backoff:
            self._set(State.PLAN, 'replanning')
        elif self.leg_i + 1 < len(self.legs):
            self.leg_i += 1
            self._keep_scale = 1.0
            self._start_leg(snap)
        else:
            # Look before declaring success: wheel slip while pushing shifts the robot's
            # whole picture, and backing off lets the camera see the strip and the object
            # again from outside the bay.
            self._verify_t0 = snap.t
            self._set(State.VERIFY, 'checking the delivery with the camera')
        return 0.0, 0.0

    def _verify(self, snap):
        if snap.t - self._verify_t0 < self.p.verify_time:
            return 0.0, 0.0
        obj = self.object_estimate(snap)
        if obj is None or snap.bay is None or self.delivered(obj, snap.bay):
            self._set(State.DONE, f'{self.target} delivered (corrections: {self.corrections})')
            return 0.0, 0.0
        if self.corrections >= self.p.max_corrections:
            self._set(State.FAILED, f'{self.target} not far enough in after {self.corrections} corrections')
            return 0.0, 0.0
        self.corrections += 1
        self._set(State.PLAN, f'{self.target} not far enough in: pushing again')
        return 0.0, 0.0
