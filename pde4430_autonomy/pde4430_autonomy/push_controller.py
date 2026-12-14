"""push_controller node: runs the push state machine to deliver a chosen object.

Subscribes:
    odom               (nav_msgs/Odometry)                   wheel odometry pose
    world_model        (pde4430_interfaces/DetectionArray)   remembered objects and bay (odom)
    scan_summary       (pde4430_interfaces/ScanSummary)      lidar front distance (obstacle stop)
    scan               (sensor_msgs/LaserScan)               raw lidar: bay side-wall check while
                                                             pushing along the front of the bay
    autonomy/enable    (std_msgs/Bool)                       start / stop autonomous mode
    autonomy/target    (std_msgs/String)                     large_sphere | small_sphere | cylinder
Publishes:
    cmd_vel_auto       (geometry_msgs/Twist)    to cmd_vel_safety (teleop always overrides)
    autonomy/status    (std_msgs/String)        "STATE | target | message"
    gripper/command    (std_msgs/String)        claw mode while autonomy runs: fold|open|grip|guide
    autonomy/plan      (visualization_msgs/MarkerArray)  route and push legs for RViz

Autonomy switches itself off when the state machine finishes (DONE, BLOCKED or
FAILED), so the operator is always in control afterwards.

Try it:
    ros2 topic pub --once /autonomy/target std_msgs/String "data: large_sphere"
    ros2 topic pub --once /autonomy/enable std_msgs/Bool "data: true"
or use keys 1/2/3 and m in teleop_keyboard.
"""

from dataclasses import fields
import math
from types import SimpleNamespace

import rclpy
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from rclpy.node import Node
from std_msgs.msg import Bool, ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray

from pde4430_autonomy.core.bay_align import depth_offset, lateral_offset, scan_to_points
from pde4430_autonomy.core.pillars import PillarMap, find_pillars
from pde4430_autonomy.core.geometry import yaw_from_quaternion
from pde4430_autonomy.core.push_fsm import OBJECTS, Params, PushStateMachine, Snapshot, State
from pde4430_autonomy.core.world_model import Bay
from pde4430_interfaces.msg import DetectionArray, ScanSummary

# Params fields exposed as ROS parameters (simple numeric ones).
_NUMERIC = [f.name for f in fields(Params) if f.type in (float, int, 'float', 'int')]


def to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


class PushControllerNode(Node):
    """ROS wrapper around core.push_fsm.PushStateMachine."""

    def __init__(self):
        super().__init__('push_controller')
        defaults = Params()
        for name in _NUMERIC:
            self.declare_parameter(name, getattr(defaults, name))
        self.declare_parameter('lookouts', [c for pt in defaults.lookouts for c in pt])
        self.declare_parameter('rate', 20.0)
        self.declare_parameter('scan_timeout', 1.0)
        self.declare_parameter('bay_align_gain', 0.3)      # fraction of the wall error applied per scan
        self.declare_parameter('bay_align_max', 0.6)       # m; bigger wall errors are ignored
        self.declare_parameter('lidar_x', -0.10)           # lidar position in base_footprint (m)

        self.fsm = PushStateMachine(self._fsm_params())
        self.enabled = False
        self.target = 'large_sphere'
        self.pose = None
        self.objects = {}
        self.bay = None
        self.front_min = math.inf
        self.left_min = math.inf
        self.right_min = math.inf
        self.rear_min = math.inf
        self.nearest = (math.inf, 0.0)
        self.scan_time = None

        self.pub_cmd = self.create_publisher(Twist, 'cmd_vel_auto', 10)
        self.pub_status = self.create_publisher(String, 'autonomy/status', 10)
        self.pub_plan = self.create_publisher(MarkerArray, 'autonomy/plan', 10)
        self.pub_gripper = self.create_publisher(String, 'gripper/command', 10)
        self._last_gripper = None
        self.create_subscription(Odometry, 'odom', self._on_odom, 20)
        self.create_subscription(DetectionArray, 'world_model', self._on_world, 10)
        self.create_subscription(ScanSummary, 'scan_summary', self._on_scan, 10)
        self.create_subscription(LaserScan, 'scan', self._on_raw_scan, qos_profile_sensor_data)
        self.bay_shift = (0.0, 0.0)     # lidar correction of the bay position for this run
        self._last_pillar_t = -1e9
        self.pillar_map = PillarMap()
        self.create_subscription(Bool, 'autonomy/enable', self._on_enable, 10)
        self.create_subscription(String, 'autonomy/target', self._on_target, 10)
        self.create_timer(1.0 / self.get_parameter('rate').value, self._tick)
        self.get_logger().info('push_controller ready (disabled)')

    def _fsm_params(self) -> Params:
        p = Params()
        for name in _NUMERIC:
            setattr(p, name, type(getattr(p, name))(self.get_parameter(name).value))
        flat = list(self.get_parameter('lookouts').value)
        p.lookouts = tuple((flat[i], flat[i + 1]) for i in range(0, len(flat) - 1, 2))
        return p

    # ------------------------------------------------------------------ inputs
    def _on_odom(self, msg: Odometry):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.pose = (p.x, p.y, yaw_from_quaternion(q.x, q.y, q.z, q.w))

    def _on_world(self, msg: DetectionArray):
        objects, bay = {}, None
        for d in msg.detections:
            if d.label == 'bay':
                bay = Bay(d.x, d.y, math.cos(d.yaw), math.sin(d.yaw), to_sec(d.last_seen))
            elif d.label in OBJECTS:
                objects[d.label] = SimpleNamespace(x=d.x, y=d.y, last_seen=to_sec(d.last_seen))
        old = self.bay
        self.objects, self.bay = objects, bay
        # The plan is made once, but the camera keeps refining the bay (the strip is seen
        # best close up). Carry the remaining plan along with it while pushing.
        f = self.fsm
        if (old is not None and bay is not None and self.enabled
                and f.state in (State.PUSH, State.TURN)):
            dx, dy = bay.cx - old.cx, bay.cy - old.cy
            if 0.005 < math.hypot(dx, dy) < 0.6:
                f.shift_bay(dx, dy)

    def _bay(self):
        """World-model bay plus this run's lidar correction."""
        if self.bay is None:
            return None
        b = self.bay
        return Bay(b.cx + self.bay_shift[0], b.cy + self.bay_shift[1], b.nx, b.ny, b.last_seen)

    def _on_raw_scan(self, msg: LaserScan):
        """Raw lidar: map pillars, and check the bay's side walls while pushing."""
        f = self.fsm
        if not (self.enabled and self.pose is not None):
            return
        pts = scan_to_points(self.pose, msg.ranges, msg.angle_min, msg.angle_increment,
                             lidar_x=self.get_parameter('lidar_x').value, step=1)
        self._map_pillars(pts)
        if not (self.bay is not None and f.state == State.PUSH):
            return
        bay = self._bay()
        gain = self.get_parameter('bay_align_gain').value
        limit = self.get_parameter('bay_align_max').value
        dx = dy = 0.0
        err = lateral_offset(pts, bay, robot=self.pose[:2], objects=self._object_circles())
        if err is not None and abs(err) <= limit:
            dx, dy = bay.axis[0] * err * gain, bay.axis[1] * err * gain
            if abs(err) > 0.05:
                self.get_logger().info(f'bay side wall {err:+.2f} m from expected: correcting',
                                       throttle_duration_sec=1.0)
        if f.leg_i == len(f.legs) - 1:
            # Driving into the bay: the back wall gives the real depth (wheel slip while
            # pushing made the robot let go of the small sphere on the strip in Gazebo).
            derr = depth_offset(pts, bay)
            if derr is not None and abs(derr) <= limit:
                dx += bay.nx * derr * gain
                dy += bay.ny * derr * gain
                if abs(derr) > 0.05:
                    self.get_logger().info(f'bay back wall {derr:+.2f} m from expected: correcting',
                                           throttle_duration_sec=1.0)
        if dx or dy:
            self.bay_shift = (self.bay_shift[0] + dx, self.bay_shift[1] + dy)
            f.shift_bay(dx, dy)

    def _object_circles(self):
        """Known objects as (x, y, radius), plus the one being pushed (just in front of the
        plate), so lidar returns on them are not taken for pillars or walls."""
        objs = [(o.x, o.y, OBJECTS[label].radius) for label, o in self.objects.items()]
        f = self.fsm
        if f.target in OBJECTS and f.state in (State.PUSH, State.TURN, State.BACK_OFF):
            s = OBJECTS[f.target].seated
            x, y, th = self.pose
            objs.append((x + s * math.cos(th), y + s * math.sin(th), OBJECTS[f.target].radius))
        return objs

    def _map_pillars(self, pts):
        """Add pillars the lidar can see to the planner's obstacle list (2 Hz; a pillar is
        added once seen in the same place in 3 scans)."""
        now = self._now()
        if now - self._last_pillar_t < 0.5:
            return
        self._last_pillar_t = now
        objs = self._object_circles()
        f = self.fsm
        found = find_pillars(pts, self.pose[:2], bay=self._bay(), objects=objs)
        before = len(f.obstacles)
        f.obstacles = self.pillar_map.update(f.obstacles, found, objects=objs)
        if len(f.obstacles) > before:
            self.get_logger().info(f'lidar: {len(f.obstacles)} pillar(s) mapped',
                                   throttle_duration_sec=5.0)

    def _on_scan(self, msg: ScanSummary):
        self.front_min = msg.front_min
        self.left_min, self.right_min = msg.left_min, msg.right_min
        self.rear_min = msg.rear_min
        self.nearest = (msg.nearest_range, msg.nearest_angle)
        self.scan_time = self._now()

    def _on_enable(self, msg: Bool):
        if msg.data and not self.enabled:
            if self.pose is None:
                self.get_logger().warn('no odometry yet: cannot enable autonomy')
                return
            self.fsm.p = self._fsm_params()
            self.bay_shift = (0.0, 0.0)
            self.fsm.start(self.target)
            self._last_gripper = None      # re-send the claw mode on start
            self.get_logger().info(f'autonomy ON, target {self.target}')
        elif not msg.data and self.enabled:
            self.fsm.stop()
            self.pub_cmd.publish(Twist())
            self.get_logger().info('autonomy OFF')
        self.enabled = msg.data

    def _on_target(self, msg: String):
        if msg.data not in OBJECTS:
            self.get_logger().error(f'unknown target {msg.data!r}; use one of {list(OBJECTS)}')
            return
        self.target = msg.data
        if self.enabled:
            self.fsm.start(self.target)
        self.get_logger().info(f'target set to {self.target}')

    # ------------------------------------------------------------------ loop
    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _tick(self):
        if self.enabled and self.pose is not None:
            front = self.front_min
            if self.scan_time is None or self._now() - self.scan_time > self.get_parameter('scan_timeout').value:
                front = 0.0   # no lidar: refuse to drive blind (APPROACH will report BLOCKED)
            snap = Snapshot(t=self._now(), pose=self.pose, objects=self.objects, bay=self._bay(),
                            front_min=front, left_min=self.left_min, right_min=self.right_min,
                            rear_min=self.rear_min, nearest_range=self.nearest[0],
                            nearest_angle=self.nearest[1] if math.isfinite(self.nearest[1]) else 0.0)
            v, w = self.fsm.step(snap)
            if self.fsm.gripper != self._last_gripper:
                self.pub_gripper.publish(String(data=self.fsm.gripper))
                self._last_gripper = self.fsm.gripper
            cmd = Twist()
            cmd.linear.x, cmd.angular.z = float(v), float(w)
            self.pub_cmd.publish(cmd)
            if not self.fsm.active:
                self.enabled = False
                self.pub_cmd.publish(Twist())
                self.get_logger().info(f'autonomy finished: {self.fsm.state.value} - {self.fsm.message}')
            if self.pub_plan.get_subscription_count() > 0:
                self.pub_plan.publish(self._plan_markers())

        status = f'{self.fsm.state.value} | {self.target} | {self.fsm.message}'
        if not self.enabled and self.fsm.state == State.IDLE:
            status = f'OFF | {self.target} | press m in teleop to start'
        self.pub_status.publish(String(data=status))

    def _plan_markers(self) -> MarkerArray:
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        route = Marker(ns='route', id=0, type=Marker.LINE_STRIP, action=Marker.ADD)
        route.header.frame_id, route.header.stamp = 'odom', stamp
        route.pose.orientation.w = 1.0
        route.scale.x = 0.02
        route.color = ColorRGBA(r=0.0, g=1.0, b=1.0, a=1.0)
        if self.pose is not None:
            route.points.append(Point(x=self.pose[0], y=self.pose[1], z=0.02))
        for wx, wy in self.fsm.waypoints[self.fsm.wp_i:]:
            route.points.append(Point(x=wx, y=wy, z=0.02))
        if len(route.points) < 2:
            route.action = Marker.DELETE
        arr.markers.append(route)
        for i, leg in enumerate(self.fsm.legs):
            m = Marker(ns='legs', id=i, type=Marker.ARROW, action=Marker.ADD)
            m.header.frame_id, m.header.stamp = 'odom', stamp
            m.pose.orientation.w = 1.0
            m.scale.x, m.scale.y, m.scale.z = 0.03, 0.08, 0.1
            m.color = ColorRGBA(r=1.0, g=0.0, b=1.0, a=0.9 if i == self.fsm.leg_i else 0.4)
            m.points = [Point(x=leg.obj_start[0], y=leg.obj_start[1], z=0.03),
                        Point(x=leg.obj_end[0], y=leg.obj_end[1], z=0.03)]
            arr.markers.append(m)
        for i, (ox, oy) in enumerate(self.fsm.obstacles):
            m = Marker(ns='obstacles', id=i, type=Marker.CYLINDER, action=Marker.ADD)
            m.header.frame_id, m.header.stamp = 'odom', stamp
            m.pose.position.x, m.pose.position.y, m.pose.position.z = ox, oy, 0.5
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 0.3
            m.scale.z = 1.0
            m.color = ColorRGBA(r=0.5, g=0.5, b=0.5, a=0.7)
            arr.markers.append(m)
        return arr


def main(args=None):
    rclpy.init(args=args)
    node = PushControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.pub_cmd.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
