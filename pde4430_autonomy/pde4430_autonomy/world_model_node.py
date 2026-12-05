"""world_model node: remembers where the objects and the bay are, in the odom frame.

Subscribes:
    detections (pde4430_interfaces/DetectionArray)  from object_detector, base_footprint frame
    odom       (nav_msgs/Odometry)                  wheel odometry
    world_model/reset (std_msgs/Empty)              forget everything (e.g. after resetting objects)
Publishes (5 Hz):
    world_model         (pde4430_interfaces/DetectionArray)  odom frame; label 'bay' carries the
                                                             strip centre (x, y) and the normal
                                                             into the bay (yaw)
    world_model/markers (visualization_msgs/MarkerArray)     for RViz

Only detections marked reliable are used. Positions come from the robot's own camera
and wheel odometry; no Gazebo ground truth is used.
"""

import math

import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import ColorRGBA, Empty
from visualization_msgs.msg import Marker, MarkerArray

from pde4430_autonomy.core.geometry import local_to_world, yaw_from_quaternion
from pde4430_autonomy.core.push_fsm import OBJECTS
from pde4430_autonomy.core.world_model import WorldModel
from pde4430_interfaces.msg import Detection, DetectionArray

COLOURS = {
    'large_sphere': ColorRGBA(r=0.1, g=0.3, b=1.0, a=0.8),
    'small_sphere': ColorRGBA(r=1.0, g=0.1, b=0.1, a=0.8),
    'cylinder': ColorRGBA(r=0.1, g=0.8, b=0.1, a=0.8),
    'bay': ColorRGBA(r=1.0, g=0.85, b=0.0, a=0.9),
}


def to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def to_stamp(t: float) -> Time:
    sec = int(math.floor(t))
    return Time(sec=sec, nanosec=int((t - sec) * 1e9))


class WorldModelNode(Node):
    """Wraps core.world_model.WorldModel with ROS inputs and outputs."""

    def __init__(self):
        super().__init__('world_model')
        self.declare_parameter('alpha', 0.3)
        self.declare_parameter('jump_gate', 0.8)
        self.declare_parameter('publish_rate', 5.0)
        self.wm = WorldModel(alpha=self.get_parameter('alpha').value,
                             jump_gate=self.get_parameter('jump_gate').value)
        self.pose = None

        self.pub = self.create_publisher(DetectionArray, 'world_model', 10)
        self.pub_markers = self.create_publisher(MarkerArray, 'world_model/markers', 10)
        self.create_subscription(DetectionArray, 'detections', self._on_detections, 10)
        self.create_subscription(Odometry, 'odom', self._on_odom, 20)
        self.create_subscription(Empty, 'world_model/reset', self._on_reset, 1)
        self.create_timer(1.0 / self.get_parameter('publish_rate').value, self._publish)
        self.get_logger().info('world_model ready')

    def _on_odom(self, msg: Odometry):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.pose = (p.x, p.y, yaw_from_quaternion(q.x, q.y, q.z, q.w))

    def _on_reset(self, _msg):
        self.wm = WorldModel(alpha=self.get_parameter('alpha').value,
                             jump_gate=self.get_parameter('jump_gate').value)
        self.get_logger().info('world model cleared')

    def _on_detections(self, msg: DetectionArray):
        if self.pose is None:
            return
        t = to_sec(msg.header.stamp)
        for d in msg.detections:
            if not d.reliable:
                continue
            wx, wy = local_to_world(self.pose, d.x, d.y)
            if d.label == 'strip':
                was_known = self.wm.bay is not None
                self.wm.update_strip(wx, wy, d.yaw + self.pose[2], self.pose[:2], t)
                if not was_known:
                    self.get_logger().info(f'bay found: strip centre ({wx:.2f}, {wy:.2f}) in odom')
            elif d.label in OBJECTS:
                was_known = d.label in self.wm.objects
                self.wm.update_object(d.label, wx, wy, t)
                if not was_known:
                    self.get_logger().info(f'{d.label} found at ({wx:.2f}, {wy:.2f}) in odom')

    def _publish(self):
        out = DetectionArray()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = 'odom'
        for label, tr in self.wm.objects.items():
            d = Detection(label=label, reliable=True, x=tr.x, y=tr.y)
            d.last_seen = to_stamp(tr.last_seen)
            out.detections.append(d)
        bay = self.wm.bay
        if bay is not None:
            d = Detection(label='bay', reliable=True, x=bay.cx, y=bay.cy,
                          yaw=math.atan2(bay.ny, bay.nx))
            d.last_seen = to_stamp(bay.last_seen)
            out.detections.append(d)
        self.pub.publish(out)
        if self.pub_markers.get_subscription_count() > 0:
            self.pub_markers.publish(self._markers(out.header))

    def _markers(self, header) -> MarkerArray:
        arr = MarkerArray()
        for i, (label, tr) in enumerate(sorted(self.wm.objects.items())):
            r = OBJECTS[label].radius
            m = Marker(header=header, ns='objects', id=i, action=Marker.ADD)
            m.type = Marker.CYLINDER if label == 'cylinder' else Marker.SPHERE
            m.pose.position.x, m.pose.position.y = tr.x, tr.y
            m.pose.position.z = 0.2 if label == 'cylinder' else r
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 2 * r
            m.scale.z = 0.4 if label == 'cylinder' else 2 * r
            m.color = COLOURS[label]
            arr.markers.append(m)
        bay = self.wm.bay
        if bay is not None:
            ax, ay = bay.axis
            strip = Marker(header=header, ns='bay', id=0, action=Marker.ADD, type=Marker.LINE_STRIP)
            strip.pose.orientation.w = 1.0
            strip.scale.x = 0.1
            strip.color = COLOURS['bay']
            strip.points = [Point(x=bay.cx - 0.5 * ax, y=bay.cy - 0.5 * ay, z=0.01),
                            Point(x=bay.cx + 0.5 * ax, y=bay.cy + 0.5 * ay, z=0.01)]
            arrow = Marker(header=header, ns='bay', id=1, action=Marker.ADD, type=Marker.ARROW)
            arrow.pose.orientation.w = 1.0
            arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.04, 0.08, 0.1
            arrow.color = COLOURS['bay']
            gx, gy = bay.point(0.6)
            arrow.points = [Point(x=bay.cx, y=bay.cy, z=0.02), Point(x=gx, y=gy, z=0.02)]
            arr.markers += [strip, arrow]
        return arr


def main(args=None):
    rclpy.init(args=args)
    node = WorldModelNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
