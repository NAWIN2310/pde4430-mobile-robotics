"""scan_monitor node: summarises the laser scan and draws it for RViz.

Subscribes:
    scan (sensor_msgs/LaserScan)
Publishes:
    scan_summary (pde4430_interfaces/ScanSummary)   closest range per sector
    scan_markers (visualization_msgs/MarkerArray)   sector arcs coloured by distance,
                                                    plus the nearest point
"""

import math

import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from pde4430_interfaces.msg import ScanSummary
from pde4430_tools.core.scan_sectors import summarise

SECTOR_NAMES = ('front', 'left', 'right', 'rear')


class ScanMonitorNode(Node):
    """Turns a LaserScan into per-sector minimum distances and RViz markers."""

    def __init__(self):
        super().__init__('scan_monitor')
        # Sector geometry (degrees in parameters for readability).
        self.declare_parameter('front_half_width_deg', 20.0)
        self.declare_parameter('side_half_width_deg', 30.0)
        self.declare_parameter('rear_half_width_deg', 30.0)
        # Yaw of the laser on the robot, if it is not mounted facing forward.
        self.declare_parameter('laser_yaw_offset_deg', 0.0)
        # Distances for marker colours: red below danger, amber below caution, else green.
        self.declare_parameter('danger_distance', 0.25)
        self.declare_parameter('caution_distance', 0.6)

        self.pub_summary = self.create_publisher(ScanSummary, 'scan_summary', 10)
        self.pub_markers = self.create_publisher(MarkerArray, 'scan_markers', 10)
        self.create_subscription(LaserScan, 'scan', self._on_scan, qos_profile_sensor_data)
        self.get_logger().info('scan_monitor ready')

    def _sectors(self):
        """Read sector layout from parameters each scan so live changes take effect."""
        p = lambda n: math.radians(self.get_parameter(n).value)  # noqa: E731
        return {
            'front': (0.0, p('front_half_width_deg')),
            'left': (math.pi / 2, p('side_half_width_deg')),
            'right': (-math.pi / 2, p('side_half_width_deg')),
            'rear': (math.pi, p('rear_half_width_deg')),
        }

    def _on_scan(self, scan: LaserScan):
        sectors = self._sectors()
        yaw = math.radians(self.get_parameter('laser_yaw_offset_deg').value)
        s = summarise(scan.ranges, scan.angle_min, scan.angle_increment,
                      scan.range_min, scan.range_max, sectors, yaw)

        msg = ScanSummary()
        msg.header = scan.header
        msg.front_min = s['front'][0]
        msg.left_min = s['left'][0]
        msg.right_min = s['right'][0]
        msg.rear_min = s['rear'][0]
        msg.nearest_range, msg.nearest_angle = s['nearest']
        self.pub_summary.publish(msg)

        if self.pub_markers.get_subscription_count() > 0:
            self.pub_markers.publish(self._markers(scan, s, sectors, yaw))

    def _colour(self, r: float) -> ColorRGBA:
        danger = self.get_parameter('danger_distance').value
        caution = self.get_parameter('caution_distance').value
        if r < danger:
            return ColorRGBA(r=1.0, g=0.1, b=0.1, a=1.0)
        if r < caution:
            return ColorRGBA(r=1.0, g=0.7, b=0.0, a=1.0)
        return ColorRGBA(r=0.1, g=0.9, b=0.2, a=1.0)

    def _markers(self, scan, s, sectors, yaw) -> MarkerArray:
        """Build one arc per sector at its closest range, and a sphere at the nearest point.

        Markers are drawn in the scan's frame, so the laser yaw offset is removed again.
        """
        arr = MarkerArray()
        for i, name in enumerate(SECTOR_NAMES):
            r, _ = s[name]
            centre, half = sectors[name]
            m = Marker()
            m.header = scan.header
            m.ns, m.id = 'sectors', i
            m.type = Marker.LINE_STRIP
            m.pose.orientation.w = 1.0
            m.scale.x = 0.02
            if math.isfinite(r):
                m.action = Marker.ADD
                m.color = self._colour(r)
                steps = 12
                for k in range(steps + 1):
                    a = centre - half + 2 * half * k / steps - yaw
                    m.points.append(Point(x=r * math.cos(a), y=r * math.sin(a), z=0.0))
            else:
                m.action = Marker.DELETE
            arr.markers.append(m)

        r, a = s['nearest']
        m = Marker()
        m.header = scan.header
        m.ns, m.id = 'nearest', 0
        m.type = Marker.SPHERE
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.06
        if math.isfinite(r):
            m.action = Marker.ADD
            m.color = self._colour(r)
            m.pose.position.x = r * math.cos(a - yaw)
            m.pose.position.y = r * math.sin(a - yaw)
        else:
            m.action = Marker.DELETE
        arr.markers.append(m)
        return arr


def main(args=None):
    rclpy.init(args=args)
    node = ScanMonitorNode()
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
