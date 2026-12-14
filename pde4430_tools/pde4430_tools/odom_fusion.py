"""odom_fusion node: wheel odometry + IMU gyro -> /odom and the odom->base_footprint TF.

Gazebo's DiffDrive plugin publishes raw wheel odometry on wheel_odom. Its heading
drifts whenever the wheels slip (mostly while spinning on the spot), so this node
replaces the heading with the integrated gyro rate from the robot's own IMU and keeps
the wheels for distance (core/heading_fusion.py). Everything else (world model,
push controller, RViz) uses the fused /odom and TF. Only the robot's own sensors are
used; no Gazebo ground truth.

Subscribes:  wheel_odom (nav_msgs/Odometry), imu (sensor_msgs/Imu)
Publishes:   odom (nav_msgs/Odometry), TF odom -> base_footprint
Without IMU data the node falls back to the wheel heading (same as plain DiffDrive).
"""

import math

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from tf2_ros import TransformBroadcaster

from pde4430_tools.core.heading_fusion import HeadingFusion


def to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class OdomFusionNode(Node):
    def __init__(self):
        super().__init__('odom_fusion')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('gyro_timeout', 0.5)
        self.declare_parameter('publish_tf', True)
        self.fusion = HeadingFusion(gyro_timeout=float(self.get_parameter('gyro_timeout').value))
        self.odom_frame = self.get_parameter('odom_frame').value
        self.base_frame = self.get_parameter('base_frame').value
        self.publish_tf = bool(self.get_parameter('publish_tf').value)
        self.pub = self.create_publisher(Odometry, 'odom', 20)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Imu, 'imu', self._on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, 'wheel_odom', self._on_wheel, 20)
        self._gyro_state = None
        self.get_logger().info('odom_fusion ready (wheel distance + gyro heading)')

    def _on_imu(self, msg: Imu):
        self.fusion.gyro(to_sec(msg.header.stamp), msg.angular_velocity.z)

    def _on_wheel(self, msg: Odometry):
        t = to_sec(msg.header.stamp)
        p = msg.pose.pose.position
        pose = self.fusion.wheel(t, p.x, p.y, yaw_of(msg.pose.pose.orientation))

        alive = self.fusion.gyro_alive(t)
        if alive != self._gyro_state:
            self._gyro_state = alive
            if alive:
                self.get_logger().info('gyro data arriving: heading from IMU')
            else:
                self.get_logger().warn('no gyro data: heading from wheel odometry only')

        qz, qw = math.sin(pose.yaw / 2.0), math.cos(pose.yaw / 2.0)
        out = Odometry()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.odom_frame
        out.child_frame_id = self.base_frame
        out.pose.pose.position.x = pose.x
        out.pose.pose.position.y = pose.y
        out.pose.pose.orientation.z = qz
        out.pose.pose.orientation.w = qw
        out.twist = msg.twist
        if alive:
            out.twist.twist.angular.z = self.fusion._last_gyro_rate
        self.pub.publish(out)

        if self.publish_tf:
            tf = TransformStamped()
            tf.header = out.header
            tf.child_frame_id = self.base_frame
            tf.transform.translation.x = pose.x
            tf.transform.translation.y = pose.y
            tf.transform.rotation.z = qz
            tf.transform.rotation.w = qw
            self.tf.sendTransform(tf)


def main(args=None):
    rclpy.init(args=args)
    node = OdomFusionNode()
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
