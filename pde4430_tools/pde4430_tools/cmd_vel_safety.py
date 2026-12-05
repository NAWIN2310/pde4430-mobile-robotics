"""cmd_vel_safety node: the only node allowed to drive the robot's wheels.

Sits between the command sources and the drive plugin:

    teleop_keyboard --cmd_vel_in----+
                                     +--> cmd_vel_safety --cmd_vel--> Gazebo diff drive
    push_controller --cmd_vel_auto--+

A non-zero teleop command always overrides autonomy, so the operator can take over.

Safety features:
  * speed limits on linear and angular velocity
  * acceleration / deceleration ramps (gentle pushes keep spheres against the plough)
  * watchdog: if no command arrives for `command_timeout` s, ramp to a stop
  * emergency stop on the `estop` topic (std_msgs/Bool, latched until released)
  * optional front-obstacle slowdown using scan_summary (off by default, because
    pushing objects means something is always close in front)

Publishes the robot's current limited command at a fixed rate.
"""

import math

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Bool

from pde4430_interfaces.msg import ScanSummary
from pde4430_tools.core.velocity_limits import clamp, ramp, select_command


class CmdVelSafetyNode(Node):
    """Limits, ramps and watchdogs velocity commands before they reach the robot."""

    def __init__(self):
        super().__init__('cmd_vel_safety')
        self.declare_parameter('max_linear', 0.3)        # m/s
        self.declare_parameter('max_angular', 1.2)       # rad/s
        self.declare_parameter('linear_accel', 0.4)      # m/s^2
        self.declare_parameter('linear_decel', 0.8)      # m/s^2
        self.declare_parameter('angular_accel', 2.0)     # rad/s^2
        self.declare_parameter('angular_decel', 4.0)     # rad/s^2
        self.declare_parameter('command_timeout', 0.5)   # s
        self.declare_parameter('rate', 30.0)             # Hz
        # Front slowdown: 0 disables. Forward speed scales to 0 as front_min -> stop distance.
        self.declare_parameter('front_slow_distance', 0.0)
        self.declare_parameter('front_stop_distance', 0.0)

        self.target = Twist()
        self.auto = Twist()
        self.current_lin = 0.0
        self.current_ang = 0.0
        self.last_cmd_time = None
        self.last_auto_time = None
        self.source = 'none'
        self.estop = False
        self.front_min = math.inf

        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.create_subscription(Twist, 'cmd_vel_in', self._on_cmd, 10)
        self.create_subscription(Twist, 'cmd_vel_auto', self._on_auto, 10)
        self.create_subscription(Bool, 'estop', self._on_estop, 10)
        self.create_subscription(ScanSummary, 'scan_summary', self._on_summary, 10)

        self.dt = 1.0 / float(self.get_parameter('rate').value)
        self.create_timer(self.dt, self._tick)
        self.get_logger().info('cmd_vel_safety ready')

    def _on_cmd(self, msg: Twist):
        self.target = msg
        self.last_cmd_time = self.get_clock().now()

    def _on_auto(self, msg: Twist):
        self.auto = msg
        self.last_auto_time = self.get_clock().now()

    def _on_estop(self, msg: Bool):
        if msg.data != self.estop:
            self.get_logger().warn('E-STOP ENGAGED' if msg.data else 'e-stop released')
        self.estop = msg.data

    def _on_summary(self, msg: ScanSummary):
        self.front_min = msg.front_min

    def _fresh(self, stamp) -> bool:
        """True if a command was received within command_timeout."""
        if stamp is None:
            return False
        age = (self.get_clock().now() - stamp).nanoseconds * 1e-9
        return age <= self.get_parameter('command_timeout').value

    def _front_scale(self) -> float:
        """Forward speed multiplier (0..1) from the front obstacle distance."""
        slow = self.get_parameter('front_slow_distance').value
        stop = self.get_parameter('front_stop_distance').value
        if slow <= 0.0 or not math.isfinite(self.front_min) or slow <= stop:
            return 1.0
        return min(1.0, max(0.0, (self.front_min - stop) / (slow - stop)))

    def _tick(self):
        gp = lambda n: self.get_parameter(n).value  # noqa: E731

        if self.estop:
            # E-stop bypasses the ramp: stop immediately.
            self.current_lin = self.current_ang = 0.0
            self.pub.publish(Twist())
            return

        (req_lin, req_ang), source = select_command(
            (self.target.linear.x, self.target.angular.z), self._fresh(self.last_cmd_time),
            (self.auto.linear.x, self.auto.angular.z), self._fresh(self.last_auto_time))
        if source != self.source:
            self.get_logger().info(f'command source: {source}')
            self.source = source
        # source 'none' = watchdog: nothing recent from anyone -> (0, 0) -> ramp to a stop
        tgt_lin = clamp(req_lin, gp('max_linear'))
        tgt_ang = clamp(req_ang, gp('max_angular'))
        if tgt_lin > 0.0:
            tgt_lin *= self._front_scale()

        self.current_lin = ramp(self.current_lin, tgt_lin,
                                gp('linear_accel'), gp('linear_decel'), self.dt)
        self.current_ang = ramp(self.current_ang, tgt_ang,
                                gp('angular_accel'), gp('angular_decel'), self.dt)

        out = Twist()
        out.linear.x = self.current_lin
        out.angular.z = self.current_ang
        self.pub.publish(out)

    def stop_robot(self):
        """Publish a zero command; called on shutdown."""
        self.pub.publish(Twist())


def main(args=None):
    rclpy.init(args=args)
    node = CmdVelSafetyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.stop_robot()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
