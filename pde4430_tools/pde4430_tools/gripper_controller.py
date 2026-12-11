"""gripper_controller node: turns gripper mode commands into claw joint targets.

Subscribes:
    gripper/command (std_msgs/String)  fold | open | grip | guide
Publishes:
    claw_left/cmd_pos, claw_right/cmd_pos (std_msgs/Float64)  joint targets (rad), bridged
                                                             to Gazebo's JointPositionController
    gripper/state (std_msgs/String)    current mode, re-published at 2 Hz

The command moves toward the mode's angle at max_rate (rad/s, 20 Hz updates), so the
claws swing slowly and cannot bat an object away. Once there, the target is re-sent at
2 Hz so a claw that was pushed open by an object is driven back, and so Gazebo receives
the command even if it started after this node.
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String

from pde4430_tools.core.gripper import MODES, step_toward, target_for


class GripperControllerNode(Node):
    def __init__(self):
        super().__init__('gripper_controller')
        for mode, angle in MODES.items():
            self.declare_parameter(f'angles.{mode}', angle)
        self.declare_parameter('initial_mode', 'fold')
        self.declare_parameter('max_rate', 1.2)      # rad/s claw swing speed
        self.mode = self.get_parameter('initial_mode').value
        self.cmd = target_for(self.mode, self._angles())
        self._last_sent = None

        self.pub_left = self.create_publisher(Float64, 'claw_left/cmd_pos', 10)
        self.pub_right = self.create_publisher(Float64, 'claw_right/cmd_pos', 10)
        self.pub_state = self.create_publisher(String, 'gripper/state', 10)
        self.create_subscription(String, 'gripper/command', self._on_command, 10)
        self.create_timer(0.05, self._tick)
        self.get_logger().info(f'gripper_controller ready ({self.mode})')

    def _angles(self) -> dict:
        return {m: self.get_parameter(f'angles.{m}').value for m in MODES}

    def _on_command(self, msg: String):
        mode = msg.data.strip().lower()
        try:
            target_for(mode, self._angles())
        except ValueError as exc:
            self.get_logger().error(str(exc))
            return
        if mode != self.mode:
            self.get_logger().info(f'gripper: {self.mode} -> {mode}')
        self.mode = mode

    def _tick(self):
        """20 Hz: ramp the command; publish while moving, and every 0.5 s once settled."""
        target = target_for(self.mode, self._angles())
        moving = self.cmd != target
        self.cmd = step_toward(self.cmd, target, float(self.get_parameter('max_rate').value), 0.05)
        now = self.get_clock().now().nanoseconds * 1e-9
        if moving or self._last_sent is None or now - self._last_sent >= 0.5:
            self.pub_left.publish(Float64(data=float(self.cmd)))
            self.pub_right.publish(Float64(data=float(self.cmd)))
            self.pub_state.publish(String(data=self.mode))
            self._last_sent = now


def main(args=None):
    rclpy.init(args=args)
    node = GripperControllerNode()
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
