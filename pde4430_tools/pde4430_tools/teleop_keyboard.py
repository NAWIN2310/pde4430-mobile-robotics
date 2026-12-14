"""teleop_keyboard node: keyboard driving with a live status line.

Publishes:
    cmd_vel_in (geometry_msgs/Twist)  requested velocity, fed to cmd_vel_safety
    estop (std_msgs/Bool)             emergency stop latch
    autonomy/enable (std_msgs/Bool)   start/stop the push_controller (key m)
    autonomy/target (std_msgs/String) object to deliver (keys 1/2/3)
    gripper/command (std_msgs/String) claw mode (keys o/g/h/f/k/u)
Subscribes (for the status display only):
    scan_summary (pde4430_interfaces/ScanSummary)
    strip_detection (pde4430_interfaces/StripDetection)
    autonomy/status (std_msgs/String)
    gripper/state (std_msgs/String)

Any movement key while autonomy is running switches autonomy off: the operator
always has the last word.

Keys are "sticky": a key sets the requested motion until another key changes it.
The command is re-published at a fixed rate so the safety node's watchdog stays
satisfied; if this node dies, the robot stops.

Must be run in its own terminal (it reads raw key presses):
    ros2 run pde4430_tools teleop_keyboard
"""

import math
import select
import sys
import termios
import threading
import tty

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Bool, String

from pde4430_interfaces.msg import ScanSummary, StripDetection

HELP = """
PDE4430 teleop  ------------------------------------------
   q   w   e        w/x : forward / backward
   a   s   d        a/d : rotate left / right
   z   x   c        q/e/z/c : arcs      s or SPACE : stop
   +/- : linear speed x1.1 / x0.9      ]/[ : angular speed x1.1 / x0.9
   p   : precision mode (30% speed)    b   : toggle E-STOP
   o/g/h/f : claws open / grip / hug (guide, for the big ball) / fold
   k/u : big ball: fingertips curl round it (cage) / straighten to let go (unhook)
   1/2/3 : target large sphere / small sphere / cylinder
   m   : start/stop autonomous delivery (any move key also stops it)
   CTRL-C : quit (robot stops)
----------------------------------------------------------
"""

# key -> (linear direction, angular direction)
MOVE_KEYS = {
    'w': (1, 0), 'x': (-1, 0), 'a': (0, 1), 'd': (0, -1),
    'q': (1, 1), 'e': (1, -1), 'z': (-1, -1), 'c': (-1, 1),
    's': (0, 0), ' ': (0, 0),
}

TARGET_KEYS = {'1': 'large_sphere', '2': 'small_sphere', '3': 'cylinder'}
GRIPPER_KEYS = {'o': 'open', 'g': 'grip', 'h': 'guide', 'f': 'fold', 'k': 'cage', 'u': 'unhook'}
# First word of autonomy/status when the push_controller is not driving.
INACTIVE_STATES = ('OFF', 'IDLE', 'DONE', 'BLOCKED', 'FAILED')


class TeleopKeyboardNode(Node):
    """Keyboard teleoperation node; key handling runs in a background thread."""

    def __init__(self):
        super().__init__('teleop_keyboard')
        self.declare_parameter('linear_speed', 0.15)   # m/s at scale 1
        self.declare_parameter('angular_speed', 0.6)   # rad/s at scale 1
        self.declare_parameter('precision_factor', 0.3)
        self.declare_parameter('rate', 10.0)

        self.lin_speed = float(self.get_parameter('linear_speed').value)
        self.ang_speed = float(self.get_parameter('angular_speed').value)
        self.direction = (0, 0)
        self.precision = False
        self.estop = False
        self.lock = threading.Lock()  # guards the fields above (key thread vs timer)

        self.scan = None
        self.strip = None
        self.autonomy_status = None
        self.gripper_state = None
        self.target = 'large_sphere'

        self.pub_cmd = self.create_publisher(Twist, 'cmd_vel_in', 10)
        self.pub_estop = self.create_publisher(Bool, 'estop', 10)
        self.create_subscription(ScanSummary, 'scan_summary', self._on_scan, 10)
        self.create_subscription(StripDetection, 'strip_detection', self._on_strip, 10)
        self.pub_enable = self.create_publisher(Bool, 'autonomy/enable', 10)
        self.pub_target = self.create_publisher(String, 'autonomy/target', 10)
        self.create_subscription(String, 'autonomy/status', self._on_autonomy, 10)
        self.pub_gripper = self.create_publisher(String, 'gripper/command', 10)
        self.create_subscription(String, 'gripper/state', self._on_gripper, 10)
        self.create_timer(1.0 / float(self.get_parameter('rate').value), self._tick)

    def _on_scan(self, msg):
        self.scan = msg

    def _on_strip(self, msg):
        self.strip = msg

    def _on_autonomy(self, msg):
        self.autonomy_status = msg.data

    def _on_gripper(self, msg):
        self.gripper_state = msg.data

    def autonomy_active(self) -> bool:
        if not self.autonomy_status:
            return False
        return self.autonomy_status.split(' ', 1)[0] not in INACTIVE_STATES

    def handle_key(self, key: str) -> None:
        """Update requested motion from one key press."""
        with self.lock:
            if key in MOVE_KEYS:
                self.direction = MOVE_KEYS[key]
                if self.autonomy_active():
                    self.pub_enable.publish(Bool(data=False))   # operator takes over
            elif key in GRIPPER_KEYS:
                self.pub_gripper.publish(String(data=GRIPPER_KEYS[key]))
            elif key in TARGET_KEYS:
                self.target = TARGET_KEYS[key]
                self.pub_target.publish(String(data=self.target))
            elif key == 'm':
                if not self.autonomy_active():
                    self.direction = (0, 0)   # stop teleop so autonomy is not overridden
                    self.pub_target.publish(String(data=self.target))
                self.pub_enable.publish(Bool(data=not self.autonomy_active()))
            elif key == '+':
                self.lin_speed *= 1.1
            elif key == '-':
                self.lin_speed *= 0.9
            elif key == ']':
                self.ang_speed *= 1.1
            elif key == '[':
                self.ang_speed *= 0.9
            elif key == 'p':
                self.precision = not self.precision
            elif key == 'b':
                self.estop = not self.estop
                self.direction = (0, 0)  # never resume moving when the e-stop is released
                self.pub_estop.publish(Bool(data=self.estop))

    def current_twist(self) -> Twist:
        with self.lock:
            factor = self.get_parameter('precision_factor').value if self.precision else 1.0
            t = Twist()
            if not self.estop:
                t.linear.x = self.direction[0] * self.lin_speed * factor
                t.angular.z = self.direction[1] * self.ang_speed * factor
            return t

    def _tick(self):
        twist = self.current_twist()
        self.pub_cmd.publish(twist)
        self._print_status(twist)

    def _print_status(self, twist: Twist) -> None:
        """Rewrite a single status line in the terminal."""
        def fmt(r):
            return ' -- ' if r is None or not math.isfinite(r) else f'{r:4.2f}'

        if self.scan is not None:
            scan_txt = (f'F {fmt(self.scan.front_min)} L {fmt(self.scan.left_min)} '
                        f'R {fmt(self.scan.right_min)} B {fmt(self.scan.rear_min)}')
        else:
            scan_txt = 'scan: no data'
        if self.strip is None:
            strip_txt = 'strip: no data'
        elif self.strip.detected:
            strip_txt = f'strip off {self.strip.offset:+.2f}'
        else:
            strip_txt = 'strip: --'
        mode = 'E-STOP' if self.estop else ('PREC' if self.precision else 'norm')
        auto_txt = (self.autonomy_status or 'autonomy: not running')[:48]
        claw_txt = f'claws {self.gripper_state}' if self.gripper_state else 'claws ?'
        line = (f'\r[{mode:6}] v {twist.linear.x:+.2f} w {twist.angular.z:+.2f} '
                f'(max {self.lin_speed:.2f}/{self.ang_speed:.2f}) | {scan_txt} | {strip_txt} '
                f'| {claw_txt} | {auto_txt}   ')
        sys.stdout.write(line)
        sys.stdout.flush()

    def send_stop(self):
        self.pub_cmd.publish(Twist())


def key_loop(node: TeleopKeyboardNode, stop_event: threading.Event) -> None:
    """Read single key presses in raw mode until Ctrl-C; always restores the terminal."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)  # cbreak, not raw: keeps output newlines sane
        while not stop_event.is_set():
            ready, _, _ = select.select([sys.stdin], [], [], 0.1)
            if not ready:
                continue
            key = sys.stdin.read(1)
            if key == '\x03':  # Ctrl-C
                break
            node.handle_key(key)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        stop_event.set()


def main(args=None):
    if not sys.stdin.isatty():
        print('teleop_keyboard needs an interactive terminal: use `ros2 run`, not a launch file.')
        return
    rclpy.init(args=args)
    node = TeleopKeyboardNode()
    print(HELP)

    stop_event = threading.Event()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()
    try:
        key_loop(node, stop_event)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.send_stop()   # after Ctrl+C ROS is already shut down; the safety watchdog stops the robot
        print('\nteleop stopped')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
