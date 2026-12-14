"""Closed-loop smoke test of all ROS nodes with fake rclpy, rendered camera and ray-cast lidar.

    python3 integration_test/run_integration.py [large_sphere|small_sphere|cylinder]

No ROS installation needed: make_stubs.py generates a tiny fake rclpy and message
classes (fields taken from pde4430_interfaces/msg). It checks node plumbing and logic,
NOT Gazebo physics - test in Gazebo as well.

Pipeline exercised (every arrow is the real node code):
  render image --> object_detector --> world_model --> push_controller --cmd_vel_auto-->
  cmd_vel_safety --cmd_vel--> kinematic robot (+ plough push model) --> odom / scan / image
  scan --> scan_monitor --> scan_summary --> push_controller, cmd_vel_safety
  teleop_keyboard: keys '1' and 'm' start the autonomy, as a user would.
"""
import math
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
TARGET = sys.argv[1] if len(sys.argv) > 1 else 'large_sphere'
# Wheel slip while pushing: odometry over-reads the distance by this fraction whenever an
# object is being pushed (e.g. 0.2 = 20 %). Heading stays exact (the gyro handles that).
SLIP = float(os.environ.get('SLIP', '0'))
# Lidar range noise (m, gaussian), as configured in the URDF (Gazebo gpu_lidar stddev 0.01).
LIDAR_NOISE = float(os.environ.get('LIDAR_NOISE', '0.01'))
import random as _random
_rng = _random.Random(7)
STUBS = os.path.join(tempfile.gettempdir(), 'pde4430_rosstubs')
subprocess.run([sys.executable, os.path.join(HERE, 'make_stubs.py'), STUBS, WS], check=True,
               stdout=subprocess.DEVNULL)
for p in (STUBS, f'{WS}/pde4430_tools', f'{WS}/pde4430_perception',
          f'{WS}/pde4430_autonomy', f'{WS}/pde4430_autonomy/test'):
    sys.path.insert(0, p)

import rclpy  # noqa: E402  (stub)
from rclpy.node import _Clock  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image, LaserScan  # noqa: E402

from pde4430_autonomy.core.geometry import local_to_world, world_to_local, wrap  # noqa: E402
from pde4430_autonomy.core.push_fsm import OBJECTS  # noqa: E402
from pde4430_autonomy.push_controller import PushControllerNode  # noqa: E402
from pde4430_autonomy.world_model_node import WorldModelNode  # noqa: E402
from pde4430_perception.core.camera_model import CameraModel  # noqa: E402
from pde4430_perception.object_detector import ObjectDetectorNode  # noqa: E402
from pde4430_tools.cmd_vel_safety import CmdVelSafetyNode  # noqa: E402
from pde4430_tools.gripper_controller import GripperControllerNode  # noqa: E402
from pde4430_tools.scan_monitor import ScanMonitorNode  # noqa: E402
from pde4430_tools.strip_detector import StripDetectorNode  # noqa: E402
from pde4430_tools.teleop_keyboard import TeleopKeyboardNode  # noqa: E402
from kinematic_sim import in_bay  # noqa: E402

W, H = 640, 480
CAM = CameraModel.from_fov(W, H, 1.2, x=-0.135, y=0.0, z=0.58, pitch=0.5)
START = (0.0, -2.677, math.pi / 2)
OBJ_BGR = {'large_sphere': (255, 0, 0), 'small_sphere': (0, 0, 255), 'cylinder': (0, 200, 0)}
objects = {'large_sphere': [2.2, 0.0], 'small_sphere': [-2.2, -1.5], 'cylinder': [-2.5, 2.5]}
pose = list(START)
odom_pose = list(START)      # what wheel odometry believes (drifts with SLIP while pushing)

# Static boxes (x0, x1, y0, y1): arena walls and bay walls (from the world SDF).
BOXES = [(-4.05, 4.05, 3.95, 4.05), (-4.05, 4.05, -4.05, -3.95), (-4.05, -3.95, -4.05, 4.05),
         (3.95, 4.05, -4.05, 4.05), (-0.6, -0.5, 1.6, 2.9), (0.5, 0.6, 1.6, 2.9), (-0.6, 0.6, 2.8, 2.9)]
# Pillars (x, y, r) from the world SDF: tall, so the lidar sees them.
PILLARS = [(-1.5, 1.2, .15), (1, -1.5, .25), (1.8, 1, .1), (-1.2, -0.8, .175), (-2.6, 0.6, .2),
           (-2.8, -2.5, .125), (2.5, -2, .225), (-0.5, -3.2, .15), (3, 1.5, .175)]


# ------------------------------------------------------------------ sensors
def render():
    img = np.full((H, W, 3), (120, 120, 120), np.uint8)
    img[:40] = (200, 180, 160)  # sky-ish band at the top (above the horizon region)

    def proj_poly(world_pts):
        px = []
        for wx, wy, wz in world_pts:
            lx, ly = world_to_local(pose, wx, wy)
            p = CAM.project(lx, ly, wz)
            if p is None:
                return None
            px.append(p)
        return np.array(px, np.float32)

    # start pad (light blue, should be rejected) and the yellow strip, both on the floor
    for (cx, cy, hx, hy, col) in ((0.0, -2.6, 0.25, 0.25, (230, 200, 150)), (0.0, 1.6, 0.5, 0.05, (0, 230, 230))):
        poly = proj_poly([(cx - hx, cy - hy, 0), (cx + hx, cy - hy, 0), (cx + hx, cy + hy, 0), (cx - hx, cy + hy, 0)])
        if poly is not None:
            cv2.fillPoly(img, [poly.astype(np.int32)], col)
    # objects, far to near
    order = sorted(objects, key=lambda k: -math.hypot(objects[k][0] - pose[0], objects[k][1] - pose[1]))
    for label in order:
        ox, oy = objects[label]
        r = OBJECTS[label].radius
        pts = []
        if label == 'cylinder':
            for z in (0.0, 0.4):
                for j in range(48):
                    a = 2 * math.pi * j / 48
                    pts.append((ox + r * math.cos(a), oy + r * math.sin(a), z))
        else:
            for i in range(24):
                th = math.pi * i / 23
                for j in range(24):
                    ph = 2 * math.pi * j / 24
                    pts.append((ox + r * math.sin(th) * math.cos(ph), oy + r * math.sin(th) * math.sin(ph),
                                r + r * math.cos(th)))
        px = []
        for wx, wy, wz in pts:
            lx, ly = world_to_local(pose, wx, wy)
            p = CAM.project(lx, ly, wz)
            if p is not None and -5000 < p[0] < 5000 and -5000 < p[1] < 5000:
                px.append(p)
        if len(px) > 3:
            hull = cv2.convexHull(np.array(px, np.float32)).astype(np.int32)
            cv2.fillConvexPoly(img, hull, OBJ_BGR[label])
    # plough visible at the bottom of the image (dark grey)
    for s in (1, -1):
        poly = proj_poly([local_to_world(pose, 0.15, 0.05 * s) + (0.16,), local_to_world(pose, 0.32, 0.23 * s) + (0.16,),
                          local_to_world(pose, 0.32, 0.23 * s) + (0.01,), local_to_world(pose, 0.15, 0.05 * s) + (0.01,)])
        if poly is not None:
            cv2.fillPoly(img, [poly.astype(np.int32)], (60, 60, 65))
    msg = Image(height=H, width=W, encoding='rgb8', step=W * 3)
    msg.data = img[:, :, ::-1].tobytes()
    msg.header.stamp = _Clock().now().to_msg()
    return msg, img


def raycast():
    lx, ly = local_to_world(pose, -0.10, 0.0)
    n = 333
    ranges = []
    for i in range(n):
        a = pose[2] - 2.9 + i * (5.8 / (n - 1))
        dx, dy = math.cos(a), math.sin(a)
        best = math.inf
        for x0, x1, y0, y1 in BOXES:     # slab method
            tmin, tmax = 0.0, math.inf
            ok = True
            for o, d, lo, hi in ((lx, dx, x0, x1), (ly, dy, y0, y1)):
                if abs(d) < 1e-12:
                    if not lo <= o <= hi:
                        ok = False
                else:
                    t1, t2 = (lo - o) / d, (hi - o) / d
                    tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
            if ok and tmin <= tmax and tmin > 0:
                best = min(best, tmin)
        ox, oy = objects['large_sphere']          # only the large sphere reaches lidar height
        circles = [(ox, oy, math.sqrt(0.3 ** 2 - 0.13 ** 2))] + PILLARS
        for cx, cy, rc in circles:
            fx, fy = lx - cx, ly - cy
            b = fx * dx + fy * dy
            c = fx * fx + fy * fy - rc * rc
            disc = b * b - c
            if disc >= 0:
                t = -b - math.sqrt(disc)
                if t > 0:
                    best = min(best, t)
        ranges.append(best + _rng.gauss(0.0, LIDAR_NOISE) if best < 8.0 else math.inf)
    msg = LaserScan(angle_min=-2.9, angle_max=2.9, angle_increment=5.8 / (n - 1),
                    range_min=0.08, range_max=8.0, ranges=ranges)
    msg.header.stamp = _Clock().now().to_msg()
    msg.header.frame_id = 'lidar_link'
    return msg


def odom_msg():
    ox, oy = world_to_local(START, odom_pose[0], odom_pose[1])
    th = wrap(odom_pose[2] - START[2])
    m = Odometry()
    m.pose.pose.position.x, m.pose.pose.position.y = ox, oy
    m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(th / 2), math.cos(th / 2)
    return m


# ------------------------------------------------------------------ physics
def move(v, w, dt):
    pose[0] += v * math.cos(pose[2]) * dt
    pose[1] += v * math.sin(pose[2]) * dt
    pose[2] = wrap(pose[2] + w * dt)
    pushing = False
    for label, obj in objects.items():
        spec = OBJECTS[label]
        lx, ly = world_to_local(pose, *obj)
        if 0.0 < lx < spec.seated and abs(ly) < 0.23 + 0.3 * spec.radius:
            obj[0], obj[1] = local_to_world(pose, spec.seated, ly * 0.9)
            pushing = True
    k = 1.0 + (SLIP if pushing and v > 0 else 0.0)
    odom_pose[0] += k * v * math.cos(pose[2]) * dt
    odom_pose[1] += k * v * math.sin(pose[2]) * dt
    odom_pose[2] = pose[2]


# ------------------------------------------------------------------ run
rclpy.init()
det, wm, ctl = ObjectDetectorNode(), WorldModelNode(), PushControllerNode()
safety, scanmon, strip, teleop = CmdVelSafetyNode(), ScanMonitorNode(), StripDetectorNode(), TeleopKeyboardNode()
gripper = GripperControllerNode()
claw_log = []   # (time, mode, left target, right target) whenever the claw command changes

info = CameraInfo()
info.k = [CAM.fx, 0, CAM.cx, 0, CAM.fy, CAM.cy, 0, 0, 1]
det.subs['camera_info'](info)


def route(pub_node, topic, sub_nodes, sub_topic=None):
    """Deliver everything a node published on `topic` to the subscribers, then clear."""
    msgs = pub_node.pubs[topic].sent
    for m in msgs:
        for n in sub_nodes:
            n.subs[sub_topic or topic](m)
    pub_node.pubs[topic].sent = []
    return msgs


DT = 0.05
step = 0
saved = False
log_status = None
while _Clock.t < 900:
    _Clock.t += DT
    step += 1
    o = odom_msg()
    wm.subs['odom'](o)
    ctl.subs['odom'](o)
    if step % 2 == 0:                       # 10 Hz lidar
        scan = raycast()
        scanmon.subs['scan'](scan)
        ctl.subs['scan'](scan)
        route(scanmon, 'scan_summary', [ctl, safety, teleop])
        scanmon.pubs['scan_markers'].sent = []
    if step % 4 == 0:                       # 5 Hz camera (enough for the logic)
        img_msg, img = render()
        det.subs['image'](img_msg)
        strip.subs['image'](img_msg)
        route(det, 'detections', [wm])
        route(strip, 'strip_detection', [teleop])
        if not saved and _Clock.t > 1.0:
            cv2.imwrite(os.path.join(HERE, 'frame_start.png'), img)
            dbg = det.pubs['detections/debug_image'].sent[-1]
            cv2.imwrite(os.path.join(HERE, 'frame_start_debug.png'),
                        np.frombuffer(dbg.data, np.uint8).reshape(H, W, 3))
            saved = True
        for t in ('detections/debug_image', 'strip_debug_image', 'strip_mask'):
            for n in (det, strip):
                if t in n.pubs:
                    n.pubs[t].sent = []
    if step % 10 == 0:
        for cb in wm.timers:
            cb()
        route(wm, 'world_model', [ctl])
        wm.pubs['world_model/markers'].sent = []
    if step == 20:                          # user presses '1' then 'm' in teleop
        for k in ('1', 'm'):
            teleop.handle_key(k)
            route(teleop, 'autonomy/target', [ctl])
            route(teleop, 'autonomy/enable', [ctl])
        if TARGET != 'large_sphere':
            from std_msgs.msg import String
            ctl.subs['autonomy/target'](String(data=TARGET))
    for cb in ctl.timers:
        cb()
    route(ctl, 'cmd_vel_auto', [safety])
    route(ctl, 'gripper/command', [gripper])
    if step % 10 == 0:
        for cb in gripper.timers:
            cb()
    route(gripper, 'gripper/state', [teleop])
    left = gripper.pubs['claw_left/cmd_pos'].sent
    right = gripper.pubs['claw_right/cmd_pos'].sent
    if left and (not claw_log or claw_log[-1][1] != gripper.mode):
        claw_log.append((round(_Clock.t, 1), gripper.mode, left[-1].data, right[-1].data))
    gripper.pubs['claw_left/cmd_pos'].sent = []
    gripper.pubs['claw_right/cmd_pos'].sent = []
    st = route(ctl, 'autonomy/status', [teleop])
    ctl.pubs['autonomy/plan'].sent = []
    if step % 2 == 0:   # teleop at 10 Hz (its status line printing is skipped here)
        teleop.pubs['cmd_vel_in'].sent = [teleop.current_twist()]
        route(teleop, 'cmd_vel_in', [safety])
    for cb in safety.timers:
        cb()
    out = safety.pubs['cmd_vel'].sent[-1]
    safety.pubs['cmd_vel'].sent = []
    move(out.linear.x, out.angular.z, DT)
    if st and st[-1].data != log_status:
        log_status = st[-1].data
        print(f't={_Clock.t:6.1f}s pose=({pose[0]:+.2f},{pose[1]:+.2f}) {log_status}')
    if step > 40 and st and st[-1].data.split(' ', 1)[0] in ('DONE', 'FAILED', 'BLOCKED'):
        break

print("obstacles (odom):", [(round(a,2), round(b,2)) for a, b in ctl.fsm.obstacles]); print("world model objects:", {k: (round(o.x,2), round(o.y,2)) for k, o in ctl.objects.items()})
if TARGET in objects:
    from pde4430_autonomy.core.world_model import Bay as _Bay
    _rel = (objects[TARGET][0] - 0.0, objects[TARGET][1] - 1.6)
    print('%s final depth past the strip centre: %.2f m (slot %.2f)' % (
        TARGET, _rel[1], {'large_sphere': 0.88, 'small_sphere': 0.35, 'cylinder': 0.35}[TARGET]))
print('final objects:', {k: (round(v[0], 2), round(v[1], 2)) for k, v in objects.items()})
print('world model:', {k: (round(t.x, 2), round(t.y, 2)) for k, t in wm.wm.objects.items()},
      'bay', None if wm.wm.bay is None else (round(wm.wm.bay.cx, 2), round(wm.wm.bay.cy, 2)))
print('claw modes over time:', [(t, m) for t, m, _, _ in claw_log])
ok = in_bay(TARGET, objects[TARGET])
print(f'{TARGET} in bay (true position):', ok)
sys.exit(0 if ok else 1)
