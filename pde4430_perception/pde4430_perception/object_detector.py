"""object_detector node: finds the three objects and the bay strip in camera images.

Subscribes:
    image        (sensor_msgs/Image)       camera frames (rgb8/bgr8)
    camera_info  (sensor_msgs/CameraInfo)  intrinsics; falls back to the hfov parameter
Publishes:
    detections   (pde4430_interfaces/DetectionArray)  positions in base_footprint
    detections/debug_image (sensor_msgs/Image)        annotated frame, only if subscribed

Each target is found by colour (HSV threshold, largest blob) and its position is
estimated from the blob's silhouette and the known object size (see
core/object_estimation.py). Nothing here uses Gazebo ground truth: only the camera
image and the camera's mounting position on the robot.
"""

import math
import traceback

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from pde4430_interfaces.msg import Detection, DetectionArray
from pde4430_perception.core.camera_model import CameraModel
from pde4430_perception.core.object_estimation import estimate_object, estimate_strip
from pde4430_tools.core.strip_detection import StripThresholds, detect_strip
from pde4430_tools.strip_detector import array_to_image, image_to_bgr

# Defaults for the assessment_bay world (OpenCV HSV: H 0-179). Override in config/perception.yaml.
DEFAULT_TARGETS = {
    'large_sphere': dict(shape='sphere', radius=0.30, colour=(255, 120, 0),
                         h_low=100, h_high=130, s_low=120, v_low=40, min_area_fraction=0.0005),
    'small_sphere': dict(shape='sphere', radius=0.10, colour=(0, 0, 255),
                         h_low=170, h_high=10, s_low=120, v_low=40, min_area_fraction=0.0002),
    'cylinder': dict(shape='cylinder', radius=0.10, colour=(0, 200, 0),
                     h_low=45, h_high=75, s_low=120, v_low=40, min_area_fraction=0.0002),
    'strip': dict(shape='strip', radius=0.0, colour=(0, 220, 255),
                  h_low=20, h_high=35, s_low=100, v_low=80, min_area_fraction=0.0002),
}
_HSV_KEYS = ('h_low', 'h_high', 's_low', 'v_low', 'min_area_fraction')


class ObjectDetectorNode(Node):
    """Colour-blob detection plus geometric position estimation for each target."""

    def __init__(self):
        super().__init__('object_detector')
        # Camera mounting in base_footprint (must match urdf/pusher_bot.urdf.xacro).
        self.declare_parameter('camera_x', -0.135)
        self.declare_parameter('camera_z', 0.58)
        self.declare_parameter('camera_pitch', 0.5)
        self.declare_parameter('hfov', 1.2)           # used until camera_info arrives
        self.declare_parameter('frame_id', 'base_footprint')
        for label, cfg in DEFAULT_TARGETS.items():
            self.declare_parameter(f'{label}.enabled', True)
            for key in _HSV_KEYS:
                self.declare_parameter(f'{label}.{key}', cfg[key])

        self.intrinsics = None  # (fx, fy, cx, cy) from CameraInfo
        self.pub = self.create_publisher(DetectionArray, 'detections', 10)
        self.pub_debug = self.create_publisher(Image, 'detections/debug_image', 1)
        self.create_subscription(Image, 'image', self._on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, 'camera_info', self._on_info, qos_profile_sensor_data)
        self.get_logger().info('object_detector ready')

    def _on_info(self, msg: CameraInfo):
        if msg.k[0] > 0:
            self.intrinsics = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def _camera(self, width: int, height: int) -> CameraModel:
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        mount = dict(x=gp('camera_x'), y=0.0, z=gp('camera_z'), pitch=gp('camera_pitch'))
        if self.intrinsics is not None:
            fx, fy, cx, cy = self.intrinsics
            return CameraModel(fx, fy, cx, cy, **mount)
        return CameraModel.from_fov(width, height, gp('hfov'), **mount)

    def _thresholds(self, label: str) -> StripThresholds:
        v = {k: self.get_parameter(f'{label}.{k}').value for k in _HSV_KEYS}
        # No morphological opening for the strip: far away it is only 1-2 px tall and an
        # opening would erase it. Objects are large blobs and benefit from the clean-up.
        kernel = 0 if label == 'strip' else 3
        return StripThresholds(roi_top_fraction=0.0, morph_kernel=kernel, **v)

    def _on_image(self, msg: Image):
        """Never let one bad frame kill the node: log the error and carry on."""
        try:
            self._process_image(msg)
        except Exception:  # noqa: BLE001
            self.get_logger().error('frame skipped:\n' + traceback.format_exc(),
                                    throttle_duration_sec=2.0)

    def _process_image(self, msg: Image):
        try:
            bgr = image_to_bgr(msg)
        except ValueError as exc:
            self.get_logger().error(str(exc), throttle_duration_sec=5.0)
            return
        h, w = bgr.shape[:2]
        cam = self._camera(w, h)
        debug = bgr.copy() if self.pub_debug.get_subscription_count() > 0 else None

        out = DetectionArray()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.get_parameter('frame_id').value

        for label, cfg in DEFAULT_TARGETS.items():
            if not self.get_parameter(f'{label}.enabled').value:
                continue
            res, _ = detect_strip(bgr, self._thresholds(label))
            if not res.detected:
                continue
            if cfg['shape'] == 'strip':
                est = estimate_strip(res.contour, cam, w, h)
            else:
                est = estimate_object(res.contour, cam, cfg['radius'], cfg['shape'], w, h)
            if not math.isfinite(est.x):
                continue

            d = Detection()
            d.label = label
            # Plain Python types: ROS message fields reject NumPy bool/float (that aborts the node).
            d.reliable = bool(est.reliable)
            d.x, d.y, d.yaw = float(est.x), float(est.y), float(est.yaw)
            d.range, d.bearing = float(est.range), float(est.bearing)
            d.area_fraction = float(res.area_fraction)
            out.detections.append(d)

            if debug is not None:
                cv2.drawContours(debug, [res.contour], -1, cfg['colour'], 2)
                text = f'{label} ({est.x:.2f},{est.y:.2f}){"" if est.reliable else " ?"}'
                cv2.putText(debug, text, res.centroid_px, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 0, 0), 3)
                cv2.putText(debug, text, res.centroid_px, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            cfg['colour'], 1)

        self.pub.publish(out)
        if debug is not None:
            self.pub_debug.publish(array_to_image(debug, msg.header, 'bgr8'))


def main(args=None):
    rclpy.init(args=args)
    node = ObjectDetectorNode()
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
