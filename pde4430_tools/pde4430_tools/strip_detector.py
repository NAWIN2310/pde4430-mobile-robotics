"""strip_detector node: finds the coloured floor strip at the bay opening.

Subscribes:
    image (sensor_msgs/Image)            camera frames, rgb8 or bgr8
Publishes:
    strip_detection (pde4430_interfaces/StripDetection)
    strip_debug_image (sensor_msgs/Image) annotated frame, only when someone subscribes
    strip_mask (sensor_msgs/Image)        binary mask, only when someone subscribes

All HSV thresholds are ROS parameters and can be tuned live, e.g. with
`ros2 run rqt_reconfigure rqt_reconfigure` while watching strip_debug_image.

cv_bridge is deliberately not used: image conversion is done with NumPy, which
avoids the cv_bridge / NumPy 2 binary incompatibility seen on some installs.
"""

import numpy as np
import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from pde4430_interfaces.msg import StripDetection
from pde4430_tools.core.strip_detection import StripThresholds, annotate, detect_strip

# Parameter names that map one-to-one onto StripThresholds fields.
_THRESHOLD_PARAMS = ('h_low', 'h_high', 's_low', 's_high', 'v_low', 'v_high',
                     'roi_top_fraction', 'min_area_fraction', 'morph_kernel')


def image_to_bgr(msg: Image) -> np.ndarray:
    """Convert an rgb8/bgr8 sensor_msgs/Image to an HxWx3 BGR array (copy)."""
    if msg.encoding not in ('rgb8', 'bgr8'):
        raise ValueError(f'unsupported encoding {msg.encoding!r} (need rgb8 or bgr8)')
    buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    img = buf[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    return img[:, :, ::-1].copy() if msg.encoding == 'rgb8' else img.copy()


def array_to_image(arr: np.ndarray, header, encoding: str) -> Image:
    """Wrap a bgr8 (HxWx3) or mono8 (HxW) array in a sensor_msgs/Image."""
    msg = Image()
    msg.header = header
    msg.height, msg.width = arr.shape[:2]
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = arr.strides[0]
    msg.data = np.ascontiguousarray(arr).tobytes()
    return msg


class StripDetectorNode(Node):
    """Wraps core.strip_detection in ROS topics and live-tunable parameters."""

    def __init__(self):
        super().__init__('strip_detector')
        defaults = StripThresholds()
        for name in _THRESHOLD_PARAMS:
            self.declare_parameter(name, getattr(defaults, name))
        self.thresholds = self._read_thresholds()
        self.add_on_set_parameters_callback(self._on_params)

        self.pub_det = self.create_publisher(StripDetection, 'strip_detection', 10)
        self.pub_debug = self.create_publisher(Image, 'strip_debug_image', 1)
        self.pub_mask = self.create_publisher(Image, 'strip_mask', 1)
        self.create_subscription(Image, 'image', self._on_image, qos_profile_sensor_data)

        self._was_detected = None  # for logging state changes only
        self.get_logger().info(f'strip_detector ready, thresholds: {self.thresholds}')

    def _read_thresholds(self) -> StripThresholds:
        values = {n: self.get_parameter(n).value for n in _THRESHOLD_PARAMS}
        return StripThresholds(**values)

    def _on_params(self, params) -> SetParametersResult:
        """Validate and apply live parameter changes."""
        candidate = {n: getattr(self.thresholds, n) for n in _THRESHOLD_PARAMS}
        for p in params:
            if p.name in candidate:
                candidate[p.name] = p.value
        for key in ('h_low', 'h_high'):
            if not 0 <= int(candidate[key]) <= 179:
                return SetParametersResult(successful=False, reason=f'{key} must be 0..179')
        for key in ('s_low', 's_high', 'v_low', 'v_high'):
            if not 0 <= int(candidate[key]) <= 255:
                return SetParametersResult(successful=False, reason=f'{key} must be 0..255')
        if not 0.0 <= float(candidate['roi_top_fraction']) < 1.0:
            return SetParametersResult(successful=False, reason='roi_top_fraction must be 0..<1')
        self.thresholds = StripThresholds(**candidate)
        return SetParametersResult(successful=True)

    def _on_image(self, msg: Image):
        try:
            bgr = image_to_bgr(msg)
        except ValueError as exc:
            self.get_logger().error(str(exc), throttle_duration_sec=5.0)
            return

        result, mask = detect_strip(bgr, self.thresholds)

        out = StripDetection()
        out.header = msg.header
        out.detected = result.detected
        out.offset = result.offset
        out.area_fraction = result.area_fraction
        out.bottom_fraction = result.bottom_fraction
        out.angle = result.angle
        self.pub_det.publish(out)

        if result.detected != self._was_detected:
            self.get_logger().info('strip detected' if result.detected else 'strip lost')
            self._was_detected = result.detected

        # Debug images cost CPU, so only build them when something is listening.
        if self.pub_debug.get_subscription_count() > 0:
            self.pub_debug.publish(array_to_image(annotate(bgr, result, self.thresholds),
                                                  msg.header, 'bgr8'))
        if self.pub_mask.get_subscription_count() > 0:
            self.pub_mask.publish(array_to_image(mask, msg.header, 'mono8'))


def main(args=None):
    rclpy.init(args=args)
    node = StripDetectorNode()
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
