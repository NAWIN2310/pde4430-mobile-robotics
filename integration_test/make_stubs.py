"""Create a minimal fake rclpy + message packages so node code can be smoke-tested without ROS.

This is NOT a ROS implementation: publishers record messages, subscriptions/timers are
stored so a test script can call them directly. It catches typos, wrong field names and
plumbing errors in the node code.
"""
import os
import re
import sys
import textwrap

OUT = sys.argv[1]   # where to write the fake packages
WS = sys.argv[2]    # workspace root (to read pde4430_interfaces/msg)


def write(rel, text):
    path = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(textwrap.dedent(text))


write('msgbase.py', '''
    import copy
    class Msg:
        _fields = {}
        def __init__(self, **kw):
            for k, v in self._fields.items():
                setattr(self, k, v() if callable(v) else copy.deepcopy(v))
            for k, v in kw.items():
                if k not in self._fields:
                    raise AttributeError(f'{type(self).__name__} has no field {k}')
                setattr(self, k, v)
        def __setattr__(self, k, v):
            if k not in self._fields:
                raise AttributeError(f'{type(self).__name__} has no field {k}')
            # Strict like real ROS 2: bool fields need a Python bool, numeric fields a Python
            # int/float (a NumPy bool aborts a real node, see object_detector fix).
            default = self._fields[k]
            if isinstance(default, bool) and type(v) is not bool:
                raise TypeError(f'{type(self).__name__}.{k} must be bool, got {type(v).__name__}')
            if (isinstance(default, (int, float)) and not isinstance(default, bool)
                    and type(v) not in (int, float)):
                raise TypeError(f'{type(self).__name__}.{k} must be int/float, got {type(v).__name__}')
            object.__setattr__(self, k, v)
        def __repr__(self):
            return f'{type(self).__name__}({ {k: getattr(self, k) for k in self._fields} })'
    def make(name, fields, consts=None):
        cls = type(name, (Msg,), {'_fields': fields})
        for k, v in (consts or {}).items():
            setattr(cls, k, v)
        return cls
''')

write('builtin_interfaces/__init__.py', '')
write('builtin_interfaces/msg.py', '''
    from msgbase import make
    Time = make('Time', {'sec': 0, 'nanosec': 0})
''')
write('std_msgs/__init__.py', '')
write('std_msgs/msg.py', '''
    from msgbase import make
    from builtin_interfaces.msg import Time
    Header = make('Header', {'stamp': Time, 'frame_id': ''})
    Bool = make('Bool', {'data': False})
    String = make('String', {'data': ''})
    Float64 = make('Float64', {'data': 0.0})
    Empty = make('Empty', {})
    ColorRGBA = make('ColorRGBA', {'r': 0.0, 'g': 0.0, 'b': 0.0, 'a': 0.0})
''')
write('geometry_msgs/__init__.py', '')
write('geometry_msgs/msg.py', '''
    from msgbase import make
    Vector3 = make('Vector3', {'x': 0.0, 'y': 0.0, 'z': 0.0})
    Point = make('Point', {'x': 0.0, 'y': 0.0, 'z': 0.0})
    Quaternion = make('Quaternion', {'x': 0.0, 'y': 0.0, 'z': 0.0, 'w': 1.0})
    Pose = make('Pose', {'position': Point, 'orientation': Quaternion})
    PoseWithCovariance = make('PoseWithCovariance', {'pose': Pose, 'covariance': [0.0] * 36})
    Twist = make('Twist', {'linear': Vector3, 'angular': Vector3})
    TwistWithCovariance = make('TwistWithCovariance', {'twist': Twist, 'covariance': [0.0] * 36})
    Transform = make('Transform', {'translation': Vector3, 'rotation': Quaternion})
    from std_msgs.msg import Header
    TransformStamped = make('TransformStamped', {'header': Header, 'child_frame_id': '',
                                                 'transform': Transform})
''')
write('nav_msgs/__init__.py', '')
write('nav_msgs/msg.py', '''
    from msgbase import make
    from std_msgs.msg import Header
    from geometry_msgs.msg import PoseWithCovariance, TwistWithCovariance
    Odometry = make('Odometry', {'header': Header, 'child_frame_id': '', 'pose': PoseWithCovariance,
                                 'twist': TwistWithCovariance})
''')
write('sensor_msgs/__init__.py', '')
write('sensor_msgs/msg.py', '''
    from msgbase import make
    from std_msgs.msg import Header
    Image = make('Image', {'header': Header, 'height': 0, 'width': 0, 'encoding': '',
                           'is_bigendian': 0, 'step': 0, 'data': b''})
    from geometry_msgs.msg import Vector3, Quaternion
    Imu = make('Imu', {'header': Header, 'orientation': Quaternion, 'angular_velocity': Vector3,
                       'linear_acceleration': Vector3})
    CameraInfo = make('CameraInfo', {'header': Header, 'k': [0.0] * 9})
    LaserScan = make('LaserScan', {'header': Header, 'angle_min': 0.0, 'angle_max': 0.0,
                                   'angle_increment': 0.0, 'range_min': 0.0, 'range_max': 0.0,
                                   'ranges': []})
''')
write('visualization_msgs/__init__.py', '')
write('visualization_msgs/msg.py', '''
    from msgbase import make
    from std_msgs.msg import Header, ColorRGBA
    from geometry_msgs.msg import Pose, Vector3
    Marker = make('Marker', {'header': Header, 'ns': '', 'id': 0, 'type': 0, 'action': 0,
                             'pose': Pose, 'scale': Vector3, 'color': ColorRGBA, 'points': list},
                  {'ARROW': 0, 'SPHERE': 2, 'CYLINDER': 3, 'LINE_STRIP': 4, 'ADD': 0, 'DELETE': 2})
    MarkerArray = make('MarkerArray', {'markers': list})
''')
write('tf2_ros/__init__.py', '''
    class TransformBroadcaster:
        def __init__(self, node):
            self.sent = []
        def sendTransform(self, tf):
            self.sent.append(tf)
''')
write('rcl_interfaces/__init__.py', '')
write('rcl_interfaces/msg.py', '''
    from msgbase import make
    SetParametersResult = make('SetParametersResult', {'successful': False, 'reason': ''})
''')

# Our own interfaces from the .msg files
TYPES = {'bool': False, 'float32': 0.0, 'float64': 0.0, 'string': "''", 'int32': 0}
lines = ['from msgbase import make', 'from std_msgs.msg import Header',
         'from builtin_interfaces.msg import Time']
msgdir = os.path.join(WS, 'pde4430_interfaces', 'msg')
order = ['StripDetection', 'ScanSummary', 'Detection', 'DetectionArray']
for name in order:
    fields = []
    for raw in open(os.path.join(msgdir, name + '.msg')):
        line = raw.split('#')[0].strip()
        if not line:
            continue
        typ, fname = line.split()[:2]
        if typ == 'std_msgs/Header':
            fields.append(f"'{fname}': Header")
        elif typ == 'builtin_interfaces/Time':
            fields.append(f"'{fname}': Time")
        elif typ.endswith('[]'):
            fields.append(f"'{fname}': list")
        else:
            fields.append(f"'{fname}': {TYPES[typ]}")
    lines.append(f"{name} = make('{name}', {{{', '.join(fields)}}})")
write('pde4430_interfaces/__init__.py', '')
write('pde4430_interfaces/msg.py', '\n'.join(lines) + '\n')

write('rclpy/__init__.py', '''
    _ok = False
    def init(args=None):
        global _ok; _ok = True
    def ok():
        return _ok
    def shutdown():
        global _ok; _ok = False
    def spin(node):
        pass
''')
write('rclpy/qos.py', 'qos_profile_sensor_data = 5\n')
write('rclpy/node.py', '''
    class _Param:
        def __init__(self, name, value):
            self.name, self.value = name, value
    class _Pub:
        def __init__(self, topic):
            self.topic, self.sent, self.subs = topic, [], 1
        def publish(self, msg):
            self.sent.append(msg)
        def get_subscription_count(self):
            return self.subs
    class _Logger:
        def __init__(self, name): self.name = name
        def _log(self, lvl, msg, **kw): print(f'[{lvl}] [{self.name}] {msg}')
        def info(self, m, **kw): self._log('INFO', m)
        def warn(self, m, **kw): self._log('WARN', m)
        def error(self, m, **kw): self._log('ERROR', m)
    class _Time:
        def __init__(self, ns): self.nanoseconds = ns
        def __sub__(self, o): return _Time(self.nanoseconds - o.nanoseconds)
        def to_msg(self):
            from builtin_interfaces.msg import Time
            return Time(sec=self.nanoseconds // 10**9, nanosec=self.nanoseconds % 10**9)
    class _Clock:
        t = 0.0
        def now(self): return _Time(int(_Clock.t * 1e9))
    class Node:
        def __init__(self, name):
            self._name = name
            self._stub_params, self.pubs, self.subs, self.timers = {}, {}, {}, []
            self._param_cb = None
        def declare_parameter(self, name, value):
            self._stub_params[name] = _Param(name, value)
        def get_parameter(self, name):
            return self._stub_params[name]
        def set_param(self, name, value):
            p = _Param(name, value)
            if self._param_cb:
                r = self._param_cb([p])
                if not r.successful:
                    return r
            self._stub_params[name] = p
            from rcl_interfaces.msg import SetParametersResult
            return SetParametersResult(successful=True)
        def add_on_set_parameters_callback(self, cb):
            self._param_cb = cb
        def create_publisher(self, typ, topic, qos):
            self.pubs[topic] = _Pub(topic); return self.pubs[topic]
        def create_subscription(self, typ, topic, cb, qos):
            self.subs[topic] = cb
        def create_timer(self, period, cb):
            self.timers.append(cb)
        def get_logger(self): return _Logger(self._name)
        def get_clock(self): return _Clock()
        def destroy_node(self): pass
''')
print('stubs written to', OUT)
