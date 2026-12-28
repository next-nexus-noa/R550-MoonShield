"""Direct laser evidence for semantic object presence, movement and removal."""
import json
import math
from collections import deque

import rclpy
import tf2_ros
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String
from wheeltec_yolo.object_lifecycle import frame_updates


class DynamicObjectMonitor(Node):
    def __init__(self):
        super().__init__('dynamic_object_monitor')
        for name, value in [('analyse_period', .5), ('object_radius', .12),
                            ('free_margin', .10), ('minimum_beams', 4), ('allow_inf_clear', True)]:
            self.declare_parameter(name, value)
        self.period = float(self.get_parameter('analyse_period').value)
        self.radius = float(self.get_parameter('object_radius').value)
        self.margin = float(self.get_parameter('free_margin').value)
        self.minimum_beams = int(self.get_parameter('minimum_beams').value)
        self.allow_inf_clear = bool(self.get_parameter('allow_inf_clear').value)
        if (not all(math.isfinite(v) and v > 0 for v in (self.period, self.radius, self.margin))
                or self.minimum_beams < 1):
            raise ValueError('动态监控的周期、半径、余量和束数须为正')
        self.scans = deque(maxlen=20)
        self.grid = None
        self.objects = []
        self.snapshot_at = -math.inf
        self.last_scan = -math.inf
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, '/map', self._map, qos)
        self.create_subscription(String, '/semantic_objects', self._objects, qos)
        self.create_subscription(LaserScan, '/scan', self.scans.append, qos_profile_sensor_data)
        self.pub = self.create_publisher(String, '/object_updates', 10)
        self.evidence_pub = self.create_publisher(String, '/object_evidence', 10)
        self.buf = tf2_ros.Buffer()
        tf2_ros.TransformListener(self.buf, self)
        self.create_timer(self.period, self._tick)
        self.get_logger().info('动态对象监控就绪：遮挡保留，连续直接扫空后确认移除；盲区受阻记录不自动移除')

    def _now(self):
        return self.get_clock().now().nanoseconds/1e9

    def _map(self, msg):
        q = msg.info.origin.orientation
        self.grid = dict(width=msg.info.width, height=msg.info.height,
            resolution=msg.info.resolution, data=msg.data,
            origin=(msg.info.origin.position.x, msg.info.origin.position.y,
                    math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))))

    def _objects(self, msg):
        try:
            data = json.loads(msg.data)
            if data['frame_id'] == 'map' and 0 <= self._now()-data['stamp'] <= 3.:
                self.objects, self.snapshot_at = data['objects'], self._now()
        except (ValueError, KeyError, TypeError):
            return

    def _tick(self):
        now = self._now()
        if self.grid is None or now-self.snapshot_at > 3.:
            return
        for scan in reversed(self.scans):
            stamp = scan.header.stamp.sec+scan.header.stamp.nanosec/1e9
            if stamp <= self.last_scan or not 0 <= now-stamp <= .75:
                continue
            try:
                tf = self.buf.lookup_transform('map', scan.header.frame_id,
                    rclpy.time.Time.from_msg(scan.header.stamp), rclpy.duration.Duration(seconds=0.))
            except tf2_ros.TransformException:
                continue
            q, t = tf.transform.rotation, tf.transform.translation
            if abs(2*(q.x*q.z-q.w*q.y)) > .05 or abs(2*(q.y*q.z+q.w*q.x)) > .05:
                return
            laser = (t.x, t.y, math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)),
                     1 if 1-2*(q.x*q.x+q.y*q.y) > 0 else -1)
            updates = frame_updates(scan, laser, self.objects, self.grid,
                                    self.radius, self.margin, self.minimum_beams, self.allow_inf_clear)
            self.last_scan = stamp
            message = String(data=json.dumps(dict(frame_id='map', stamp=stamp, updates=updates)))
            self.pub.publish(message)
            self.evidence_pub.publish(message)
            return


def main(args=None):
    rclpy.init(args=args)
    node = DynamicObjectMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
