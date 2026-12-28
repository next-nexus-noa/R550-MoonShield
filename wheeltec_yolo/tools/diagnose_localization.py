#!/usr/bin/env python3
"""Read-only scan/TF timing capture. Run while navigation is running."""
import argparse
import collections
import json
import time
from pathlib import Path

import rclpy
import tf2_ros
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PoseWithCovarianceStamped
from tf2_msgs.msg import TFMessage


class Probe(Node):
    def __init__(self, output):
        super().__init__('localization_timing_probe')
        self.output = output
        self.scans = collections.deque(maxlen=100)
        self.processed = set()
        self.latest_amcl = None
        self.buf = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buf, self)
        self.create_subscription(LaserScan, '/scan', self.scan, qos_profile_sensor_data)
        pose_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                              reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.amcl, pose_qos)
        self.create_subscription(TFMessage, '/tf', self.transforms, qos_profile_sensor_data)
        self.create_timer(.2, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds/1e9

    def emit(self, item):
        self.output.write(json.dumps(item, ensure_ascii=False)+'\n')
        self.output.flush()

    def scan(self, msg):
        stamp = msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
        self.emit(dict(kind='scan_received', stamp=stamp, received=self.now(),
                       frame=msg.header.frame_id))
        self.scans.append(msg)

    def amcl(self, msg):
        self.latest_amcl = dict(stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9,
            received=self.now(),
            x=msg.pose.pose.position.x, y=msg.pose.pose.position.y,
            orientation=dict(x=msg.pose.pose.orientation.x, y=msg.pose.pose.orientation.y,
                             z=msg.pose.pose.orientation.z, w=msg.pose.pose.orientation.w),
            covariance_x=msg.pose.covariance[0], covariance_y=msg.pose.covariance[7],
            covariance_yaw=msg.pose.covariance[35])

    def transforms(self, msg):
        now = self.now()
        for tf in msg.transforms:
            if tf.child_frame_id in ('odom_combined', 'base_footprint', 'laser'):
                self.emit(dict(kind='tf', parent=tf.header.frame_id, child=tf.child_frame_id,
                    stamp=tf.header.stamp.sec+tf.header.stamp.nanosec/1e9, received=now,
                    translation=dict(x=tf.transform.translation.x, y=tf.transform.translation.y,
                                     z=tf.transform.translation.z),
                    rotation=dict(x=tf.transform.rotation.x, y=tf.transform.rotation.y,
                                  z=tf.transform.rotation.z, w=tf.transform.rotation.w)))

    def tick(self):
        # Delay lookup briefly so late TFs get an opportunity to arrive.
        now = self.now()
        for scan in list(self.scans):
            stamp = scan.header.stamp.sec+scan.header.stamp.nanosec/1e9
            if stamp in self.processed or now-stamp < .5:
                continue
            self.processed.add(stamp)
            row = dict(kind='scan', stamp=stamp, age=now-stamp, frame=scan.header.frame_id,
                       amcl=self.latest_amcl, transforms={})
            for target, source in (('base_footprint', scan.header.frame_id),
                    ('odom_combined', 'base_footprint'), ('map', 'odom_combined'),
                    ('map', scan.header.frame_id)):
                key = target+' <- '+source
                try:
                    self.buf.lookup_transform(target, source, rclpy.time.Time.from_msg(scan.header.stamp))
                    row['transforms'][key] = 'ok'
                except tf2_ros.TransformException as exc:
                    row['transforms'][key] = str(exc)
            self.emit(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=30.)
    parser.add_argument('--output', default='/home/wheeltec/wheeltec_ros2/localization_timing.jsonl')
    args = parser.parse_args()
    if not 0 < args.seconds <= 300:
        parser.error('--seconds must be between 0 and 300')
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    rclpy.init(args=[])
    with path.open('w', encoding='utf-8') as output:
        node = Probe(output)
        try:
            for topic in ('/tf', '/tf_static', '/scan'):
                # Endpoints include publisher identities, useful for detecting
                # competing TF publishers without modifying any running node.
                rclpy.spin_once(node, timeout_sec=.5)
                node.emit(dict(kind='publishers', topic=topic, nodes=[
                    i.node_namespace.rstrip('/')+'/'+i.node_name
                    for i in node.get_publishers_info_by_topic(topic)]))
            end = time.monotonic()+args.seconds
            while rclpy.ok() and time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=.1)
        except KeyboardInterrupt:
            pass
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
    print('诊断记录已保存：'+str(path))


if __name__ == '__main__':
    main()
