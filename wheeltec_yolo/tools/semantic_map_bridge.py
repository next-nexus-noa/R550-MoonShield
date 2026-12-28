#!/usr/bin/env python3
"""Publish a complete base-map + live semantic overlay for Nav2 StaticLayers."""
import copy
import json
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String
from wheeltec_yolo.object_lifecycle import overlay, navigation_objects


class SemanticMapBridge(Node):
    def __init__(self):
        super().__init__('semantic_map_bridge')
        self.declare_parameter('semantic_radius', .15)
        self.radius = float(self.get_parameter('semantic_radius').value)
        self.grid, self.objects = None, []
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(OccupancyGrid, '/semantic_map', qos)
        self.create_subscription(OccupancyGrid, '/map', self.map_cb, qos)
        self.create_subscription(String, '/semantic_objects', self.objects_cb, qos)
        self.create_timer(1., self.publish)

    def map_cb(self, msg):
        self.grid = msg
        self.publish()  # empty semantic snapshot lets Nav2 start before patrol

    def objects_cb(self, msg):
        try:
            payload = json.loads(msg.data)
            if payload['frame_id'] != 'map':
                return
            self.objects = payload['objects']
            self.publish()
        except (ValueError, KeyError, TypeError) as exc:
            self.get_logger().warn('语义快照无效，保留上一份占用：'+str(exc))

    def publish(self):
        if self.grid is None:
            return
        msg = copy.deepcopy(self.grid)
        now = self.get_clock().now()
        msg.header.stamp = now.to_msg()
        msg.data = overlay(msg.info, msg.data, navigation_objects(self.objects, now.nanoseconds/1e9), self.radius)
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = SemanticMapBridge()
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
