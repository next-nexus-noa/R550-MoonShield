#!/usr/bin/env python3
"""持续发布假危险点，用于测试 patrol_planner 的危险点接入（不用真卡一次车）。

用法:
    # 在 (1.0, 0.5) 发一个点
    python3 fake_hazard.py 1.0 0.5

    # 在 (0.5, 0.0) 发一个半径 0.2m 的假簇（模拟 watchdog 一次卡死打的几十个点）
    python3 fake_hazard.py 0.5 0.0 0.2

    # 发 60 秒后自动退出（默认一直发）
    python3 fake_hazard.py 0.5 0.0 0.2 60

配合 patrol_planner 的 dry_run 使用：先起 fake_hazard，再跑
    ros2 run wheeltec_yolo patrol_planner --ros-args -p dry_run:=true
规划日志里应出现「危险点 N 个聚成 M 簇 -> 可通行区 X -> Y 格」。
"""
import math
import sys

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header


class FakeHazard(Node):

    def __init__(self, x, y, rad, seconds):
        super().__init__('fake_hazard')
        self.pub = self.create_publisher(PointCloud2, '/hazard_cloud', 2)
        self.pts = self._make(x, y, rad)
        self.t0 = self.get_clock().now().nanoseconds / 1e9
        self.seconds = seconds
        self.create_timer(0.5, self._tick)
        self.get_logger().info(
            '持续发布 %d 个危险点 @ (%.2f, %.2f)，半径 %.2fm%s'
            % (len(self.pts), x, y, rad,
               '' if seconds <= 0 else '，%.0fs 后退出' % seconds))

    @staticmethod
    def _make(x, y, rad):
        if rad <= 0:
            return [(x, y, 0.05)]
        out = [(x, y, 0.05)]
        for i in range(8):
            a = 2.0 * math.pi * i / 8.0
            out.append((x + rad * math.cos(a), y + rad * math.sin(a), 0.05))
        return out

    def _tick(self):
        h = Header()
        h.stamp = self.get_clock().now().to_msg()
        h.frame_id = 'map'
        self.pub.publish(point_cloud2.create_cloud_xyz32(h, self.pts))
        if self.seconds > 0:
            now = self.get_clock().now().nanoseconds / 1e9
            if now - self.t0 > self.seconds:
                self.get_logger().info('时间到，退出')
                rclpy.shutdown()


def main():
    x = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    y = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    rad = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    sec = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    rclpy.init()
    node = FakeHazard(x, y, rad, sec)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass


if __name__ == '__main__':
    main()
