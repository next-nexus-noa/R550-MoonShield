#!/usr/bin/env python3
"""发一个假的异物位置，测试 patrol_planner 的「发现异物 -> 开过去 -> 停车识别」。

用法:
    python3 fake_anomaly.py 1.0 0.5      # 报告 map(1.0, 0.5) 有异物
    python3 fake_anomaly.py 1.0 0.5 5    # 连发 5 次后退出

预期（patrol_planner 在跑）：
    收到异物 map(1.00, 0.50)，准备过去查看
    前往观察点 (x, y)，看向异物 (1.00, 0.50)，距离 0.80m
    到达观察点，停车识别 8s
    识别窗口结束，恢复巡视
"""
import sys

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node


class FakeAnomaly(Node):

    def __init__(self, x, y, times):
        super().__init__('fake_anomaly')
        self.pub = self.create_publisher(PoseStamped, '/anomaly_pose', 10)
        self.x, self.y = x, y
        self.left = times
        self.create_timer(0.5, self._tick)
        self.get_logger().info('报告异物 map(%.2f, %.2f)，共 %d 次'
                               % (x, y, times))

    def _tick(self):
        if self.left <= 0:
            self.get_logger().info('发送完毕')
            raise SystemExit
        msg = PoseStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x = self.x
        msg.pose.position.y = self.y
        msg.pose.position.z = 0.0
        msg.pose.orientation.w = 1.0
        self.pub.publish(msg)
        self.left -= 1


def main():
    x = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    y = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    rclpy.init()
    node = FakeAnomaly(x, y, n)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, Exception):
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass


if __name__ == '__main__':
    main()
