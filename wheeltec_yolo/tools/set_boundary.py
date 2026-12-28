#!/usr/bin/env python3
"""发 RRT 探索边界（5 个点：矩形对角 + 起点）。

用法:
    python3 set_boundary.py 5 4      # 场地 5m x 4m，以车为中心
    python3 set_boundary.py          # 默认 5 x 4

矩形以车的起步位置为中心。刚起 SLAM 时车在 map (0,0)，
所以车最好停在场地中间，否则边界一半伸到墙外。

global_rrt.cpp 的规则（:109-115）：
  points[0] 与 points[2] 是对角，矩形中心取两者中点
  points[4] 必须发车的位置，它是随机树的根

前提: /map 已经在发布，否则 global_rrt 收不到点会一直 Waiting for the map。
"""

import sys
import time

import rclpy
from geometry_msgs.msg import PointStamped


def main():
    w = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    h = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0

    rclpy.init()
    node = rclpy.create_node('set_boundary')
    pub = node.create_publisher(PointStamped, 'clicked_point', 10)
    time.sleep(1.0)

    pts = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2),
           (-w / 2, h / 2), (0.0, 0.0)]
    for x, y in pts:
        msg = PointStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.point.x, msg.point.y = x, y
        pub.publish(msg)
        print('pub  %7.2f  %7.2f' % (x, y))
        time.sleep(0.3)

    print('已发 5 个点，边界 %.1f x %.1f m（以车为中心）' % (w, h))
    print('检查: ros2 topic hz /detected_frontiers')
    time.sleep(0.5)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
