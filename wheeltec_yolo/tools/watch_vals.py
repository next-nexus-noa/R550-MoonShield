#!/usr/bin/env python3
"""实时打印 cmd_vel 与 odom 速度，用于校准卡死判据。

用法:
    python3 watch_vals.py

在车被挡住的时候跑，观察两列的实际数值：
    cmd_vx   导航下发的命令速度
    odom_vx  里程计报告的实际速度

判据是 |cmd_vx| > cmd_thresh 且 |odom_vx| < odom_thresh 持续 1.5s。
若卡死时 odom_vx 仍然很大，说明轮子在打滑，无法用速度判据。
"""

import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

CMD = [0.0, 0.0]
ODOM = [0.0, 0.0]
STAT = {'cmd_n': 0, 'odom_n': 0}


def main():
    rclpy.init()
    node = rclpy.create_node('watch_vals')

    def cmd_cb(m):
        CMD[0] = m.linear.x
        CMD[1] = m.angular.z
        STAT['cmd_n'] += 1

    def odom_cb(m):
        ODOM[0] = m.twist.twist.linear.x
        ODOM[1] = m.twist.twist.angular.z
        STAT['odom_n'] += 1

    node.create_subscription(Twist, '/cmd_vel', cmd_cb, 10)
    node.create_subscription(Odometry, '/odom_combined', odom_cb, 10)

    print('打印 10Hz，Ctrl-C 停止')
    print('%8s %8s %9s %9s %7s %7s' %
          ('cmd_vx', 'cmd_wz', 'odom_vx', 'odom_wz', 'cmd_n', 'odom_n'))
    last = time.time()
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.05)
        now = time.time()
        if now - last < 0.1:
            continue
        last = now
        print('%8.3f %8.3f %9.3f %9.3f %7d %7d'
              % (CMD[0], CMD[1], ODOM[0], ODOM[1],
                 STAT['cmd_n'], STAT['odom_n']))
        STAT['cmd_n'] = 0
        STAT['odom_n'] = 0

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
