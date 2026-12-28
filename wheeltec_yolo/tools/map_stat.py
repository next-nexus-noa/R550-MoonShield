#!/usr/bin/env python3
"""监控 SLAM 建图收敛情况。

用法:
    python3 map_stat.py          # 每收到一帧 /map 打印一次（约 5 秒一帧），Ctrl-C 停止

判据: 看「已知」列（自由+占据）。它连续 1~2 分钟不增长 = 建完了。
      不要看「未知%」——墙外全是未知，永远降不到 0。
"""

import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy


def main():
    rclpy.init()
    node = rclpy.create_node('map_stat')
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)
    got = {}
    node.create_subscription(OccupancyGrid, '/map', lambda m: got.update(m=m), qos)
    print('等待 /map ...（Ctrl-C 停止）')
    prev = None
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.5)
            if 'm' not in got:
                continue
            m = got.pop('m')
            d = m.data
            free = d.count(0)
            occ = sum(1 for v in d if v > 50)
            known = free + occ
            delta = '' if prev is None else '   (%+d)' % (known - prev)
            print('尺寸 %2dx%-2d   已知 %5d   未知 %5d   自由 %5d   占据 %4d%s'
                  % (m.info.width, m.info.height, known, d.count(-1), free, occ, delta))
            prev = known
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
