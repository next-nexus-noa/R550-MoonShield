#!/usr/bin/env python3
"""直接订阅 /map 并写出 .pgm + .yaml，不依赖 map_saver_cli。

为什么需要它：map_saver_cli 偶尔报 "Failed to spin map subscription"，
或者因 QoS / DDS 状态问题收不到锁存的地图。本工具用 TRANSIENT_LOCAL
显式订阅，并自己写 PGM，链路更短、更容易排查。

用法:
    python3 save_map.py bedroom                  # 存到 maps/bedroom.pgm/.yaml
    python3 save_map.py bedroom /path/to/maps    # 指定目录
    python3 save_map.py bedroom "" /other/topic  # 换话题（默认 /map）

注意: 运行前 SLAM 或 map_server 必须在发布 /map。
"""

import math
import os
import sys

import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

UNKNOWN_PIXEL = 205
FREE_PIXEL = 254
OCC_PIXEL = 0


def occ_to_pixel(v, occ_th=0.65, free_th=0.25):
    if v < 0:
        return UNKNOWN_PIXEL
    o = v / 100.0
    if o > occ_th:
        return OCC_PIXEL
    if o < free_th:
        return FREE_PIXEL
    t = (occ_th - o) / max(occ_th - free_th, 1e-6)
    return int(round(OCC_PIXEL + t * (FREE_PIXEL - OCC_PIXEL)))


def main():
    args = [a for a in sys.argv[1:]]
    name = args[0] if len(args) > 0 else 'map'
    out_dir = args[1] if len(args) > 1 and args[1] else \
        '/home/wheeltec/wheeltec_ros2/maps'
    topic = args[2] if len(args) > 2 else '/map'

    rclpy.init()
    node = rclpy.create_node('save_map_tool')
    qos = QoSProfile(
        depth=1,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,   # /map 是锁存的
        reliability=ReliabilityPolicy.RELIABLE,
    )
    got = {}
    node.create_subscription(OccupancyGrid, topic, lambda m: got.update(m=m), qos)

    print('等待 %s ...（最多 15 秒）' % topic)
    import time
    t0 = time.time()
    while rclpy.ok() and 'm' not in got and time.time() - t0 < 15.0:
        rclpy.spin_once(node, timeout_sec=0.2)

    if 'm' not in got:
        node.destroy_node()
        rclpy.shutdown()
        print('✗ 15 秒内没收到 %s' % topic)
        print('  检查: ros2 topic info %s    ros2 topic hz %s'
              % (topic, topic))
        print('  若 Publisher count=0，说明 SLAM/map_server 没在跑')
        print('  若 map_saver_cli 也失败，试: ros2 daemon stop; '
              'rm -f /dev/shm/fastrtps_*; ros2 daemon start')
        return 1

    m = got['m']
    info = m.info
    w, h, res = info.width, info.height, info.resolution
    ox = info.origin.position.x
    oy = info.origin.position.y
    data = list(m.data)

    free = data.count(0)
    occ = sum(1 for v in data if v > 65)
    unk = data.count(-1)
    print('收到地图 %d x %d @ %.3f m/pix' % (w, h, res))
    print('  自由 %d  占据 %d  未知 %d  共 %d' % (free, occ, unk, len(data)))
    print('  原点 (%.3f, %.3f)  frame=%s' % (ox, oy, m.header.frame_id))

    if w == 0 or h == 0:
        node.destroy_node()
        rclpy.shutdown()
        print('✗ 地图尺寸为 0，无法保存')
        return 1

    # PGM 需要「从上到下」的行序，而 OccupancyGrid 是「从下到上」
    rows = []
    for row in range(h - 1, -1, -1):
        base = row * w
        rows.append(bytes(occ_to_pixel(v) for v in data[base:base + w]))

    pgm_path = os.path.join(out_dir, name + '.pgm')
    yaml_path = os.path.join(out_dir, name + '.yaml')
    try:
        os.makedirs(out_dir, exist_ok=True)
        with open(pgm_path, 'wb') as fh:
            fh.write(b'P5\n%d %d\n255\n' % (w, h))
            fh.write(b''.join(rows))
        with open(yaml_path, 'w', encoding='utf-8') as fh:
            fh.write('image: %s.pgm\n' % name)
            fh.write('mode: trinary\n')
            fh.write('resolution: %.6f\n' % res)
            fh.write('origin: [%.6f, %.6f, 0.0]\n' % (ox, oy))
            fh.write('negate: 0\n')
            fh.write('occupied_thresh: 0.65\n')
            fh.write('free_thresh: 0.25\n')
    except OSError as exc:
        node.destroy_node()
        rclpy.shutdown()
        print('✗ 写文件失败: %s' % exc)
        return 1

    node.destroy_node()
    rclpy.shutdown()
    print('✓ 已保存:')
    for p in (yaml_path, pgm_path):
        print('   %8d B  %s' % (os.path.getsize(p), p))
    print()
    print('下一步（可选，存位姿图）:')
    print('  ros2 service call /slam_toolbox/serialize_map '
          'slam_toolbox/srv/SerializePoseGraph "{filename: \'%s\'}"'
          % os.path.join(out_dir, name))
    print()
    print('用这张图起导航:')
    print('  ros2 launch wheeltec_nav2 wheeltec_nav2.launch.py map:=%s'
          % yaml_path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
