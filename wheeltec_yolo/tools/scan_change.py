#!/usr/bin/env python3
"""逐束比对静态地图，找出环境中新增的物体。

原理: 对每一束激光，沿其方向在静态地图上做射线投射，得到「墙应该有多远」d_exp。
      若实测距离 d_act 明显小于 d_exp，说明这一束被地图里没有的东西挡住了。

用法:
    python3 scan_change.py                 # 默认 margin 0.25, dz 0.20
    python3 scan_change.py 0.25 0.20       # 同上
    python3 scan_change.py 0.20 0.15       # 更敏感（新场地噪声低时用）

参数:
    margin  实测比地图近多少米才算被挡住（默认 0.25）
    dz      簇质心距静态地图障碍的最小距离（默认 0.20），用于滤墙边噪声

前提: nav2 已启动、AMCL 定位正常（map->laser TF 可查）、/map 仍可读到。

输出中 ✓ 表示通过 dz 过滤，视为候选新物体。
"""

import math
import sys
import time

import numpy as np
import rclpy
import tf2_ros
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan

MARGIN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
DZ_MIN = float(sys.argv[2]) if len(sys.argv) > 2 else 0.20
GAP = 0.25            # 相邻束距离差超过此值即分段（腿缝穿透会断开）
MERGE_D = 0.20        # 世界坐标相距小于此值的分段合并为一个物体
MIN_FRAG = 2          # 每段最少束数
MIN_TOTAL = 2         # 合并后最少束数
RMIN, RMAX = 0.30, 4.0
NFRAMES = 6


def raycast(md, mw, mh, mox, moy, mres, x0, y0, th, maxr):
    step = mres * 0.4
    c, s = math.cos(th), math.sin(th)
    for k in range(1, int(maxr / step) + 1):
        d = k * step
        cx = int((x0 + d * c - mox) / mres)
        cy = int((y0 + d * s - moy) / mres)
        if not (0 <= cx < mw and 0 <= cy < mh):
            return d
        if md[cy * mw + cx] >= 50:
            return d
    return maxr


def main():
    rclpy.init()
    node = rclpy.create_node('scan_change')
    buf = tf2_ros.Buffer(rclpy.duration.Duration(seconds=30))
    tf2_ros.TransformListener(buf, node)
    map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
    maps, scans = [], []
    node.create_subscription(OccupancyGrid, '/map', lambda m: maps.append(m), map_qos)
    node.create_subscription(LaserScan, '/scan', lambda m: scans.append(m), 10)

    t0 = time.time()
    while (not maps or len(scans) < NFRAMES + 2) and time.time() - t0 < 20:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not maps or not scans:
        print('✗ 数据不足: map %d 帧, scan %d 帧' % (len(maps), len(scans)))
        print('  检查 /map 是否在发（nav2 + AMCL 是否启动）')
        return

    frame = scans[-1].header.frame_id
    t1 = time.time()
    while time.time() - t1 < 2.5:          # 补 spin 填充 TF 缓冲
        rclpy.spin_once(node, timeout_sec=0.1)

    mi = maps[-1].info
    md = np.array(maps[-1].data, dtype=np.int16)
    mw, mh, mres = mi.width, mi.height, mi.resolution
    mox, moy = mi.origin.position.x, mi.origin.position.y
    occ = np.where(md >= 50)[0]
    oxs = mox + (occ % mw) * mres
    oys = moy + (occ // mw) * mres

    frames = []
    for sc in scans[-(NFRAMES + 1):]:
        try:
            tf = buf.lookup_transform('map', frame, rclpy.time.Time(),
                                      rclpy.duration.Duration(seconds=0.2))
        except Exception as exc:
            print('  TF 失败: %s' % str(exc).split('\n')[0][:90])
            continue
        ox, oy = tf.transform.translation.x, tf.transform.translation.y
        q = tf.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                         1 - 2 * (q.y * q.y + q.z * q.z))
        viol = np.zeros(len(sc.ranges), dtype=bool)
        for i, r in enumerate(sc.ranges):
            if not (sc.range_min < r < sc.range_max):
                continue
            if not (RMIN < r < RMAX):
                continue
            th = yaw + sc.angle_min + i * sc.angle_increment
            d_exp = raycast(md, mw, mh, mox, moy, mres, ox, oy, th, r + 1.5)
            if d_exp - r > MARGIN:
                viol[i] = True
        frames.append((viol, sc, ox, oy, yaw))

    n = len(frames)
    if n < 2:
        print('✗ 只拿到 %d 帧 TF，检查 map->%s 是否在发布' % (n, frame))
        return

    need = max(2, n - 1)
    mask = np.sum([f[0] for f in frames], axis=0) >= need
    _, sc, ox, oy, yaw = frames[-1]

    idx = np.where(mask)[0]
    groups = []
    if len(idx):
        cur = [idx[0]]
        for i in idx[1:]:
            if i - cur[-1] <= 2:
                cur.append(i)
            else:
                groups.append(cur)
                cur = [i]
        groups.append(cur)

    frags = []
    for g in groups:
        cur = []
        for i in g:
            if not cur:
                cur = [i]
                continue
            if abs(sc.ranges[i] - sc.ranges[cur[-1]]) <= GAP:
                cur.append(i)
            else:
                frags.append(cur)
                cur = [i]
        if cur:
            frags.append(cur)

    def info(fr):
        rs = [sc.ranges[i] for i in fr if sc.range_min < sc.ranges[i] < sc.range_max]
        if not rs:
            return None
        rm = float(np.median(rs))
        th = yaw + sc.angle_min + fr[len(fr) // 2] * sc.angle_increment
        return (rm, ox + rm * math.cos(th), oy + rm * math.sin(th),
                math.degrees(sc.angle_min + fr[0] * sc.angle_increment),
                math.degrees(sc.angle_min + fr[-1] * sc.angle_increment))

    items = []
    for fr in frags:
        if len(fr) < MIN_FRAG:
            continue
        nm = info(fr)
        if nm:
            items.append({'beams': fr, 'r': nm[0], 'x': nm[1], 'y': nm[2],
                          'a0': nm[3], 'a1': nm[4], 'n': len(fr)})

    merged = True
    while merged:
        merged = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                if math.hypot(a['x'] - b['x'], a['y'] - b['y']) <= MERGE_D:
                    fr = sorted(a['beams'] + b['beams'])
                    nm = info(fr)
                    if nm:
                        items[i] = {'beams': fr, 'r': nm[0], 'x': nm[1], 'y': nm[2],
                                    'a0': min(a['a0'], b['a0']),
                                    'a1': max(a['a1'], b['a1']),
                                    'n': a['n'] + b['n']}
                    items.pop(j)
                    merged = True
                    break
            if merged:
                break

    print('scan %d束  用%d帧/阈值%d  余量%.2fm  dz下限%.2fm  段%d→合并后%d'
          % (len(sc.ranges), n, need, MARGIN, DZ_MIN, len(frags), len(items)))
    print('\n簇列表:')
    found = 0
    for it in sorted(items, key=lambda z: -z['n']):
        if it['n'] < MIN_TOTAL:
            continue
        dz = float(np.min(np.hypot(oxs - it['x'], oys - it['y']))) if len(occ) else 9.9
        ok = dz >= DZ_MIN
        found += ok
        print('  %s %2d束 %8.2f°~%8.2f°  距离%.2fm  map(%6.2f,%6.2f)  距车%.2fm  dz%.2fm'
              % ('✓' if ok else '✗', it['n'], it['a0'], it['a1'], it['r'],
                 it['x'], it['y'],
                 math.hypot(it['x'] - ox, it['y'] - oy), dz))
    print('\n>>> 有效新物体簇 %d 个' % found)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
