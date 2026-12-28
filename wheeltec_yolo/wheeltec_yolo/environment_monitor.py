#!/usr/bin/env python3
"""环境异物监控：雷达逐束比对静态地图，发现"地图里没有的东西"。

做什么
------
对每一束激光，沿其方向在冻结地图上做射线投射得到 d_exp（墙应该多远）；
若实测 d_act 明显小于 d_exp，说明这一束被地图里没有的物体挡住了。
多帧确认 + 世界坐标合并后，把物体位置发出去，供飞行/巡航节点前往拍照识别。

与 scan_change.py 的关系
------------------------
算法同源（scan_change.py 是命令行版，调试用）。本节点是常驻版：
滑动窗口多帧确认、已报物体去重、持续发布 Marker 供 Foxglove 观察。

话题
----
    订阅  /map        (TRANSIENT_LOCAL)  冻结地图
    订阅  /scan                          激光
    发布  /anomaly_pose    geometry_msgs/PoseStamped  新物体位置（map 系）
    发布  /anomaly_markers visualization_msgs/MarkerArray

用法
----
    ros2 run wheeltec_yolo environment_monitor
    # 调灵敏度
    ros2 run wheeltec_yolo environment_monitor --ros-args \\
        -p margin:=0.20 -p dz_min:=0.15

前提：nav2 已在跑，map->laser TF 正常，/map 仍是冻结地图。
"""

import collections
import math
import json

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import String
from wheeltec_yolo.semantic_registry import SemanticAlarmFilter


def as_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(v)


class EnvironmentMonitor(Node):

    def __init__(self):
        super().__init__('environment_monitor')

        g = self.get_parameter
        self.declare_parameter('margin', 0.25)      # m，实测比地图近多少才算被挡
        self.declare_parameter('dz_min', 0.20)      # m，质心距地图障碍的最小距离
        self.declare_parameter('gap', 0.25)         # m，相邻束距离差大于此值即断开
        self.declare_parameter('merge_d', 0.20)     # m，世界坐标合并半径
        self.declare_parameter('min_frag', 2)       # 每段最少束数
        self.declare_parameter('min_beams', 2)      # 合并后最少束数
        self.declare_parameter('rmin', 0.30)        # m，忽略太近的束（车体自身）
        self.declare_parameter('rmax', 4.00)        # m，忽略太远的束（雷达噪声）
        self.declare_parameter('confirm_frames', 4)  # 需连续多少帧都看到才算真
        self.declare_parameter('analyse_period', 1.0)  # s，多久分析一次
        self.declare_parameter('track_radius', 0.35)   # m，同位置视为同一物体
        self.declare_parameter('report_cooldown', 20.0)  # s，同一物体重复上报间隔
        self.declare_parameter('publish_markers', True)
        self.declare_parameter('dry_run', False)    # True=只打印不上报
        self.declare_parameter('scan_max_age', 1.0)
        self.declare_parameter('window_max_translation', 0.05)
        self.declare_parameter('window_max_rotation_deg', 5.0)
        self.declare_parameter('semantic_match_radius', 0.30)
        self.declare_parameter('semantic_ttl', 180.0)
        self.semantic_filter = SemanticAlarmFilter(
            radius=float(g('semantic_match_radius').value),
            ttl=float(g('semantic_ttl').value))
        self.semantic_log_times = {}
        self.removed_ids = set()

        self.margin = float(g('margin').value)
        self.dz_min = float(g('dz_min').value)
        self.gap = float(g('gap').value)
        self.merge_d = float(g('merge_d').value)
        self.min_frag = int(g('min_frag').value)
        self.min_beams = int(g('min_beams').value)
        self.rmin = float(g('rmin').value)
        self.rmax = float(g('rmax').value)
        self.confirm_frames = int(g('confirm_frames').value)
        self.analyse_period = float(g('analyse_period').value)
        self.track_radius = float(g('track_radius').value)
        self.report_cooldown = float(g('report_cooldown').value)
        self.publish_markers = as_bool(g('publish_markers').value)
        self.dry_run = as_bool(g('dry_run').value)
        self.scan_max_age = float(g('scan_max_age').value)
        self.window_max_translation = float(g('window_max_translation').value)
        self.window_max_rotation = math.radians(float(g('window_max_rotation_deg').value))
        if not all(math.isfinite(v) and v > 0 for v in (
                self.scan_max_age, self.window_max_translation, self.window_max_rotation)):
            raise ValueError('雷达时效与确认窗口运动阈值须为正数')
        self.last_timing_warning = -math.inf

        self.map_msg = None
        self.scans = collections.deque(maxlen=max(32, self.confirm_frames * 4))
        self.tracked = []          # [{'x','y','t','n'}] 已上报过的物体
        self.last_analyse = 0.0

        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self._map_cb, map_qos)
        self.create_subscription(String, '/semantic_objects', self._semantic_cb, map_qos)
        self.create_subscription(String, '/object_events', self._object_event_cb, 10)
        self.semantic_observation_pub = self.create_publisher(String, '/semantic_observation', 10)
        self.create_subscription(LaserScan, '/scan', self._scan_cb, qos_profile_sensor_data)
        self.anomaly_pub = self.create_publisher(PoseStamped, '/anomaly_pose', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/anomaly_markers', 1)

        self.buf = tf2_ros.Buffer(rclpy.duration.Duration(seconds=30))
        tf2_ros.TransformListener(self.buf, self)

        self.create_timer(0.2, self._tick)
        self.get_logger().info(
            '异物监控就绪 | 余量%.2fm dz下限%.2fm %d帧确认 | %s'
            % (self.margin, self.dz_min, self.confirm_frames,
               '仅打印' if self.dry_run else '发现即上报'))

    # ------------------------------------------------------------ 回调
    def _map_cb(self, msg):
        self.map_msg = msg

    def _semantic_cb(self, msg):
        try:
            payload = json.loads(msg.data)
            self.semantic_filter.update(payload, self._now())
            for obj in payload.get('objects', []):
                if obj.get('state') == 'removed' and obj['id'] not in self.removed_ids:
                    self.removed_ids.add(obj['id'])
                    self.tracked = [t for t in self.tracked if math.hypot(
                        t['x']-obj['x'], t['y']-obj['y']) > self.track_radius]
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            self.semantic_filter.objects = []  # malformed data must not suppress alarms
            self.get_logger().warn('忽略无效语义快照：%s' % exc)

    def _scan_cb(self, msg):
        self.scans.append(msg)

    def _object_event_cb(self, msg):
        # Removed objects are absent from the live snapshot. Drop the alarm
        # cooldown at their former location so a NEW arrival can be reported.
        try:
            event = json.loads(msg.data)
            if event.get('event') != 'removed':
                return
            x, y = float(event['x']), float(event['y'])
            if not math.isfinite(x) or not math.isfinite(y):
                return
            self.tracked = [t for t in self.tracked if math.hypot(t['x']-x, t['y']-y) > self.track_radius]
        except (ValueError, TypeError, KeyError):
            return

    # ------------------------------------------------------------ 主循环
    def _tick(self):
        now = self._now()
        if now - self.last_analyse < self.analyse_period:
            return
        if self.map_msg is None or len(self.scans) < self.confirm_frames + 1:
            return
        try:
            if self._analyse() is not False:
                self.last_analyse = now
        except Exception as exc:
            self.get_logger().warn('分析失败: %s' % exc)

    def _now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def _timing_warning(self, reason):
        now = self._now()
        if now-self.last_timing_warning >= 10.0:
            self.last_timing_warning = now
            self.get_logger().warn(reason)

    @staticmethod
    def _raycast(md, mw, mh, mox, moy, mres, x0, y0, th, maxr):
        step = mres * 0.4
        c, s = math.cos(th), math.sin(th)
        for k in range(1, int(maxr / step) + 1):
            d = k * step
            cx = math.floor((x0 + d * c - mox) / mres)
            cy = math.floor((y0 + d * s - moy) / mres)
            if not (0 <= cx < mw and 0 <= cy < mh):
                return d
            if md[cy * mw + cx] < 0 or md[cy * mw + cx] >= 50:
                return d
        return maxr

    def _analyse(self):
        m = self.map_msg
        mi = m.info
        md = np.array(m.data, dtype=np.int16)
        mw, mh, mres = mi.width, mi.height, mi.resolution
        mox, moy = mi.origin.position.x, mi.origin.position.y
        occ = np.where(md >= 50)[0]
        oxs = mox + (occ % mw) * mres
        oys = moy + (occ // mw) * mres

        frames = []
        stamps = set()
        window_now = self._now()
        # New scans may precede their odometry TF. Keep them queued and choose
        # the newest complete historical window, rather than only the last N.
        for sc in reversed(list(self.scans)):
            stamp = sc.header.stamp.sec + sc.header.stamp.nanosec / 1e9
            if stamp in stamps or not 0 < stamp <= window_now or window_now-stamp > self.scan_max_age:
                continue
            stamps.add(stamp)
            try:
                tf = self.buf.lookup_transform(
                    'map', sc.header.frame_id, rclpy.time.Time.from_msg(sc.header.stamp),
                    rclpy.duration.Duration(seconds=0.0))
            except Exception:
                continue
            ox = tf.transform.translation.x
            oy = tf.transform.translation.y
            q = tf.transform.rotation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                             1 - 2 * (q.y * q.y + q.z * q.z))
            frames.append((None, sc, ox, oy, yaw))
            if len(frames) >= self.confirm_frames + 1:
                break
        frames.reverse()

        n = len(frames)
        if n < max(2, self.confirm_frames):
            self._timing_warning('有效历史TF/新鲜雷达帧不足，暂不上报异物')
            return False  # retry on the next timer tick while queued TF catches up
        # Beam-index voting is meaningful only over a nearly stationary window.
        # Otherwise different frames vote on different world positions.
        ref = frames[-1]
        for _, scan, x, y, heading in frames:
            if (len(scan.ranges) != len(ref[1].ranges)
                    or scan.header.frame_id != ref[1].header.frame_id
                    or scan.angle_min != ref[1].angle_min
                    or scan.angle_increment != ref[1].angle_increment
                    or math.hypot(x-ref[2], y-ref[3]) > self.window_max_translation
                    or abs(math.atan2(math.sin(heading-ref[4]), math.cos(heading-ref[4]))) > self.window_max_rotation):
                self._timing_warning('确认窗口内位置/朝向变化过大，等待稳定后确认异物')
                return
        analysed = []
        for _, sc, ox, oy, yaw in frames:
            viol = np.zeros(len(sc.ranges), dtype=bool)
            for i, r in enumerate(sc.ranges):
                if not (sc.range_min < r < sc.range_max and self.rmin < r < self.rmax):
                    continue
                th = yaw + sc.angle_min + i * sc.angle_increment
                d_exp = self._raycast(md, mw, mh, mox, moy, mres, ox, oy, th, r + 1.5)
                if d_exp-r > self.margin:
                    viol[i] = True
            analysed.append((viol, sc, ox, oy, yaw))
        frames = analysed
        need = max(2, self.confirm_frames)
        mask = np.sum([f[0] for f in frames], axis=0) >= need
        _, sc, ox, oy, yaw = frames[-1]

        idx = np.where(mask)[0]
        if len(idx) == 0:
            self._publish_markers([], ox, oy)
            return

        groups, cur = [], [idx[0]]
        for i in idx[1:]:
            if i - cur[-1] <= 2:
                cur.append(i)
            else:
                groups.append(cur)
                cur = [i]
        groups.append(cur)

        frags = []
        for gp in groups:
            seg = [gp[0]]
            for i in gp[1:]:
                if abs(sc.ranges[i] - sc.ranges[seg[-1]]) <= self.gap:
                    seg.append(i)
                else:
                    frags.append(seg)
                    seg = [i]
            if seg:
                frags.append(seg)

        def seg_info(fr):
            rs = [sc.ranges[i] for i in fr
                  if sc.range_min < sc.ranges[i] < sc.range_max]
            if not rs:
                return None
            rm = float(np.median(rs))
            th = yaw + sc.angle_min + fr[len(fr) // 2] * sc.angle_increment
            return (rm, ox + rm * math.cos(th), oy + rm * math.sin(th))

        items = []
        for fr in frags:
            if len(fr) < self.min_frag:
                continue
            nm = seg_info(fr)
            if nm:
                items.append({'beams': fr, 'r': nm[0], 'x': nm[1], 'y': nm[2],
                              'n': len(fr)})

        merged = True
        while merged:
            merged = False
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    a, b = items[i], items[j]
                    if math.hypot(a['x'] - b['x'], a['y'] - b['y']) <= self.merge_d:
                        nm = seg_info(sorted(a['beams'] + b['beams']))
                        if nm:
                            items[i] = {'beams': sorted(a['beams'] + b['beams']),
                                        'r': nm[0], 'x': nm[1], 'y': nm[2],
                                        'n': a['n'] + b['n']}
                        items.pop(j)
                        merged = True
                        break
                if merged:
                    break

        found = []
        for it in items:
            if it['n'] < self.min_beams:
                continue
            dz = (float(np.min(np.hypot(oxs - it['x'], oys - it['y'])))
                  if len(occ) else 9.9)
            if dz < self.dz_min:
                continue                      # 贴着墙的，是定位抖动不是新物体
            found.append(dict(x=it['x'], y=it['y'], r=it['r'], n=it['n'],
                              dz=dz,
                              dist=math.hypot(it['x'] - ox, it['y'] - oy)))

        self._publish_markers([f for f in found if self.semantic_filter.match(
            f['x'], f['y'], self._now()) is None], ox, oy)
        self._report(found)

    def _report(self, found):
        now = self._now()
        for f in found:
            known = self.semantic_filter.match(f['x'], f['y'], now)
            if known is not None:
                if now-self.semantic_log_times.get(known['id'], -math.inf) >= 30.0:
                    self.get_logger().info('已确认对象 #%d (%s)，仍在原位置附近，不重复上报异物'
                                           % (known['id'], known['label']))
                    self.semantic_log_times[known['id']] = now
                if not self.dry_run:
                    self.semantic_observation_pub.publish(String(data=json.dumps(dict(
                        object_id=known['id'], stamp=now, frame_id='map',
                        x=f['x'], y=f['y']))))
                continue
            hit = None
            for tr in self.tracked:
                if math.hypot(f['x'] - tr['x'], f['y'] - tr['y']) <= self.track_radius:
                    hit = tr
                    break
            if hit is None:
                self.tracked.append(dict(x=f['x'], y=f['y'], t=now))
                fresh = True
            else:
                hit['x'] = f['x']
                hit['y'] = f['y']
                fresh = now - hit['t'] > self.report_cooldown
                if fresh:
                    hit['t'] = now
            tag = '新' if fresh else '已知'
            self.get_logger().info(
                '异物(%s) map(%6.2f,%6.2f) %d束 距离%.2fm 距车%.2fm dz%.2fm'
                % (tag, f['x'], f['y'], f['n'], f['r'], f['dist'], f['dz']))
            if fresh and not self.dry_run:
                self._publish_pose(f['x'], f['y'])

    def _publish_pose(self, x, y):
        msg = PoseStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.position.z = 0.0
        msg.pose.orientation.w = 1.0
        self.anomaly_pub.publish(msg)

    def _publish_markers(self, found, ox, oy):
        if not self.publish_markers:
            return
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)

        mk = Marker()
        mk.header.frame_id = 'map'
        mk.header.stamp = self.get_clock().now().to_msg()
        mk.ns = 'anomaly'
        mk.id = 0
        mk.type = Marker.SPHERE_LIST
        mk.action = Marker.ADD
        mk.scale.x = mk.scale.y = mk.scale.z = 0.16
        mk.color.r, mk.color.g, mk.color.b, mk.color.a = 1.0, 0.45, 0.0, 0.85
        mk.pose.orientation.w = 1.0
        for f in found:
            pt = Point()
            pt.x, pt.y, pt.z = f['x'], f['y'], 0.10
            mk.points.append(pt)
        arr.markers.append(mk)
        self.marker_pub.publish(arr)


def main():
    rclpy.init()
    node = EnvironmentMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass


if __name__ == '__main__':
    main()
