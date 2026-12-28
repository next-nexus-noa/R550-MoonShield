#!/usr/bin/env python3
"""卡死检测 + 脱困 + 危险区标记。

原理
----
Nav2 会把 cmd_vel 发给底盘。判据用「位移」而不是瞬时速度，并且是**滑动窗**：

    始终回看最近 stuck_window 秒
      期望位移 = Σ(|cmd_vx| × dt)
      实走odom = Σ(odom 位姿位移增量)
      实走map  = Σ(map->base 位姿位移增量)

    判据一（堵转）：实走odom < max(min_travel, travel_ratio × 期望)
    判据二（打滑）：实走odom > slip_min_odom 且 实走map < slip_map_ratio × 实走odom

为什么用滑动窗而不是累加窗口：REEDS_SHEPP 规划器每隔约 1 秒就换一次方向，
累加窗口会被换向/短暂 cmd=0 反复清零，永远攒不满阈值。

为什么需要判据二：车顶住墙时轮子可能打滑（编码器转、车不走），也可能是
被抬起/悬空。此时 odom 正常增长，只有 map 位移才反映真实移动。

这个判据不依赖任何传感器"看到"障碍，只看动机与结果是否一致。

脱困流程
--------
1. 取消 navigate_to_pose 的所有目标（否则 Nav2 20Hz 的 cmd_vel 会盖掉我们）
2. 等 Nav2 停止发指令（或超时）
3. 倒车 escape_distance，边倒边看里程计
4. 发零速
5. 把车头前方扇区标记为危险区，发布 /hazard_cloud

标记
----
/hazard_cloud 是 PointCloud2（map 系），按 hazard_rate 持续重发。
把它加进 Nav2 的 obstacle_layer 作为一路 observation source，
规划器就会自动绕开；不需要改地图文件、不需要重启。

用法
----
    # 只观察不干预（第一次测试建议）
    ros2 run wheeltec_yolo stuck_watchdog --ros-args -p escape_enabled:=false

    # 完整功能
    ros2 run wheeltec_yolo stuck_watchdog

    # 看事件
    ros2 topic echo /stuck_events
"""

import json
import math
import os
import struct
import time
from collections import deque

import rclpy
import tf2_ros
from action_msgs.msg import GoalStatus, GoalStatusArray
from action_msgs.srv import CancelGoal
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import String

# GoalStatus 里表示「这个目标还活着」的状态
ALIVE = (GoalStatus.STATUS_ACCEPTED,
         GoalStatus.STATUS_EXECUTING,
         GoalStatus.STATUS_CANCELING)


def as_bool(value):
    """ROS2 参数从 YAML 传进来时可能是字符串，bool('false') == True，必须显式判断。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(value)


class StuckWatchdog(Node):

    def __init__(self):
        super().__init__('stuck_watchdog')

        # ---------------- 话题 ----------------
        self.declare_parameter('cmd_topic', '/cmd_vel')
        self.declare_parameter('odom_topic', '/odom_combined')
        self.declare_parameter('status_topic', '/navigate_to_pose/_action/status')
        self.declare_parameter('cancel_service', '/navigate_to_pose/_action/cancel_goal')
        self.declare_parameter('hazard_topic', '/hazard_cloud')
        self.declare_parameter('event_topic', '/stuck_events')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('cloud_frame', 'map')

        # ---------------- 检测 ----------------
        self.declare_parameter('cmd_thresh', 0.05)      # m/s，命令速度门限
        self.declare_parameter('stuck_window', 1.5)     # s，观察窗口
        self.declare_parameter('min_travel', 0.05)      # m，窗口内最少实际位移
        self.declare_parameter('travel_ratio', 0.35)    # 实际位移 / 期望位移 低于此值算卡死
        self.declare_parameter('active_ratio', 0.60)    # 窗口内有效命令时间占比下限
        self.declare_parameter('min_expected', 0.20)    # m，短窗期望位移下限（太小说明在爬行，不判）
        # 长窗绝对进度判据：低速被卡时 Nav2 会主动减速，短窗判不出来
        self.declare_parameter('progress_window', 5.0)  # s，长窗长度（0=禁用）
        self.declare_parameter('min_progress', 0.20)    # m，长窗内最少总位移
        self.declare_parameter('min_speed_ok', 0.03)    # m/s，最近0.5s均值高于此值视为在动
        self.declare_parameter('idle_timeout', 12.0)    # s，nav 有目标却无命令无位移多久报警（0=禁用）
        self.declare_parameter('require_nav_active', False)  # 只在 Nav2 有目标时检测
        # 打滑判据：odom 位移大但 map 位移小
        self.declare_parameter('slip_check', True)
        self.declare_parameter('slip_min_odom', 0.15)   # m，odom 至少要动这么多才判打滑
        self.declare_parameter('slip_map_ratio', 0.40)  # map位移/odom位移 低于此值算打滑

        # ---------------- 脱困 ----------------
        self.declare_parameter('escape_enabled', True)
        self.declare_parameter('escape_speed', 0.12)    # m/s，幅值（方向自动取相反）
        self.declare_parameter('escape_distance', 0.35)  # m
        self.declare_parameter('escape_timeout', 6.0)   # s
        self.declare_parameter('cancel_wait', 1.2)      # s，等 Nav2 停发 cmd_vel
        self.declare_parameter('cooldown', 4.0)         # s，触发后的冷却

        # ---------------- 标记 ----------------
        self.declare_parameter('mark_enabled', True)
        # 起点要越过「足迹前缘 0.209m + 膨胀 0.12m」，否则标记会压在车身自身上，
        # 规划器可能直接判定原地碰撞。0.35 是安全下限。
        self.declare_parameter('mark_min', 0.35)        # m，从车身算起
        self.declare_parameter('mark_max', 0.85)        # m
        self.declare_parameter('mark_half_angle_deg', 25.0)
        self.declare_parameter('mark_step', 0.05)       # m，打点间距
        self.declare_parameter('mark_dedup', 0.08)      # m，小于此间距的点合并
        self.declare_parameter('mark_z', 0.05)          # m，点的高度
        self.declare_parameter('mark_ttl', 300.0)       # s，危险区保留时长
        self.declare_parameter('hazard_rate', 2.0)      # Hz

        # ---------------- 其它 ----------------
        self.declare_parameter('journal_file',
                               '/home/wheeltec/wheeltec_ros2/maps/hazards.json')
        self.declare_parameter('event_file',
                               '/home/wheeltec/wheeltec_ros2/maps/stuck_events.log')
        self.declare_parameter('dry_run', False)        # True 时一切照旧但不发 cmd_vel
        self.declare_parameter('debug_log', False)      # True 时 2Hz 打印判据中间量

        g = self.get_parameter
        self.cmd_topic = g('cmd_topic').value
        self.odom_topic = g('odom_topic').value
        self.base_frame = g('base_frame').value
        self.cloud_frame = g('cloud_frame').value
        self.cmd_thresh = float(g('cmd_thresh').value)
        self.stuck_window = float(g('stuck_window').value)
        self.min_travel = float(g('min_travel').value)
        self.travel_ratio = float(g('travel_ratio').value)
        self.active_ratio = float(g('active_ratio').value)
        self.min_expected = float(g('min_expected').value)
        self.progress_window = float(g('progress_window').value)
        self.min_progress = float(g('min_progress').value)
        self.min_speed_ok = float(g('min_speed_ok').value)
        self.idle_timeout = float(g('idle_timeout').value)
        self.require_nav_active = as_bool(g('require_nav_active').value)
        self.slip_check = as_bool(g('slip_check').value)
        self.slip_min_odom = float(g('slip_min_odom').value)
        self.slip_map_ratio = float(g('slip_map_ratio').value)
        self.escape_enabled = as_bool(g('escape_enabled').value)
        self.escape_speed = abs(float(g('escape_speed').value))   # 只用幅值，方向自动判定
        self.escape_dir = -1.0                                      # 卡死时确定
        self.escape_distance = float(g('escape_distance').value)
        self.escape_timeout = float(g('escape_timeout').value)
        self.cancel_wait = float(g('cancel_wait').value)
        self.cooldown = float(g('cooldown').value)
        self.mark_enabled = as_bool(g('mark_enabled').value)
        self.mark_min = float(g('mark_min').value)
        self.mark_max = float(g('mark_max').value)
        self.mark_half = math.radians(float(g('mark_half_angle_deg').value))
        self.mark_step = float(g('mark_step').value)
        self.mark_dedup = float(g('mark_dedup').value)
        self.mark_z = float(g('mark_z').value)
        self.mark_ttl = float(g('mark_ttl').value)
        self.hazard_rate = float(g('hazard_rate').value)
        self.journal_file = g('journal_file').value
        self.event_file = g('event_file').value
        self.dry_run = as_bool(g('dry_run').value)
        self.debug_log = as_bool(g('debug_log').value)

        # ---------------- 状态 ----------------
        self.cmd_vx = 0.0
        self.cmd_stamp = 0.0
        self.odom_vx = 0.0
        self.odom_stamp = 0.0
        self.nav_alive = False
        self.stuck_time = 0.0
        self.cmd_acc = 0.0              # 窗口内 ∫|cmd|dt
        self.total_travel = 0.0         # 里程计累计位移（单调）
        self.travel0 = 0.0              # 窗口起点时的 total_travel
        self.total_map_travel = 0.0     # map 系累计位移（用于打滑判断）
        self.map_travel0 = 0.0          # 窗口起点时的 total_map_travel
        self.map_ok = False             # TF 是否可用
        self._prev_map = None
        self.idle_time = 0.0            # nav 有目标但无命令无位移的时长
        self.cmd_sign = 0               # 兼容保留
        self.win = deque(maxlen=400)    # 滑动窗：(t, |cmd|, d_odom, d_map, dt)
        self._last_odom_total = 0.0
        self._last_map_total = 0.0
        self._prev_pos = None
        self.phase = 'MONITOR'          # MONITOR / CANCEL_WAIT / ESCAPE / SETTLE
        self.phase_t0 = 0.0
        self.last_trigger = -1e9
        self.escape_travelled = 0.0
        self.escape_moved_in_window = 0.0
        self._cancel_sent = False
        self._last_tick = None

        # 危险区点：(x, y, z, stamp)
        self.hazards = []
        self._pub_count = 0

        # ---------------- 接口 ----------------
        self.create_subscription(Twist, self.cmd_topic, self._cmd_cb, 10)
        self.create_subscription(Odometry, self.odom_topic, self._odom_cb, 10)
        self.create_subscription(GoalStatusArray, g('status_topic').value,
                                 self._status_cb, 10)

        self.hazard_pub = self.create_publisher(
            PointCloud2, g('hazard_topic').value, 1)
        self.cmd_pub = self.create_publisher(Twist, self.cmd_topic, 10)
        self.event_pub = self.create_publisher(String, g('event_topic').value, 10)

        self.cancel_cli = self.create_client(CancelGoal, g('cancel_service').value)

        self.buf = tf2_ros.Buffer(rclpy.duration.Duration(seconds=20))
        tf2_ros.TransformListener(self.buf, self)

        self.timer = self.create_timer(0.05, self._tick)   # 20 Hz

        self.get_logger().info(
            '卡死看护就绪 | 窗口%.1fs 位移比<%.0f%% 判堵转 | 打滑判据=%s '
            '| 脱困=%s(反方向%.2fm/s 走%.2fm) 标记=%s | dry_run=%s'
            % (self.stuck_window, 100 * self.travel_ratio,
               '开' if self.slip_check else '关',
               '开' if self.escape_enabled else '关',
               self.escape_speed, self.escape_distance,
               '开' if self.mark_enabled else '关', self.dry_run))
        if not self.escape_enabled:
            self.get_logger().warn('escape_enabled=false：只检测和标记，不接管车辆')
        if self.dry_run:
            self.get_logger().warn('dry_run=true：检测到但不会真正发速度')
        if not self.mark_enabled:
            self.get_logger().warn('mark_enabled=false：不会标记危险区')

    # ================================================================ 回调
    def _cmd_cb(self, msg: Twist):
        self.cmd_vx = msg.linear.x
        self.cmd_stamp = time.time()

    def _odom_cb(self, msg: Odometry):
        self.odom_vx = msg.twist.twist.linear.x
        self.odom_stamp = time.time()

        # 累计走过的位移（用位姿差分，比瞬时速度稳）
        px = msg.pose.pose.position.x
        py = msg.pose.pose.position.y
        if self._prev_pos is not None:
            step = math.hypot(px - self._prev_pos[0], py - self._prev_pos[1])
            if step < 1.0:            # 过滤 TF/回环跳变
                self.total_travel += step
        self._prev_pos = (px, py)

    def _status_cb(self, msg: GoalStatusArray):
        self.nav_alive = any(s.status in ALIVE for s in msg.status_list)

    # ================================================================ 主循环
    def _tick(self):
        now = time.time()
        if self._last_tick is None:
            self._last_tick = now
        dt = min(now - self._last_tick, 0.2)
        self._last_tick = now

        self._publish_hazards(now, dt)
        self._track_map_pose()

        if self.debug_log and now - getattr(self, '_dbg_t', 0.0) >= 0.5:
            self._dbg_t = now
            self.get_logger().info(
                'cmd=%+.3f odom=%+.3f 相位=%s nav=%s 危险点=%d'
                % (self.cmd_vx, self.odom_vx, self.phase,
                   'Y' if self.nav_alive else 'N', len(self.hazards)))
            s = self._window(now, self.stuck_window)
            L = self._window(now, 0)
            if s:
                self.get_logger().info(
                    '   [短窗%.1fs] 命令%.2fm odom%.2fm map%.2fm 有效命令%.0f%%'
                    % (s['span'], s['expected'], s['odom'], s['map'],
                       min(100.0, 100.0 * s['active'] / s['span'])))
            if L:
                self.get_logger().info(
                    '   [长窗%.1fs] 命令%.2fm odom%.2fm map%.2fm 有效命令%.0f%%'
                    '（进度需≥%.2fm）'
                    % (L['span'], L['expected'], L['odom'], L['map'],
                       min(100.0, 100.0 * L['active'] / L['span']),
                       self.min_progress))

        if self.phase == 'MONITOR':
            self._monitor(now, dt)
        elif self.phase == 'CANCEL_WAIT':
            self._cancel_wait(now)
        elif self.phase == 'ESCAPE':
            self._escape(now, dt)
        elif self.phase == 'SETTLE':
            self._settle(now)

    # ---------------------------------------------------------------- 检测
    def _track_map_pose(self):
        """累计 map 系真实位移，用于识别打滑（odom 走但车没动）。"""
        if not self.slip_check:
            return
        try:
            tf = self.buf.lookup_transform('map', self.base_frame,
                                           rclpy.time.Time(),
                                           rclpy.duration.Duration(seconds=0.0))
        except Exception:
            self.map_ok = False
            return
        px = tf.transform.translation.x
        py = tf.transform.translation.y
        if self._prev_map is not None:
            step = math.hypot(px - self._prev_map[0], py - self._prev_map[1])
            if step < 1.0:
                self.total_map_travel += step
        self._prev_map = (px, py)
        self.map_ok = True

    def _window(self, now, seconds):
        """滑动窗统计。seconds<=0 表示用全部样本。"""
        cut = now - seconds if seconds > 0 else -1e18
        sub = [w for w in self.win if w[0] > cut]
        if len(sub) < 5:
            return None
        span = sub[-1][0] - sub[0][0]
        if span <= 0:
            return None
        return {
            'span': span,
            'expected': sum(w[1] * w[4] for w in sub),
            'odom': sum(w[2] for w in sub),
            'map': sum(w[3] for w in sub),
            'active': sum(w[4] for w in sub if w[1] > self.cmd_thresh),
        }

    def _monitor(self, now, dt):
        # 采样入滑动窗：本 tick 的 |cmd|、odom/地图各自的位移增量
        d_odom = self.total_travel - self._last_odom_total
        d_map = self.total_map_travel - self._last_map_total
        self._last_odom_total = self.total_travel
        self._last_map_total = self.total_map_travel
        self.win.append((now, abs(self.cmd_vx), d_odom, d_map, dt))
        while self.win and now - self.win[0][0] > self.progress_window:
            self.win.popleft()

        if now - self.last_trigger < self.cooldown:
            return
        if now - self.cmd_stamp > 0.3 or now - self.odom_stamp > 0.3:
            return                      # 数据陈旧，不判断
        if self.require_nav_active and not self.nav_alive:
            return

        # 第二种停滞：Nav2 有目标却长时间既不命令也不位移
        if not (abs(self.cmd_vx) > self.cmd_thresh):
            if self.idle_timeout > 0 and self.nav_alive:
                self.idle_time += dt
                if self.idle_time >= self.idle_timeout:
                    self.get_logger().warn(
                        'Nav2 有目标但 %.1fs 未下发有效速度（可能卡在恢复循环）'
                        % self.idle_time)
                    self.idle_time = 0.0
                    self._trigger(now, kind='nav_idle')
            else:
                self.idle_time = 0.0
        else:
            self.idle_time = 0.0

        # ---------------- 起步保护：最近 0.5 秒还在加速就不判 ----------------
        # 刚收到目标时车从静止开始加速，前 1 秒位移必然远小于期望，
        # 这时 odom 会从 0 逐步爬升，而真卡死时它会一直是 0。
        recent = [w for w in self.win if now - w[0] <= 0.5]
        if recent:
            t_rec = sum(w[4] for w in recent)
            v_rec = sum(w[2] for w in recent) / max(t_rec, 1e-6)
            if v_rec > self.min_speed_ok:
                return

        # ---------------- 短窗：按命令幅度判断（响应快） ----------------
        short = self._window(now, self.stuck_window)
        if short and short['span'] >= self.stuck_window * 0.9:
            if short['active'] >= self.active_ratio * short['span']:
                if short['expected'] >= self.min_expected:
                    need = max(self.min_travel,
                               self.travel_ratio * short['expected'])
                    if short['odom'] < need:
                        self.get_logger().warn(
                            '位移不足：%.1fs 内命令%.2fm 实际只走%.2fm（%.0f%%），判定卡死'
                            % (short['span'], short['expected'], short['odom'],
                               100.0 * short['odom'] / short['expected']))
                        self._trigger(now, kind='stuck')
                        return
                # 打滑：odom 走了但地图没走
                if (self.slip_check and self.map_ok
                        and short['odom'] > self.slip_min_odom
                        and short['map'] < self.slip_map_ratio * short['odom']):
                    self.get_logger().warn(
                        '打滑：%.1fs 内 odom 走%.2fm 但地图只走%.2fm（%.0f%%），判定卡死'
                        % (short['span'], short['odom'], short['map'],
                           100.0 * short['map'] / short['odom']))
                    self._trigger(now, kind='slip')
                    return

        # ---------------- 长窗：绝对进度判断（低速卡死也能抓） ----------------
        if self.progress_window > 0 and self.min_progress > 0:
            long = self._window(now, 0)      # 用整个保留窗
            if long and long['span'] >= self.progress_window * 0.8:
                if long['active'] >= self.active_ratio * long['span']:
                    if long['odom'] < self.min_progress:
                        self.get_logger().warn(
                            '进度停滞：%.1fs 内一直在推，但总共只走了%.2fm（需≥%.2fm）'
                            % (long['span'], long['odom'], self.min_progress))
                        self._trigger(now, kind='no_progress')
                    elif (self.slip_check and self.map_ok
                          and long['odom'] > self.slip_min_odom
                          and long['map'] < self.slip_map_ratio * long['odom']):
                        self.get_logger().warn(
                            '持续打滑：%.1fs 内 odom 走%.2fm 但地图只走%.2fm'
                            % (long['span'], long['odom'], long['map']))
                        self._trigger(now, kind='slip')

    def _reset_window(self):
        self.stuck_time = 0.0
        self.cmd_acc = 0.0
        self.travel0 = self.total_travel
        self.map_travel0 = self.total_map_travel
        self.win.clear()

    def _trigger(self, now, kind='stuck'):
        cmd, odom = self.cmd_vx, self.odom_vx
        direction = 1.0 if cmd >= 0 else -1.0
        self.last_trigger = now
        self._reset_window()
        self.idle_time = 0.0

        self.get_logger().warn(
            '检测到卡死[%s]：命令 %.3f m/s，实际 %.3f m/s'
            % (kind, cmd, odom))

        added = self._mark_zone(direction)
        event = {
            'stamp': round(now, 3),
            'kind': kind,
            'cmd_vx': round(cmd, 4),
            'odom_vx': round(odom, 4),
            'direction': 'forward' if direction > 0 else 'reverse',
            'marked_points': added,
            'escape_enabled': self.escape_enabled,
        }

        if not self.escape_enabled:
            event['result'] = 'observe_only'
            self._emit(event)
            return

        # 朝「相反方向」脱离：前进被卡就倒车，倒车被卡就前进
        self.escape_dir = -1.0 if direction > 0 else 1.0
        event['escape_direction'] = 'reverse' if self.escape_dir < 0 else 'forward'
        self.get_logger().info(
            '脱困方向：%s（原卡死方向 %s）'
            % (event['escape_direction'], event['direction']))

        self.escape_travelled = 0.0
        self.escape_moved_in_window = 0.0
        self.phase = 'CANCEL_WAIT'
        self.phase_t0 = now
        self._cancel_sent = False
        self._event = event

        if self.dry_run:
            self.get_logger().warn('dry_run=true：不实际取消目标也不移动')
            self._event['result'] = 'dry_run'
            self._emit(self._event)
            self.phase = 'MONITOR'

    # ---------------------------------------------------------------- 取消目标
    def _cancel_wait(self, now):
        if not self._cancel_sent:
            self._send_cancel()
            self._cancel_sent = True
            return

        # 再补一次，防止期间有新目标进来
        if 0.4 < now - self.phase_t0 < 0.45:
            self._send_cancel()

        quiet = abs(self.cmd_vx) < 0.02
        if quiet or (now - self.phase_t0) > self.cancel_wait:
            if not quiet:
                self.get_logger().warn(
                    '等 Nav2 停止超时（%.1fs），仍继续倒车；可能出现指令争用'
                    % (now - self.phase_t0))
            self.phase = 'ESCAPE'
            self.phase_t0 = now
            self.get_logger().info('开始脱困：%s %.2f m'
                                   % ('倒车' if self.escape_dir < 0 else '前进',
                                      self.escape_distance))

    def _send_cancel(self):
        if not self.cancel_cli.service_is_ready():
            return
        req = CancelGoal.Request()
        # goal_id 全 0 + stamp 全 0 = 取消该 action 下所有目标
        req.goal_info.goal_id.uuid = [0] * 16
        req.goal_info.stamp.sec = 0
        req.goal_info.stamp.nanosec = 0
        self.cancel_cli.call_async(req)

    # ---------------------------------------------------------------- 脱离
    def _escape(self, now, dt):
        elapsed = now - self.phase_t0
        self.escape_travelled += abs(self.odom_vx) * dt

        if self.escape_travelled >= self.escape_distance:
            self._finish_escape(now, 'ok', self.escape_travelled)
            return
        if elapsed > self.escape_timeout:
            self._finish_escape(now, 'timeout', self.escape_travelled)
            return

        tw = Twist()
        tw.linear.x = self.escape_dir * abs(self.escape_speed)
        self.cmd_pub.publish(tw)

    def _finish_escape(self, now, reason, dist):
        # 连续发几次零速，确保底盘收到
        for _ in range(6):
            self.cmd_pub.publish(Twist())
        self.phase = 'SETTLE'
        self.phase_t0 = now
        word = '倒车' if self.escape_dir < 0 else '前进'
        if reason == 'ok':
            self.get_logger().info('脱困完成，%s %.2f m' % (word, dist))
            self._event['result'] = 'escaped'
            self._event['escaped_m'] = round(dist, 3)
        else:
            self.get_logger().error(
                '脱困失败：%.1fs 内%s只移动了 %.2f m，车辆可能被完全卡住'
                % (self.escape_timeout, word, dist))
            self._event['result'] = 'escape_failed'
            self._event['escaped_m'] = round(dist, 3)
        self._emit(self._event)

    def _settle(self, now):
        if now - self.phase_t0 > 0.4:
            for _ in range(2):
                self.cmd_pub.publish(Twist())
            self.phase = 'MONITOR'
            self._last_tick = None

    # ---------------------------------------------------------------- 标记
    def _mark_zone(self, direction):
        if not self.mark_enabled:
            return 0
        try:
            tf = self.buf.lookup_transform(self.cloud_frame, self.base_frame,
                                           rclpy.time.Time(),
                                           rclpy.duration.Duration(seconds=0.3))
        except Exception as exc:
            self.get_logger().warn(
                '取不到 %s->%s，跳过标记: %s'
                % (self.cloud_frame, self.base_frame, str(exc).split('\n')[0][:80]))
            return 0

        tx = tf.transform.translation.x
        ty = tf.transform.translation.y
        q = tf.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                         1 - 2 * (q.y * q.y + q.z * q.z))
        c, s = math.cos(yaw), math.sin(yaw)

        pts = []
        step = self.mark_step
        # direction>0 挡住的是车头 -> 前方扇区；<0 挡住的是车尾 -> 后方扇区
        x = self.mark_min
        while x <= self.mark_max + 1e-6:
            half = x * math.tan(self.mark_half)
            y = -half
            while y <= half + 1e-6:
                lx, ly = x * direction, y
                wx = tx + lx * c - ly * s
                wy = ty + lx * s + ly * c
                pts.append((wx, wy, self.mark_z))
                y += step
            x += step

        now = time.time()
        added = 0
        for wx, wy, wz in pts:
            if any(math.hypot(wx - h[0], wy - h[1]) < self.mark_dedup
                   for h in self.hazards):
                continue
            self.hazards.append((wx, wy, wz, now))
            added += 1

        if added:
            self.get_logger().info('已标记 %d 个危险点（共 %d）'
                                   % (added, len(self.hazards)))
            self._save_journal()
        return added

    def _publish_hazards(self, now, dt):
        # 按 hazard_rate 节流
        self._pub_count += dt
        if self.hazard_rate <= 0 or self._pub_count < 1.0 / self.hazard_rate:
            return
        self._pub_count = 0.0

        if self.mark_ttl > 0:
            self.hazards = [h for h in self.hazards if now - h[3] <= self.mark_ttl]

        msg = PointCloud2()
        msg.header.frame_id = self.cloud_frame
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.height = 1
        msg.width = len(self.hazards)
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 12
        msg.row_step = 12 * len(self.hazards)
        msg.is_dense = True
        buf = bytearray(12 * len(self.hazards))
        off = 0
        for h in self.hazards:
            struct.pack_into('<fff', buf, off, h[0], h[1], h[2])
            off += 12
        msg.data = bytes(buf)
        self.hazard_pub.publish(msg)

    def _save_journal(self):
        if not self.journal_file:
            return
        try:
            d = os.path.dirname(self.journal_file)
            if d:
                os.makedirs(d, exist_ok=True)
            data = {'frame': self.cloud_frame,
                    'points': [[round(h[0], 3), round(h[1], 3)] for h in self.hazards]}
            with open(self.journal_file, 'w', encoding='utf-8') as fh:
                json.dump(data, fh, ensure_ascii=False, indent=1)
        except OSError as exc:
            self.get_logger().warn('写危险区文件失败: %s' % exc)

    def _emit(self, event):
        self.event_pub.publish(String(data=json.dumps(event, ensure_ascii=False)))
        self.get_logger().info('事件: %s' % json.dumps(event, ensure_ascii=False))
        if not self.event_file:
            return
        try:
            d = os.path.dirname(self.event_file)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(self.event_file, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + '\n')
        except OSError as exc:
            self.get_logger().warn('写事件日志失败: %s' % exc)


def main(args=None):
    rclpy.init(args=args)
    node = StuckWatchdog()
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
