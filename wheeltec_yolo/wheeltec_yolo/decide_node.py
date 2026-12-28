#!/usr/bin/env python3
"""决策状态机：把"YOLO 看到什么"变成"车该怎么动"。

状态流转
--------
    PATROL ──发现目标──► CONFIRM ──连续确认──► ALIGN ──方位对准──► APPROACH
       ▲                                                          │
       └──────── COOLDOWN ◄──── INTERACT ◄──── 到达安全距离 ──────┘

要点
----
* **阿克曼底盘不能原地转向**。所以 ALIGN 阶段是"边走边打方向"，用很低的前进
  速度 + 角速度画弧对准，而不是原地转。
* 距离由激光雷达 /scan 正前方 ±25° 内的最小距离估计（本车相机无深度）。
* 危险时立即停车：前方障碍 < safety_distance、目标丢失超时、接近超时。
* PATROL 由本节点自己发 NavigateToPose 目标（这样能自己取消它），
  所以需要 Nav2 在跑（wheeltec_nav2.launch.py）。

参数 dry_run 默认为 True：只打印意图、不真的驱动底盘。第一次测试务必先用它。
"""

import json
import math
import os
import subprocess


def as_bool(value, default=False):
    """把 bool / 字符串 / 数字统一成 bool。

    ROS2 参数从 launch 的 LaunchConfiguration 传进来时是字符串，
    bool('false') 会得到 True，所以必须显式转换。
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes', 'on')
    if isinstance(value, (int, float)):
        return bool(value)
    return default

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateToPose
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

PATROL = 'PATROL'
CONFIRM = 'CONFIRM'
ALIGN = 'ALIGN'
APPROACH = 'APPROACH'
INTERACT = 'INTERACT'
COOLDOWN = 'COOLDOWN'


class DecideNode(Node):

    def __init__(self):
        super().__init__('decide')

        # ---- 目标筛选 ----
        self.declare_parameter('trigger_class', 'monster')
        self.declare_parameter('friendly_class', 'ultraman')
        self.declare_parameter('conf_min', 0.50)
        self.declare_parameter('confirm_frames', 3)
        self.declare_parameter('target_lost_frames', 15)

        # ---- 话题 ----
        self.declare_parameter('detection_topic', '/target_detection')
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('gimbal_topic', '/gimbal_cmd')
        self.declare_parameter('state_topic', '/mission_state')

        # ---- 运动 ----
        self.declare_parameter('dry_run', True)
        self.declare_parameter('align_tol_deg', 6.0)
        self.declare_parameter('align_kp', 1.2)
        self.declare_parameter('align_w_max', 0.7)
        self.declare_parameter('align_v', 0.06)
        self.declare_parameter('approach_speed', 0.12)
        self.declare_parameter('stop_distance', 0.90)
        self.declare_parameter('safety_distance', 0.35)
        self.declare_parameter('scan_cone_deg', 25.0)
        self.declare_parameter('max_approach_time', 20.0)

        # ---- 交互 / 冷却 ----
        self.declare_parameter('interact_duration', 2.0)
        self.declare_parameter('cooldown', 8.0)

        # ---- 音效 ----
        self.declare_parameter('sound_enabled', True)
        self.declare_parameter('sound_dir', '/home/wheeltec/wheeltec_ros2/sounds')
        self.declare_parameter('sound_alert', 'alarm.wav')
        self.declare_parameter('sound_attack', 'attack.wav')
        self.declare_parameter('sound_friendly', 'friendly.wav')
        self.declare_parameter('sound_resume', 'resume.wav')
        # 留空则用系统默认设备；树莓派5 有 HDMI + USB 声卡，默认常是 HDMI（无声）
        self.declare_parameter('audio_device', 'plughw:CARD=Device,DEV=0')
        # single = 只在交互阶段播一段完整音效（推荐，干净不打断）
        # full   = 多段音效（预警+攻击+恢复，快节奏时容易互相打断）
        self.declare_parameter('sound_mode', 'single')

        # ---- 巡视 ----
        self.declare_parameter('patrol_enabled', False)
        self.declare_parameter('waypoints', '')   # "x,y,yaw; x,y,yaw"

        # ---- 读参数 ----
        self.trigger_class = self.get_parameter('trigger_class').value
        self.friendly_class = self.get_parameter('friendly_class').value
        self.conf_min = float(self.get_parameter('conf_min').value)
        self.confirm_frames = int(self.get_parameter('confirm_frames').value)
        self.lost_frames = int(self.get_parameter('target_lost_frames').value)
        self.dry_run = as_bool(self.get_parameter('dry_run').value, True)
        self.align_tol = math.radians(float(self.get_parameter('align_tol_deg').value))
        self.align_kp = float(self.get_parameter('align_kp').value)
        self.align_w_max = float(self.get_parameter('align_w_max').value)
        self.align_v = float(self.get_parameter('align_v').value)
        self.approach_speed = float(self.get_parameter('approach_speed').value)
        self.stop_distance = float(self.get_parameter('stop_distance').value)
        self.safety_distance = float(self.get_parameter('safety_distance').value)
        self.scan_cone = math.radians(float(self.get_parameter('scan_cone_deg').value))
        self.max_approach_time = float(self.get_parameter('max_approach_time').value)
        self.interact_duration = float(self.get_parameter('interact_duration').value)
        self.cooldown_s = float(self.get_parameter('cooldown').value)

        self.sound_enabled = as_bool(self.get_parameter('sound_enabled').value, True)
        self.sound_dir = self.get_parameter('sound_dir').value
        self.sound_files = {
            'alert': self.get_parameter('sound_alert').value,
            'attack': self.get_parameter('sound_attack').value,
            'friendly': self.get_parameter('sound_friendly').value,
            'resume': self.get_parameter('sound_resume').value,
        }
        self.audio_device = (self.get_parameter('audio_device').value or '').strip()
        self.sound_mode = (self.get_parameter('sound_mode').value or 'single').strip().lower()
        self.patrol_enabled = as_bool(self.get_parameter('patrol_enabled').value, False)
        self.waypoints = self._parse_waypoints(self.get_parameter('waypoints').value or '')

        # ---- 运行状态 ----
        self.state = PATROL
        self.det = None                # 最近一次检测（best）
        self.det_stamp = 0.0
        self.forward_dist = float('inf')
        self.confirm_cnt = 0
        self._lost_cnt = 0
        self.friendly_announced = False
        self.state_t0 = self._now()
        self.interact_t0 = 0.0
        self.cooldown_t0 = 0.0
        self.laser_on = False
        self.seq = 0
        self._wp_index = 0
        self._sound_proc = None
        self._missing_sounds = set()

        # ---- 接口 ----
        self.cmd_pub = self.create_publisher(
            Twist, self.get_parameter('cmd_vel_topic').value, 10)
        self.gimbal_pub = self.create_publisher(
            String, self.get_parameter('gimbal_topic').value, 10)
        self.state_pub = self.create_publisher(
            String, self.get_parameter('state_topic').value, 10)

        self.create_subscription(
            String, self.get_parameter('detection_topic').value, self._det_cb, 10)
        self.create_subscription(
            LaserScan, self.get_parameter('scan_topic').value, self._scan_cb, 10)

        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self._goal_handle = None

        self.create_timer(0.1, self._loop)   # 10 Hz
        self.create_timer(1.0, self._publish_state)

        mode = 'DRY-RUN 不驱动底盘' if self.dry_run else '实车驱动'
        self.get_logger().info(
            f'决策节点就绪 | 触发类别={self.trigger_class} 友方={self.friendly_class} '
            f'| 停止距离={self.stop_distance}m 安全距离={self.safety_distance}m | {mode}')
        if self.dry_run:
            self.get_logger().warn('dry_run=True：只打印意图不驱动底盘。'
                                   '确认无误后设 -p dry_run:=false')

    # ------------------------------------------------------------------ 工具
    def _now(self):
        return self.get_clock().now().nanoseconds / 1e9

    @staticmethod
    def _parse_waypoints(text):
        points = []
        for chunk in text.split(';'):
            chunk = chunk.strip()
            if not chunk:
                continue
            parts = [p.strip() for p in chunk.split(',')]
            if len(parts) < 2:
                continue
            try:
                x = float(parts[0])
                y = float(parts[1])
                yaw = float(parts[2]) if len(parts) > 2 else 0.0
                points.append((x, y, yaw))
            except ValueError:
                continue
        return points

    def _set_state(self, new_state):
        if new_state != self.state:
            self.get_logger().info(f'状态: {self.state} → {new_state}')
            self.state = new_state
            self.state_t0 = self._now()

    # ------------------------------------------------------------------ 回调
    def _det_cb(self, msg: String):
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().warn('检测消息不是合法 JSON，忽略')
            return
        best = payload.get('best')
        if best and float(best.get('conf', 0.0)) >= self.conf_min:
            self.det = best
            self.det_stamp = self._now()
        else:
            self.det = None

    def _scan_cb(self, msg: LaserScan):
        best = float('inf')
        angle = msg.angle_min
        for r in msg.ranges:
            if math.isfinite(r) and r >= msg.range_min and abs(angle) <= self.scan_cone:
                if r < best:
                    best = r
            angle += msg.angle_increment
        self.forward_dist = best

    # ------------------------------------------------------------------ 底盘
    def _drive(self, linear_x, angular_z):
        if self.dry_run:
            return
        twist = Twist()
        twist.linear.x = float(linear_x)
        twist.angular.z = float(angular_z)
        self.cmd_pub.publish(twist)

    def _stop(self):
        self._drive(0.0, 0.0)

    def _send_gimbal(self, pan_deg, laser):
        self.seq += 1
        cmd = {
            'seq': self.seq,
            'pan': round(max(-80.0, min(80.0, pan_deg)), 2),
            'tilt': 0.0,
            'laser': bool(laser),
        }
        self.gimbal_pub.publish(String(data=json.dumps(cmd)))
        self.laser_on = bool(laser)

    # ------------------------------------------------------------------ 音效
    def _play(self, key):
        """异步播放音效，不阻塞状态机。

        key: alert / attack / friendly / resume
        """
        if not self.sound_enabled:
            return
        # 单段模式：只在关键时刻播一段完整音效，避免快节奏下互相打断
        if self.sound_mode == 'single' and key == 'alert':
            return
        name = self.sound_files.get(key)
        if not name:
            return
        path = name if os.path.isabs(name) else os.path.join(self.sound_dir, name)
        if not os.path.isfile(path):
            if path not in self._missing_sounds:
                self.get_logger().warn(f'音效文件不存在，已跳过: {path}')
                self._missing_sounds.add(path)
            return

        # 上一段还没播完就掐掉，避免声音叠在一起
        if self._sound_proc is not None and self._sound_proc.poll() is None:
            try:
                self._sound_proc.terminate()
            except Exception:  # noqa: BLE001
                pass
        try:
            cmd = ['aplay', '-q']
            if self.audio_device:
                cmd += ['-D', self.audio_device]
            cmd.append(path)
            self._sound_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            if 'aplay' not in self._missing_sounds:
                self.get_logger().warn('找不到 aplay：sudo apt install -y alsa-utils')
                self._missing_sounds.add('aplay')
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f'播放失败: {exc}')

    # ------------------------------------------------------------------ 巡视
    def _patrol_step(self):
        if not self.patrol_enabled or not self.waypoints:
            return
        if self._goal_handle is not None:
            return
        if not self.nav_client.server_is_ready():
            self.get_logger().warn('等待 Nav2 action server...', throttle_duration_sec=10.0)
            return

        x, y, yaw = self.waypoints[self._wp_index % len(self.waypoints)]
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)

        self.get_logger().info(f'巡逻: 前往航点 #{self._wp_index} ({x}, {y}, {yaw})')
        future = self.nav_client.send_goal_async(goal)
        future.add_done_callback(self._goal_response_cb)
        self._wp_index += 1

    def _goal_response_cb(self, future):
        handle = future.result()
        if handle is None or not handle.accepted:
            self.get_logger().warn('导航目标被拒绝')
            return
        self._goal_handle = handle
        handle.get_result_async().add_done_callback(self._goal_result_cb)

    def _goal_result_cb(self, future):
        try:
            status = future.result().status
            self.get_logger().info(f'导航结束 status={status}')
        except Exception:  # noqa: BLE001
            pass
        self._goal_handle = None

    def _cancel_nav(self):
        if self._goal_handle is not None:
            self.get_logger().info('取消当前导航任务，接管底盘控制')
            self._goal_handle.cancel_goal_async()
            self._goal_handle = None

    # ------------------------------------------------------------------ 主循环
    def _loop(self):
        now = self._now()
        has_target = self.det is not None and (now - self.det_stamp) < 1.0

        if self.state == PATROL:
            self._patrol_step()
            if has_target and self.det.get('name') == self.trigger_class:
                self.confirm_cnt += 1
                self._set_state(CONFIRM)
            elif has_target and self.det.get('name') == self.friendly_class:
                if not self.friendly_announced:
                    self.get_logger().info('识别到友方（ultraman），继续巡视')
                    self._play('friendly')
                    self.friendly_announced = True
            else:
                self.friendly_announced = False

        elif self.state == CONFIRM:
            if has_target and self.det.get('name') == self.trigger_class:
                self.confirm_cnt += 1
                if self.confirm_cnt >= self.confirm_frames:
                    self._cancel_nav()
                    self._stop()
                    self._play('alert')
                    self._set_state(ALIGN)
            else:
                self.get_logger().info('目标未确认，返回巡视')
                self.confirm_cnt = 0
                self._set_state(PATROL)

        elif self.state == ALIGN:
            if not has_target:
                self._lost_cnt += 1
                self._stop()
                if self._lost_cnt > self.lost_frames:
                    self.get_logger().warn('目标丢失，放弃本次交互')
                    self._lost_cnt = 0
                    self._set_state(COOLDOWN)
                    self.cooldown_t0 = now
                return
            self._lost_cnt = 0
            angle = math.radians(float(self.det.get('angle_deg', 0.0)))
            if abs(angle) <= self.align_tol:
                self._stop()
                self._set_state(APPROACH)
                self.state_t0 = now
                return
            w = max(-self.align_w_max, min(self.align_w_max, self.align_kp * angle))
            # 阿克曼不能原地转：边走边打方向
            self._drive(self.align_v, w)

        elif self.state == APPROACH:
            elapsed = now - self.state_t0
            if not has_target:
                self._lost_cnt += 1
                self._stop()
                if self._lost_cnt > self.lost_frames:
                    self.get_logger().warn('目标丢失，放弃接近')
                    self._lost_cnt = 0
                    self._set_state(COOLDOWN)
                    self.cooldown_t0 = now
                return
            self._lost_cnt = 0

            if not math.isfinite(self.forward_dist):
                self.get_logger().warn('雷达无数据，无法测距：只做原地展示，不前进')
                self._stop()
                self._set_state(INTERACT)
                self.interact_t0 = now
                return

            if self.forward_dist < self.safety_distance:
                self.get_logger().warn(
                    f'前方障碍 {self.forward_dist:.2f}m < 安全距离，停车')
                self._stop()
                self._set_state(INTERACT)
                self.interact_t0 = now
                return

            if self.forward_dist <= self.stop_distance:
                self.get_logger().info(
                    f'到达展示距离 {self.forward_dist:.2f}m，停车')
                self._stop()
                self._set_state(INTERACT)
                self.interact_t0 = now
                return

            if elapsed > self.max_approach_time:
                self.get_logger().warn('接近超时，停车')
                self._stop()
                self._set_state(INTERACT)
                self.interact_t0 = now
                return

            angle = math.radians(float(self.det.get('angle_deg', 0.0)))
            w = max(-self.align_w_max, min(self.align_w_max, self.align_kp * angle))
            self._drive(self.approach_speed, w)

        elif self.state == INTERACT:
            self._stop()
            angle_deg = float(self.det.get('angle_deg', 0.0)) if self.det else 0.0
            if not self.laser_on:
                self._send_gimbal(angle_deg, True)
                self._play('attack')
                self.get_logger().info(f'云台对准 {angle_deg:+.1f}° ，点亮光效 + 音效')
                self.interact_t0 = now
            elif now - self.interact_t0 >= self.interact_duration:
                self._send_gimbal(angle_deg, False)
                self.get_logger().info('关闭光效，返回巡视')
                self._set_state(COOLDOWN)
                self.cooldown_t0 = now

        elif self.state == COOLDOWN:
            if now - self.cooldown_t0 >= self.cooldown_s:
                self.friendly_announced = False
                self.confirm_cnt = 0
                self._play('resume')
                self._set_state(PATROL)

    # ------------------------------------------------------------------ 状态发布
    def _publish_state(self):
        payload = {
            'state': self.state,
            'target': self.det.get('name') if self.det else None,
            'conf': self.det.get('conf') if self.det else None,
            'angle_deg': self.det.get('angle_deg') if self.det else None,
            'forward_dist': None if self.forward_dist == float('inf')
            else round(self.forward_dist, 2),
            'laser_on': self.laser_on,
            'dry_run': self.dry_run,
        }
        self.state_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))


def main(args=None):
    rclpy.init(args=args)
    node = DecideNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node._stop()
            node._send_gimbal(0.0, False)
        except Exception:  # noqa: BLE001
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
