#!/usr/bin/env python3
"""Validated frontier dispatcher. Stop the manufacturer's assigner/robot_picker first.

Reuses /filtered_goal_points, /map, TF, and Nav2. Does not launch SLAM or drivers.
Suspected blind obstacles are temporary exploration exclusions, not measured walls.
"""
import copy
import json
import math
from pathlib import Path
import time

import rclpy
import tf2_ros
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Path as NavPath
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from wheeltec_rrt_msg.msg import PointArray

from exploration_safety import free_disk, grid_cell, path_hits, MotionCheck, visible_unknown, target_score


class SafeExplorer(Node):
    def __init__(self):
        super().__init__('safe_explorer')
        for name, value in dict(stall_timeout=6.0, goal_timeout=60.0,
                                blocked_ttl=300.0, failure_cooldown=60.0,
                                low_gain_cooldown=120.0, gain_radius=1.0,
                                backup_force=True, backup_distance=.20, backup_speed=.05,
                                record_file='/home/wheeltec/wheeltec_ros2/maps/exploration_blocked.json').items():
            self.declare_parameter(name, value)
        self.map = None
        self.frontiers = []
        self.frontier_time = -math.inf
        self.scan_time = -math.inf
        self.cmd = (0., -math.inf)
        self.phase = 'IDLE'
        self.seq = 0
        self.action_goal_handle = None
        self.request = None
        self.cooldowns = []
        self.regions = []  # deliberately not trusted across SLAM restarts
        self.target = None
        self.known_cells = 0
        self.known_peak = 0
        self.growth_time = time.monotonic()
        self.growth_notice = -math.inf
        self.target_known = 0
        self.visits = []
        self.pending_visits = []
        self.wait_until = 0.
        self.deadline = 0.
        self.cancel_reverse = False
        distance, speed = self.param('backup_distance'), self.param('backup_speed')
        if not (math.isfinite(distance) and math.isfinite(speed) and 0 < distance <= .35 and 0 < speed <= .10):
            raise ValueError('探索倒退参数无效：距离(0,0.35]米，速度(0,0.10]米/秒')
        self.buf = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buf, self)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self._map_cb, qos)
        self.create_subscription(PointArray, '/filtered_goal_points', self._frontiers, 10)
        self.create_subscription(Twist, '/cmd_vel', self._cmd, 10)
        self.create_subscription(LaserScan, '/scan', lambda m: setattr(self, 'scan_time', time.monotonic()), qos_profile_sensor_data)
        self.create_subscription(NavPath, '/plan', self._live_path, 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/exploration_blocked_markers', qos)
        self.map_pub = self.create_publisher(OccupancyGrid, '/exploration_blocked_map', qos)
        self.status_pub = self.create_publisher(String, '/exploration_state', 10)
        self.reverse_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.planner = ActionClient(self, ComputePathToPose, 'compute_path_to_pose')
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.create_timer(.2, self._tick)
        self.create_timer(2., self._publish)
        self.get_logger().warn('探索接管器就绪：先停止原assigner、robot_picker及find_robot_action_server，取消旧导航；不要同时运行patrol')

    def param(self, key):
        return self.get_parameter(key).value

    def _frontiers(self, msg):
        self.frontiers = [(p.x, p.y) for p in msg.points if math.isfinite(p.x) and math.isfinite(p.y)]
        self.frontier_time = time.monotonic()

    def _cmd(self, msg):
        self.cmd = (msg.linear.x, time.monotonic())
        if self.phase == 'NAVIGATING' and hasattr(self, 'motion'):
            self.motion.command(self.cmd[1], self.cmd[0])

    def _map_cb(self, msg):
        self.map = msg
        self.known_cells = sum(value >= 0 for value in msg.data)
        if self.known_cells >= self.known_peak+5:
            self.known_peak = self.known_cells
            self.growth_time = time.monotonic()

    def _update_visits(self, now):
        pending = []
        for x, y, baseline, ready in self.pending_visits:
            if now < ready:
                pending.append((x, y, baseline, ready))
                continue
            gain = max(0, self.known_cells-baseline)
            repeat = 1+sum(1 for vx, vy, _ in self.visits if math.hypot(x-vx, y-vy) < .4)
            if gain < 5:
                self.visits.append((x, y, now))
                cooldown = min(600., self.param('low_gain_cooldown')*repeat)
                self.cooldowns.append((x, y, now+cooldown))
                self.get_logger().info('目标到达后地图增量 +%d，低收益区域冷却 %.0fs' % (gain, cooldown))
            else:
                self.get_logger().info('目标到达后地图增量 +%d' % gain)
        self.pending_visits = pending
        self.visits = [(x, y, t) for x, y, t in self.visits if now-t < 900.]
        self.cooldowns = [(x, y, t) for x, y, t in self.cooldowns if t > now]
        if self.map is not None and now-self.growth_time >= 120. and now-self.growth_notice >= 60.:
            self.get_logger().warn('地图约2分钟无明显新增；请检查可达区域是否已覆盖，可考虑存图。未自动判定建图完成')
            self.growth_notice = now

    def _pose(self):
        try:
            tf = self.buf.lookup_transform('map', 'base_footprint', rclpy.time.Time())
            stamp = tf.header.stamp.sec+tf.header.stamp.nanosec/1e9
            if not 0 <= self.get_clock().now().nanoseconds/1e9-stamp <= 2.:
                return None
            p, q = tf.transform.translation, tf.transform.rotation
            return p.x, p.y, math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        except Exception:
            return None

    def _cool(self):
        if self.target:
            self.cooldowns.append((*self.target, time.monotonic()+self.param('failure_cooldown')))

    def _tick(self):
        now = time.monotonic()
        self._update_visits(now)
        competitors = set(self.get_node_names()) & {'assigner', 'robot_picker', 'find_coloured_box_action_server', 'patrol_planner'}
        if competitors and self.phase != 'PAUSED':
            if self.phase in ('RECOVERY_WAIT', 'REVERSING', 'REVERSE_STOP'):
                self._reverse_stop()
            if self.action_goal_handle is not None:
                self.action_goal_handle.cancel_goal_async()
            self.phase = 'PAUSED'
            self.get_logger().error('检测到其他目标控制节点 %s，请停止它们后重启safe_explorer' % sorted(competitors))
        if self.phase == 'PAUSED':
            return
        if self.phase in ('RECOVERY_WAIT', 'REVERSING', 'REVERSE_STOP'):
            self._reverse_tick(now)
            return
        if self.phase == 'CANCELING':
            if now > self.deadline:
                self.phase = 'PAUSED'
                self.get_logger().error('未确认旧动作结束，暂停探索；请人工停止导航')
            return
        if self.phase != 'IDLE':
            if now > self.deadline and self.phase != 'NAVIGATING':
                self._cancel('动作超时')
            elif self.phase == 'NAVIGATING':
                pose = self._pose()
                if pose is None or now-self.scan_time > 1.5:
                    self._cancel('TF或雷达数据失效')
                elif self.motion.blocked(now, pose, self.cmd[0], now-self.cmd[1], self.param('stall_timeout')):
                    direction = self.motion.direction
                    # The approximate region is a hypothesis along travel direction.
                    self.regions.append(dict(id=len(self.regions)+1,
                        x=pose[0]+direction*.4*math.cos(pose[2]),
                        y=pose[1]+direction*.4*math.sin(pose[2]), radius=.20,
                        reason='commanded_motion_without_map_progress', confidence='suspected',
                        planning_blocked=False, verified_blocked=False,
                        robot_x=pose[0], robot_y=pose[1], direction=direction,
                        expected_travel=self.motion.expected,
                        expires=now+self.param('blocked_ttl'),
                        stamp=self.get_clock().now().nanoseconds/1e9))
                    self._publish()
                    self._cancel('指令与位移不一致，已记录运动异常（不生成禁行区）', recover=True)
                elif now > self.deadline:
                    self._cancel('动作超时（受阻证据不足，不新增障碍）', recover=True)
            return
        if now < self.wait_until or self.map is None or now-self.frontier_time > 10 or now-self.scan_time > 1.5:
            return
        pose = self._pose()
        if pose is None or not self.planner.server_is_ready() or not self.nav.server_is_ready():
            return
        choices = []
        checked = set()
        for fx, fy in self.frontiers:
            d = math.hypot(fx-pose[0], fy-pose[1])
            if d < .4:
                continue
            for back in (0., .25, .45, .65):
                x, y = fx-(fx-pose[0])*back/d, fy-(fy-pose[1])*back/d
                if math.hypot(x-pose[0], y-pose[1]) < .35:
                    continue
                if any(t > now and math.hypot(x-cx, y-cy) < .4 for cx, cy, t in self.cooldowns):
                    continue
                if free_disk(self.map.info, self.map.data, x, y):
                    cell = grid_cell(self.map.info, x, y)
                    if cell in checked:
                        break
                    checked.add(cell)
                    yaw = math.atan2(fy-pose[1], fx-pose[0])
                    if abs(math.atan2(math.sin(yaw-pose[2]), math.cos(yaw-pose[2]))) > math.pi/2:
                        yaw = pose[2]
                    distance = math.hypot(x-pose[0], y-pose[1])
                    gain = visible_unknown(self.map.info, self.map.data, x, y, self.param('gain_radius'))
                    repeat = sum(1 for vx, vy, _ in self.visits if math.hypot(x-vx, y-vy) < .4)
                    choices.append((-target_score(distance, gain, repeat), x, y, yaw, gain))
                    break
        if not choices:
            self.wait_until = now+3
            return  # no candidates is not proof mapping is complete
        _, x, y, yaw, gain = min(choices)
        self.get_logger().info('探索选点：预计可见未知边界 %d 格，候选 %d 个' % (gain, len(choices)))
        self.target = (x, y)
        self.target_known = self.known_cells
        p = PoseStamped()
        p.header.frame_id = 'map'
        p.header.stamp = self.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = x, y
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        self.goal_pose = p
        req = ComputePathToPose.Goal()
        req.goal, req.planner_id, req.use_start = p, 'GridBased', False
        self._send(self.planner, req, 'PLANNING', 10.)

    def _send(self, client, goal, phase, timeout):
        self.seq += 1
        seq = self.seq
        self.phase, self.action_goal_handle = phase, None
        self.deadline = time.monotonic()+timeout
        self.request = client.send_goal_async(goal)
        self.request.add_done_callback(lambda f: self._accepted(f, seq, phase))

    def _accepted(self, future, seq, phase):
        try:
            handle = future.result()
            if seq != self.seq or self.phase == 'PAUSED':
                if handle.accepted:
                    handle.cancel_goal_async()
                return
            if not handle.accepted:
                self._finish(False, '动作服务器拒绝请求')
                return
            self.action_goal_handle = handle
            handle.get_result_async().add_done_callback(lambda f: self._done(f, seq, phase))
            if self.phase == 'CANCELING':
                handle.cancel_goal_async()
        except Exception as exc:
            self.phase = 'PAUSED'
            self.get_logger().error('动作通信异常，暂停：%s' % exc)

    def _done(self, future, seq, phase):
        if seq != self.seq or self.phase == 'PAUSED':
            return
        self.action_goal_handle = None
        if self.phase == 'CANCELING':
            try:
                status = future.result().status
            except Exception as exc:
                self.phase = 'PAUSED'
                self.get_logger().error('无法确认取消后的导航终态：%s' % exc)
                return
            if self.cancel_reverse and self.param('backup_force') and status in (5, 6):
                self._begin_reverse(getattr(self, 'cancel_reason', '探索导航已取消'))
            else:
                self._finish(status == 4, getattr(self, 'cancel_reason', '已取消'))
            return
        if time.monotonic() > self.deadline:
            self._finish(False, '动作结果返回时已超时')
            return
        try:
            result = future.result()
            if result.status != 4:
                if phase == 'NAVIGATING' and result.status == 6 and self.param('backup_force'):
                    self._begin_reverse('探索导航中止，status=6')
                    return
                self._finish(False, '%s动作未成功，status=%d' % (phase, result.status))
                return
            if phase == 'PLANNING':
                path = result.result.path
                points = [(p.pose.position.x, p.pose.position.y) for p in path.poses]
                if path.header.frame_id != 'map' or len(points) < 2:
                    self._finish(False, '规划路径为空或坐标系不匹配')
                    return
                if math.hypot(points[-1][0]-self.target[0], points[-1][1]-self.target[1]) > .30:
                    self._finish(False, '规划路径终点偏离目标超过0.30m')
                    return
                if path_hits(points, self.regions, time.monotonic()):
                    self._finish(False, '规划路径进入已核实的限制区')
                    return
                pose = self._pose()
                if pose is None:
                    self._finish(False, '规划完成后无法取得有效TF')
                    return
                self.motion = MotionCheck(time.monotonic(), pose)
                goal = NavigateToPose.Goal()
                self.goal_pose.header.stamp = self.get_clock().now().to_msg()
                goal.pose = self.goal_pose
                self.get_logger().info('路径通过，探索目标 (%.2f, %.2f)' % self.target)
                self._send(self.nav, goal, 'NAVIGATING', self.param('goal_timeout'))
            else:
                self._finish(True)
        except Exception as exc:
            self.phase = 'PAUSED'
            self.get_logger().error('无法确认动作结果，暂停：%s' % exc)

    def _live_path(self, msg):
        if self.phase != 'NAVIGATING' or msg.header.frame_id != 'map' or not msg.poses:
            return
        stamp = msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
        if not 0 <= self.get_clock().now().nanoseconds/1e9-stamp <= 2:
            return
        if path_hits([(p.pose.position.x, p.pose.position.y) for p in msg.poses], self.regions, time.monotonic()):
            self._cancel('重规划路径进入疑似受阻区')

    def _cancel(self, reason, recover=False):
        self.cancel_reverse = recover and self.phase == 'NAVIGATING'
        self.cancel_reason = reason
        self.get_logger().warn(reason+'；请求取消并等待终态')
        self.phase, self.deadline = 'CANCELING', time.monotonic()+8
        if self.action_goal_handle is not None:
            self.action_goal_handle.cancel_goal_async()

    def _begin_reverse(self, reason):
        # Only after an actual terminal navigation result, never on the cancel
        # service acknowledgement. Mirrors the user's selected patrol mode.
        self.seq += 1
        self.phase, self.deadline = 'RECOVERY_WAIT', time.monotonic()+2.
        self.action_goal_handle = None
        self.get_logger().warn(reason+'；导航已结束，2秒后直接定时倒退，不检查后方障碍')

    def _reverse_stop(self):
        self.reverse_pub.publish(Twist())

    def _reverse_tick(self, now):
        if self.phase == 'RECOVERY_WAIT':
            if now < self.deadline:
                return
            duration = min(8., self.param('backup_distance')/self.param('backup_speed'))
            self.phase, self.deadline = 'REVERSING', now+duration
            self.get_logger().warn('探索直接定时倒退：%.2fm/s，执行%.1fs；不检查雷达、地图或TF'
                                   % (self.param('backup_speed'), duration))
        if self.phase == 'REVERSING':
            if now < self.deadline:
                command = Twist()
                command.linear.x = -self.param('backup_speed')
                self.reverse_pub.publish(command)
                return
            self._reverse_stop()
            self.phase, self.deadline = 'REVERSE_STOP', now+.5
        elif self.phase == 'REVERSE_STOP':
            self._reverse_stop()
            if now >= self.deadline:
                self._finish(False, '定时倒退指令执行结束（未确认实际位移），冷却失败目标后继续选点')

    def _finish(self, success, reason=''):
        self._cool()  # also rest a successful frontier while SLAM catches up
        if success and self.target is not None:
            self.pending_visits.append((*self.target, self.target_known, time.monotonic()+5.))
        self.get_logger().info('探索目标结束：%s，等待地图更新后选下一点' % ('成功' if success else '失败/跳过'))
        if reason:
            self.get_logger().warn('本次跳过原因：%s' % reason)
        self.phase, self.action_goal_handle = 'IDLE', None
        self.wait_until = time.monotonic()+3

    def _publish(self):
        self.status_pub.publish(String(data=json.dumps(dict(phase=self.phase, target=self.target,
            blocked_regions=self.regions))))
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        now = time.monotonic()
        overlay = copy.deepcopy(self.map) if self.map else None
        for region in self.regions:
            if region['expires'] < now:
                continue
            marker = Marker()
            marker.header.frame_id = 'map'
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.id, marker.ns = region['id'], 'suspected_blocked'
            marker.type, marker.action = Marker.CYLINDER, Marker.ADD
            marker.pose.position.x, marker.pose.position.y = region['x'], region['y']
            marker.pose.orientation.w = 1.
            marker.scale.x = marker.scale.y = region['radius']*2
            marker.scale.z = .05
            marker.color.r, marker.color.g, marker.color.a = 1., .4, .7
            markers.markers.append(marker)
            if overlay and region.get('verified_blocked', False):
                gx, gy = grid_cell(overlay.info, region['x'], region['y'])
                n = math.ceil(region['radius']/overlay.info.resolution)
                for dy in range(-n, n+1):
                    for dx in range(-n, n+1):
                        if (0 <= gx+dx < overlay.info.width and 0 <= gy+dy < overlay.info.height
                                and math.hypot(dx, dy)*overlay.info.resolution <= region['radius']):
                            overlay.data[(gy+dy)*overlay.info.width+gx+dx] = 100
        self.marker_pub.publish(markers)
        if overlay:
            self.map_pub.publish(overlay)
        self._save_records()

    def _save_records(self):
        try:
            path = Path(self.param('record_file'))
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(dict(frame_id='map', regions=self.regions), indent=2), encoding='utf-8')
            temp.replace(path)
        except OSError as exc:
            self.get_logger().error('受阻记录保存失败：%s' % exc)


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = SafeExplorer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._reverse_stop()
        node.phase = 'PAUSED'
        node.seq += 1
        node._save_records()
        if node.request is not None and not node.request.done():
            rclpy.spin_until_future_complete(node, node.request, timeout_sec=2.)
        if node.action_goal_handle is not None:
            future = node.action_goal_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(node, future, timeout_sec=2.)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
