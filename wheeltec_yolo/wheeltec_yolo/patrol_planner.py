#!/usr/bin/env python3
"""巡视航点规划与执行（V2.0 模块 B 第一版）。

做什么
------
从静态地图自动生成可达的巡视航点，用 Nav2 循环导航。不需要人工点航点。

    /map（冻结地图）→ 自由区提取 → 侵蚀(距障碍 clearance) → 网格采样
        → BFS 连通性筛选 → 贪心最近邻排序 → NavigateToPose 循环

导航中止后的脱困
----------------
NavigateToPose 返回 ABORTED 后，执行选定模式的倒退恢复。
默认按用户选择直接发送定时倒退指令，不检查后方障碍或盲区。
backup_force=False 时才使用标准BackUp及带传感器检查的接触退出。

收到 /anomaly_pose（environment_monitor 报上来的异物位置）时暂停巡视：
前往保持距离且车头朝向异物的观察点；在观察窗口内关联新视觉结果，
保存动态语义记录，必要时更新巡视航点。相机默认固定朝向车体前方。

订阅 /hazard_cloud 拿到 watchdog 标记过的危险点，把它们按 hazard_radius
膨胀成障碍参与规划；某个航点反复失败时用当前位姿重新规划，
绕开这个卡死点（replan_cooldown 内最多重规划一次，避免频繁打断）。

用法
----
    # 起 nav2（冻结地图 + AMCL）
    ros2 launch wheeltec_nav2 wheeltec_nav2.launch.py map:=.../bedroom.yaml

    # 另开终端
    ros2 run wheeltec_yolo patrol_planner

    # 只看规划不跑
    ros2 run wheeltec_yolo patrol_planner --ros-args -p dry_run:=true

话题
----
    订阅  /map
    发布  /patrol_state   JSON: 当前航点、进度、状态
    发布  /patrol_markers MarkerArray: 航点可视化（Foxglove）
    动作  navigate_to_pose
"""

import json
import math
import time
from collections import deque

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import Point, PoseStamped, Twist, PolygonStamped
from action_msgs.msg import GoalStatusArray
from nav2_msgs.action import NavigateToPose, BackUp, ComputePathToPose
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.action import ActionClient
from sensor_msgs.msg import PointCloud2, LaserScan
from sensor_msgs_py import point_cloud2
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from wheeltec_yolo.semantic_registry import SemanticRegistry, InspectionVotes, path_crosses_blocked
from wheeltec_yolo.observation_planner import candidates as observation_candidates
from wheeltec_yolo.contact_escape import check_corridor, RecentFreeScans, transform as escape_transform
from wheeltec_yolo.object_lifecycle import ObjectLifecycle, active as object_active, overlay, navigation_objects
from wheeltec_yolo.attack_ros import PatrolAttack
from wheeltec_yolo.attack_controller import update_standoff


def _norm(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def separate_waypoints(points, gap, shuttle=False):
    kept = []
    for point in points:
        if not kept or math.dist(point, kept[-1]) >= gap:
            kept.append(point)
    if not shuttle:
        while len(kept) > 2 and math.dist(kept[-1], kept[0]) < gap:
            kept.pop()
    return kept


def as_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(v)


class PatrolPlanner(Node):

    def __init__(self):
        super().__init__('patrol_planner')

        # ---------------- 参数 ----------------
        self.declare_parameter('map_topic', '/map')
        self.declare_parameter('clearance', 0.15)      # m，距障碍最小距离（碰撞检查交给 Nav2）
        self.declare_parameter('spacing', 0.60)        # m，航点最小间距
        self.declare_parameter('min_points', 3)        # 少于这个数就加往返点
        self.declare_parameter('loops', 0)             # 0=无限循环
        self.declare_parameter('max_points', 16)       # 航点数量上限
        self.declare_parameter('reach_radius', 0.20)   # m，判定「已到达」
        self.declare_parameter('nav_goal_tolerance', .25)
        self.declare_parameter('skip_near', 0.60)      # m，起点要离车这么远
        self.declare_parameter('min_goal_dist', 0.20)  # m，只防目标压在车体上（应 <= reach_radius）
        self.declare_parameter('goal_timeout', 90.0)   # s，单点超时（最后保险）
        self.declare_parameter('stall_timeout', 10.0)  # s，多久没位移算卡住
        self.declare_parameter('max_stuck_streak', 3)  # 连续卡住几次就停机报警
        self.declare_parameter('stall_dist', 0.03)     # m，位移超过此值才算「真的动了」
        self.declare_parameter('fail_cooldown', 3.0)   # s，失败后等待
        self.declare_parameter('cancel_settle', 2.0)   # s，取消确认后再等这么久
        self.declare_parameter('max_fails', 2)         # 单点最多失败次数，超过弃用
        self.declare_parameter('empty_loop_cooldown', 15.0)  # s，整圈全失败后的冷却
        self.declare_parameter('dry_run', False)       # True=只规划不发目标
        self.declare_parameter('start_delay', 5.0)     # s，启动后等定位稳定
        self.declare_parameter('hazard_topic', '/hazard_cloud')  # 空字符串=不订阅
        self.declare_parameter('hazard_radius', 0.35)  # m，危险点膨胀半径
        self.declare_parameter('hazard_max_nodes', 3)  # 最多按几个聚类簇挖洞
        self.declare_parameter('replan_on_fail', True)  # 航点反复失败时重规划
        self.declare_parameter('anomaly_topic', '/anomaly_pose')  # 空=不响应异物
        self.declare_parameter('inspect_enabled', True)
        self.declare_parameter('inspect_dist', 1.20)      # m，车体参考点到异物的期望距离
        self.declare_parameter('inspect_min_dist', 0.80)
        self.declare_parameter('inspect_fail_cooldown', 60.0)
        self.declare_parameter('inspect_search_timeout', 30.0)
        self.declare_parameter('inspect_candidate_clearance', 0.15)
        self.declare_parameter('semantic_file', '/home/wheeltec/wheeltec_ros2/maps/bedroom_semantic_objects.json')
        self.declare_parameter('semantic_radius', 0.15)  # 物体近似半径，规划时另加clearance
        self.declare_parameter('publish_semantic_map', True)
        self.declare_parameter('semantic_ttl', 180.0)
        self.declare_parameter('remove_confirm_frames', 6)
        self.declare_parameter('remove_confirm_seconds', 3.0)
        self.declare_parameter('move_confirm_frames', 3)
        self.declare_parameter('exploration_blocked_file', '')  # 明确指定与当前地图匹配的记录
        self.declare_parameter('blind_stall_timeout', 6.0)
        self.declare_parameter('inspect_duration', 8.0)   # s，停车识别时长
        self.declare_parameter('anomaly_timeout', 90.0)   # s，异物位置多久过期
        self.declare_parameter('track_radius', 0.50)      # m，同位置视为同一异物
        self.declare_parameter('inspected_ttl', 180.0)    # s，看过多久后允许重看
        self.declare_parameter('coverage_check', True)  # 规划后自检雷达覆盖率
        self.declare_parameter('coverage_min', 0.95)  # 低于此比例打 WARN
        self.declare_parameter('replan_cooldown', 60.0)  # s，两次重规划最小间隔
        self.declare_parameter('state_topic', '/patrol_state')
        self.declare_parameter('marker_topic', '/patrol_markers')
        self.declare_parameter('backup_on_abort', True)
        self.declare_parameter('backup_force', True)
        self.declare_parameter('backup_distance', 0.20)
        self.declare_parameter('backup_speed', 0.05)
        self.declare_parameter('backup_timeout', 8.0)
        self.declare_parameter('backup_max_attempts', 2)
        self.declare_parameter('contact_escape_enabled', True)
        self.declare_parameter('contact_escape_distance', 0.15)
        self.declare_parameter('contact_escape_speed', 0.03)

        g = self.get_parameter
        self.backup_on_abort = as_bool(g('backup_on_abort').value)
        self.backup_force = as_bool(g('backup_force').value)
        self.backup_distance = float(g('backup_distance').value)
        self.backup_speed = float(g('backup_speed').value)
        self.backup_timeout = float(g('backup_timeout').value)
        self.backup_max_attempts = int(g('backup_max_attempts').value)
        self.contact_escape_enabled = as_bool(g('contact_escape_enabled').value)
        self.contact_escape_distance = float(g('contact_escape_distance').value)
        self.contact_escape_speed = float(g('contact_escape_speed').value)
        if not (0 < self.contact_escape_distance <= .20
                and 0 < self.contact_escape_speed <= .05):
            raise ValueError('接触退出参数须为距离(0,0.20]米、速度(0,0.05]米/秒')
        self.escape_scan = None
        self.escape_scans = deque(maxlen=24)
        self.escape_free_history = RecentFreeScans(ttl=30.)
        self.escape_costmap = None
        self.escape_footprint = None
        self.escape_footprints = deque(maxlen=8)
        self.escape_other_active = {'nav': False, 'backup': False}
        self.escape_start = None
        self.escape_best = 0.0
        self.escape_progress_at = 0.0
        self.escape_reason = ''
        self.escape_stop_until = 0.0
        if not (0 < self.backup_distance <= 0.35
                and 0 < self.backup_speed <= 0.10
                and self.backup_timeout > 0 and self.backup_max_attempts > 0):
            raise ValueError('倒退参数无效：距离(0,0.35]、速度(0,0.10]、超时和次数须为正')
        self.backup_phase = None
        self.backup_context = 'patrol'
        self.backup_handle = None
        self.backup_request = None
        self.backup_attempts = 0  # 连续脱困尝试次数，倒退成功后清零
        self.backup_deadline = 0.0
        self.scan_received_at = None
        self.backup_skip = set()  # 本条路线内永久跳过，避免下一圈再次撞同一点
        self.map_topic = g('map_topic').value
        self.clearance = float(g('clearance').value)
        self.spacing = float(g('spacing').value)
        self.min_points = int(g('min_points').value)
        self.loops = int(g('loops').value)
        self.max_points = int(g('max_points').value)
        self.reach_radius = float(g('reach_radius').value)
        self.nav_goal_tolerance = float(g('nav_goal_tolerance').value)
        self.skip_near = float(g('skip_near').value)
        self.min_goal_dist = float(g('min_goal_dist').value)
        self.goal_timeout = float(g('goal_timeout').value)
        self.stall_timeout = float(g('stall_timeout').value)
        self.max_stuck_streak = int(g('max_stuck_streak').value)
        self.stall_dist = float(g('stall_dist').value)
        self.fail_cooldown = float(g('fail_cooldown').value)
        self.cancel_settle = float(g('cancel_settle').value)
        self.empty_loop_cooldown = float(g('empty_loop_cooldown').value)
        self.max_fails = int(g('max_fails').value)
        self.dry_run = as_bool(g('dry_run').value)
        self.hazard_topic = g('hazard_topic').value
        self.hazard_radius = float(g('hazard_radius').value)
        self.hazard_max_nodes = int(g('hazard_max_nodes').value)
        self.replan_on_fail = as_bool(g('replan_on_fail').value)
        self.replan_cooldown = float(g('replan_cooldown').value)
        self.anomaly_topic = g('anomaly_topic').value
        self.inspect_enabled = as_bool(g('inspect_enabled').value)
        self.inspect_dist = float(g('inspect_dist').value)
        self.inspect_min_dist = float(g('inspect_min_dist').value)
        self.inspect_fail_cooldown = float(g('inspect_fail_cooldown').value)
        self.inspect_search_timeout = float(g('inspect_search_timeout').value)
        self.inspect_candidate_clearance = float(g('inspect_candidate_clearance').value)
        if min(self.inspect_fail_cooldown, self.inspect_search_timeout, self.inspect_candidate_clearance) <= 0:
            raise ValueError('观察冷却、规划超时和候选净空须为正')
        self.inspect_failures = []
        self.inspect_candidates = []
        self.inspect_search_seq = 0
        self.inspect_plan_handle = None
        self.inspect_plan_request = None
        self.inspect_search_deadline = 0.0
        self.semantic_radius = float(g('semantic_radius').value)
        self.publish_semantic_map = bool(g('publish_semantic_map').value)
        self.semantic_ttl = float(g('semantic_ttl').value)
        if self.inspect_dist < self.inspect_min_dist + 0.30:
            raise ValueError('inspect_dist须至少比inspect_min_dist大0.30m，给导航位置容差留余量')
        self.registry = SemanticRegistry(g('semantic_file').value)
        self.object_lifecycle = ObjectLifecycle(self.registry,
            remove_frames=int(g('remove_confirm_frames').value),
            remove_seconds=float(g('remove_confirm_seconds').value),
            move_frames=int(g('move_confirm_frames').value))
        self.review_queue = []
        self.blocked_import_file = g('exploration_blocked_file').value
        self.blind_stall_timeout = float(g('blind_stall_timeout').value)
        self.motion_cmd = (0.0, -math.inf)
        self.blind_watch_pose = None
        self.blind_watch_time = time.monotonic()
        self.robot_tf_age = math.inf
        self.route_probe_seq = 0
        self.route_probe_pending = False
        self.route_probe_handle = None
        self.route_probe_request = None
        self.route_probe_deadline = 0.0
        self.semantic_object = None
        self.inspection_votes = None
        self.semantic_replan_pending = False
        self.semantic_replan_urgent = False
        self.inspect_duration = float(g('inspect_duration').value)
        self.anomaly_timeout = float(g('anomaly_timeout').value)
        self.track_radius = float(g('track_radius').value)
        self.inspected_ttl = float(g('inspected_ttl').value)
        self.coverage_check = as_bool(g('coverage_check').value)
        self.coverage_min = float(g('coverage_min').value)
        self.start_delay = float(g('start_delay').value)

        # ---------------- 状态 ----------------
        self.map_msg = None
        self.waypoints = []        # [(x, y, yaw)]
        self.fails = {}            # idx -> 失败次数
        self.shuttle = False       # True = 往复巡视（窄场地，走不成圈）
        self.shuttle_axis = 0.0    # 往复长轴朝向（回程靠 Nav2 倒车）
        self.hazards = []          # watchdog 标记的危险点 [(x, y)]
        self.last_replan = 0.0
        self.last_replan_key = None
        self.anomaly = None        # (x, y) 待查看的异物
        self.anomaly_seen = 0.0
        self.inspected = []        # [(x, y, t)] 已经去看过的异物
        self.inspect_state = None  # None / SELECTING / GOING / WAIT
        self.inspect_until = 0.0
        self.inspect_resume_wait = 2.0
        self.reached_this_loop = 0  # 本圈成功到达的航点数
        self.idx = 0
        self.loop_count = 0
        self.loop_started = self._now()
        self.state = 'WAIT_MAP'    # WAIT_MAP / WAIT_TF / PLANNING / NAV / DONE
        self.goal_handle = None
        self.goal_request = None
        self.goal_start = 0.0
        self.last_pose = None      # 上次记录的位姿
        self.last_move_time = 0.0  # 最后一次「真的动了」的时刻
        self.goal_seq = 0          # 目标序号，用来丢弃过期回调
        self.current_goal_has_path = False
        self.current_goal_target = None
        self.current_goal_stamp = 0.0
        self.canceling = False     # 取消请求还在路上
        self.recovery_cancel_seq = None
        self.recovery_cancel_deadline = 0.0
        self.stuck_streak = 0      # 连续卡住次数
        self.wait_until = 0.0
        self._last_pub = 0.0

        self.buf = tf2_ros.Buffer(rclpy.duration.Duration(seconds=20))
        tf2_ros.TransformListener(self.buf, self)

        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, self.map_topic, self._map_cb, qos)
        if self.hazard_topic:
            self.create_subscription(PointCloud2, self.hazard_topic,
                                     self._hazard_cb, 10)
        if self.anomaly_topic:
            self.create_subscription(PoseStamped, self.anomaly_topic,
                                     self._anomaly_cb, 10)

        self.state_pub = self.create_publisher(String, g('state_topic').value, 10)
        self.marker_pub = self.create_publisher(
            MarkerArray, g('marker_topic').value, 1)
        self.ac = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.inspect_plan_ac = ActionClient(self, ComputePathToPose, 'compute_path_to_pose')
        self.semantic_pub = self.create_publisher(String, '/semantic_objects', qos)
        self.semantic_marker_pub = self.create_publisher(MarkerArray, '/semantic_markers', qos)
        self.semantic_map_pub = self.create_publisher(OccupancyGrid, '/semantic_map', qos)
        self.object_event_pub = self.create_publisher(String, '/object_events', 10)
        self.create_subscription(String, '/object_updates', self._object_updates_cb, 10)
        self.inspection_pub = self.create_publisher(String, '/inspection_result', 10)
        self.create_subscription(String, '/target_detection', self._detection_cb, 10)
        self.create_subscription(Path, '/plan', self._plan_evidence_cb, 10)
        self.create_subscription(Twist, '/cmd_vel', self._motion_command_cb, 10)
        self.create_subscription(String, '/semantic_observation', self._semantic_observation_cb, 10)
        self.create_timer(1.0, self._publish_semantics)
        self.backup_ac = ActionClient(self, BackUp, 'backup')
        self.escape_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.attack = PatrolAttack(self)
        self.create_subscription(OccupancyGrid, '/local_costmap/costmap',
                                 self._escape_costmap_cb, qos)
        self.create_subscription(PolygonStamped, '/local_costmap/published_footprint',
                                 self._escape_footprint_cb, 10)
        for name, topic in [('nav', '/navigate_to_pose/_action/status'),
                            ('backup', '/backup/_action/status')]:
            self.create_subscription(GoalStatusArray, topic,
                                     lambda msg, key=name: self._escape_status_cb(msg, key), qos)
        self.create_subscription(LaserScan, '/scan', self._backup_scan_cb,
                                 qos_profile_sensor_data)
        self.backup_timer = self.create_timer(0.1, self._backup_tick)
        self.create_timer(0.1, self._escape_record_history)

        self.timer = self.create_timer(0.5, self._tick)

        self.get_logger().info(
            '巡视规划器就绪 | 净距%.2fm 间距%.2fm 上限%d点 圈数%s | dry_run=%s'
            % (self.clearance, self.spacing, self.max_points,
               '无限' if self.loops == 0 else str(self.loops), self.dry_run))
        self.get_logger().info('等待 /map 和 map->base_footprint TF ...')
        if self.backup_force:
            self.get_logger().warn('直接定时倒退已启用：不检查后方障碍/雷达盲区；按速度和时长执行，不确认实际位移')

    # ================================================================ 回调
    def _map_cb(self, msg: OccupancyGrid):
        self.map_msg = msg
        if self.blocked_import_file:
            from pathlib import Path as FilePath
            filename = self.blocked_import_file
            self.blocked_import_file = ''  # 导入一次；不自动信任其他建图会话
            try:
                data = json.loads(FilePath(filename).read_text(encoding='utf-8'))
                count = self.registry.import_blocked(data)
                self.get_logger().warn('导入 %d 个疑似受阻区；请确认这些记录与当前地图坐标一致' % count)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.get_logger().error('导入受阻记录失败：%s' % exc)

    def _anomaly_cb(self, msg: PoseStamped):
        if msg.header.frame_id != 'map':
            return
        ax, ay = msg.pose.position.x, msg.pose.position.y
        if not math.isfinite(ax) or not math.isfinite(ay):
            return
        obj = self.registry.observe(ax, ay, self._now())
        if (not self.inspect_enabled or self.inspect_state is not None
                or self.anomaly is not None or self.backup_phase is not None):
            return
        ax = msg.pose.position.x
        ay = msg.pose.position.y
        now = self._now()
        self.inspect_failures = [(x, y, t) for x, y, t in self.inspect_failures
                                 if now-t < self.inspect_fail_cooldown]
        if any(math.hypot(ax-x, ay-y) <= self.track_radius for x, y, t in self.inspect_failures):
            return
        for (ix, iy, it) in self.inspected:
            if (math.hypot(ax - ix, ay - iy) <= self.track_radius
                    and now - it < self.inspected_ttl):
                return              # 这个位置刚看过，别反复折腾
        self.anomaly = (ax, ay)
        self.semantic_object = obj
        self.anomaly_seen = now
        self.get_logger().info(
            '收到异物 map(%.2f, %.2f)，准备过去查看'
            % (self.anomaly[0], self.anomaly[1]))

    def _hazard_cb(self, msg: PointCloud2):
        try:
            pts = list(point_cloud2.read_points(msg, field_names=('x', 'y'),
                                                skip_nans=True))
        except Exception:
            return
        n0 = len(self.hazards)
        self.hazards = [(float(p[0]), float(p[1])) for p in pts]
        if len(self.hazards) != n0:
            self.get_logger().info('收到 %d 个危险点' % len(self.hazards))

    # ================================================================ 主循环
    def _tick(self):
        if self.attack.active or self.attack.pending or self.attack.halted:
            self.attack.tick()
            self._publish_state()
            return
        if self.state == 'WAIT_MAP':
            if self.map_msg is not None:
                self.state = 'WAIT_TF'
                self.get_logger().info(
                    '收到地图 %dx%d，等待定位 ...'
                    % (self.map_msg.info.width, self.map_msg.info.height))
            return

        if self.state == 'WAIT_TF':
            pose = self._robot_pose()
            if pose is None:
                return
            self.get_logger().info(
                '定位就绪，机器人在 (%.2f, %.2f)' % (pose[0], pose[1]))
            self.state = 'PLANNING'
            self._plan(pose)
            return

        if self.state == 'PLANNING':
            if self.dry_run:
                self.state = 'DONE'
                return
            if not self.ac.server_is_ready():
                self.get_logger().info('等待 navigate_to_pose action ...')
                return
            self.state = 'NAV'
            self.wait_until = self._now() + self.start_delay
            self.loop_started = self.wait_until
            self.get_logger().info('%d 个航点已规划，%.1fs 后开始巡视'
                                   % (len(self.waypoints), self.start_delay))
            return

        if self.state == 'NAV':
            self._nav_tick()
            return

        if self.state in ('DONE', 'BLOCKED'):
            self._publish_state()

    # ================================================================ 规划
    def _plan(self, robot_pose):
        m = self.map_msg
        info = m.info
        w, h, res = info.width, info.height, info.resolution
        ox, oy = info.origin.position.x, info.origin.position.y

        arr = np.array(m.data, dtype=np.int16).reshape(h, w)
        free = (arr == 0)
        occ = (arr > 65)

        # 动态对象只覆盖本次规划副本，不修改冻结地图或AMCL定位依据。
        # 过期/重启后待复核的记录不作为当前占用事实。
        yy, xx = np.ogrid[:h, :w]
        for obj in self.registry.objects:
            if object_active(obj):
                radius = obj.get('planning_radius', self.semantic_radius)
                occ |= ((ox+(xx+0.5)*res-obj['x'])**2
                        + (oy+(yy+0.5)*res-obj['y'])**2 <= radius**2)
        free &= ~occ

        # ② 侵蚀：距障碍 < clearance 的自由格剔除
        if self.clearance > 0 and occ.any():
            rad = int(math.ceil(self.clearance / res))
            offs = [(dx, dy)
                    for dy in range(-rad, rad + 1)
                    for dx in range(-rad, rad + 1)
                    if dx * dx + dy * dy <= rad * rad]
            blocked = np.zeros((h, w), dtype=bool)
            ys, xs = np.where(occ)
            for dx, dy in offs:
                ny, nx = ys + dy, xs + dx
                ok = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
                blocked[ny[ok], nx[ok]] = True
            free &= ~blocked

        # watchdog 标记过的危险点按 hazard_radius 膨胀成障碍。
        # 一次卡死会沿前方扇形打几十个点，先聚类成簇中心再膨胀，
        # 并保证挖掉的空间不超过原来的 40%（否则说明标错了，直接弃用）。
        if self.hazards:
            nodes = []
            for hx, hy in self.hazards:
                for c in nodes:
                    if math.hypot(hx - c[0], hy - c[1]) < self.hazard_radius:
                        c[2] += 1
                        c[0] += (hx - c[0]) / c[2]
                        c[1] += (hy - c[1]) / c[2]
                        break
                else:
                    nodes.append([hx, hy, 1])
            nodes.sort(key=lambda c: -c[2])
            nodes = nodes[:self.hazard_max_nodes]

            backup = free.copy()
            free0 = int(free.sum())
            hr = int(math.ceil(max(self.hazard_radius, self.clearance) / res))
            for hx, hy, _cnt in nodes:
                hgx, hgy = int((hx - ox) / res), int((hy - oy) / res)
                for dy in range(-hr, hr + 1):
                    for dx in range(-hr, hr + 1):
                        if dx * dx + dy * dy > hr * hr:
                            continue
                        nx, ny = hgx + dx, hgy + dy
                        if 0 <= nx < w and 0 <= ny < h:
                            free[ny, nx] = False
            free1 = int(free.sum())
            if free0 > 0 and free1 < free0 * 0.6:
                free = backup
                self.get_logger().warn(
                    '危险点 %d 个聚成 %d 簇，会把可通行区挖掉 %.0f%%，'
                    '本次忽略危险点（检查 watchdog 的 mark_min/mark_max）'
                    % (len(self.hazards), len(nodes),
                       100.0 * (1 - free1 / float(free0))))
            else:
                self.get_logger().info(
                    '危险点 %d 个聚成 %d 簇 -> 可通行区 %d -> %d 格'
                    % (len(self.hazards), len(nodes), free0, free1))

        free = free.reshape(-1)

        # ③ 只保留与机器人连通的区域（4 邻接 BFS）
        start = self._world_to_idx(robot_pose[0], robot_pose[1], w, h, res, ox, oy)
        if start is None or not free[start]:
            start = self._nearest_free(free, w, h, start)
        if start is None:
            self.get_logger().error('机器人位置不在自由区，无法规划')
            self.state = 'DONE'
            return

        reach = bytearray(len(free))
        dq = deque([start])
        reach[start] = 1
        while dq:
            i = dq.popleft()
            cx, cy = i % w, i // w
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h:
                    j = ny * w + nx
                    if free[j] and not reach[j]:
                        reach[j] = 1
                        dq.append(j)

        n_reach = sum(reach)
        self.get_logger().info('自由格 %d → 连通可走 %d'
                               % (int(free.sum()), n_reach))
        if n_reach == 0:
            self.get_logger().error('没有可达的自由格')
            self.state = 'DONE'
            return

        def _adiff(a, b):
            return abs(math.atan2(math.sin(a - b), math.cos(a - b)))

        def _norm(a):
            return math.atan2(math.sin(a), math.cos(a))

        def _los_ok(p, q, tol=0.30):
            """两点连线是否大致可走。

            侵蚀后区域边界是栅格锯齿，直线必然擦到边角；若要求 100% 命中，
            正常可达的相邻点也会被误杀。所以允许 tol 比例的采样点落在区外。
            """
            d = math.hypot(q[0] - p[0], q[1] - p[1])
            steps = max(4, int(d / (res * 0.5)))
            bad = 0
            for t_i in range(steps + 1):
                t = t_i / float(steps)
                gx = int((p[0] + (q[0] - p[0]) * t - ox) / res)
                gy = int((p[1] + (q[1] - p[1]) * t - oy) / res)
                if not (0 <= gx < w and 0 <= gy < h) or not reach[gy * w + gx]:
                    bad += 1
            return bad <= max(1, int(steps * tol))

        # 所有连通格的世界坐标（往复兜底模式要用）
        rm = np.frombuffer(reach, dtype=np.uint8).reshape(h, w)
        ys, xs = np.where(rm != 0)
        wx = ox + (xs + 0.5) * res
        wy = oy + (ys + 0.5) * res

        # ④ Moore 邻域沿可通行区外边界走一圈
        #    极角扇区分箱只在近似凸的区域成立；宿舍是 L 形 + 家具 + 桌腿，
        #    实测 36 个扇区里有 22 个相邻点连线穿障碍。边界追踪对任意形状都成立，
        #    且相邻格天然连通，不会再出现「不可直达」。
        #    （阿克曼 |wz| <= |vx|/0.35、最小转弯半径 0.35m，窄场地画不出掉头，
        #      所以航点必须沿边界单调绕行，不能按最近邻把散点连起来。）
        contour = self._trace_outer(reach, w, h)
        self.get_logger().info(
            '边界追踪：%d 格（连通 %d 格 = %.2f m2）'
            % (len(contour), n_reach, n_reach * res * res))
        if len(contour) < 8:
            self.get_logger().error(
                '可通行区太小（连通 %d 格），追踪不出边界' % n_reach)
            self.state = 'DONE'
            return

        pts = [(ox + (cx + 0.5) * res, oy + (cy + 0.5) * res)
               for cx, cy in contour]
        m = len(pts)
        perim = sum(math.hypot(pts[i][0] - pts[i - 1][0],
                               pts[i][1] - pts[i - 1][1]) for i in range(m))

        # ⑤ 沿轮廓按弧长取点，间隔 >= spacing
        #    按弧长取点意味着相邻航点之间「贴着墙走」，不会切角穿进障碍。
        #    这里不做直线可达性检查：航点本来就按轮廓顺序排，两点之间 Nav2
        #    会沿可通行区自己规划；反而加了检查会在窄带里把整圈的点全丢掉。
        step_len = max(self.spacing, perim / float(max(1, self.max_points)))

        # 起点要同时满足两条：
        #   1) 离车 >= skip_near（否则起步就判到达）
        #   2) 落在车头前方 ±100 度内 —— 起点在后方时阿克曼得掉头，
        #      而 vx=0 时 |wz|=0，掉头做不出来，Nav2 就卡在原地直到超时
        def _dist(i):
            return math.hypot(pts[i][0] - robot_pose[0],
                              pts[i][1] - robot_pose[1])

        def _front(i):
            b = math.atan2(pts[i][1] - robot_pose[1],
                           pts[i][0] - robot_pose[0])
            return _adiff(b, robot_pose[2]) <= math.radians(100.0)

        far_enough = [i for i in range(m) if _dist(i) >= self.skip_near]
        if not far_enough:
            far_enough = list(range(m))
        i0 = min(far_enough, key=_dist)

        # 起点在车后方也没关系：Nav2 用 REEDS_SHEPP，能规划倒车路径。
        # 但目标 yaw 必须给「车头朝向」，否则等于逼它掉头（vx=0 时转不动）。
        start_back = not _front(i0)
        if start_back:
            b = math.atan2(pts[i0][1] - robot_pose[1],
                           pts[i0][0] - robot_pose[0])
            self.get_logger().info(
                '起点在车后方（方位 %.0f 度，车头 %.0f 度），保持车头朝向倒车接入'
                % (math.degrees(b), math.degrees(robot_pose[2])))
        order = [(i0 + k) % m for k in range(m)]

        walk = [pts[order[0]]]
        acc = 0.0
        for k in range(1, m):
            acc += math.hypot(pts[order[k]][0] - pts[order[k - 1]][0],
                              pts[order[k]][1] - pts[order[k - 1]][1])
            if acc >= step_len:
                walk.append(pts[order[k]])
                acc = 0.0

        self.get_logger().info(
            '周长 %.2f m，弧长间隔 %.2f m -> %d 个航点'
            % (perim, step_len, len(walk)))

        # ⑦ 点太少说明空间太窄，成不了圈 → 沿长轴往复
        #    阿克曼掉头横向要净宽约 1.1m，窄带里画不出来；但正向走一趟、
        #    倒车退回来是完全可以的，巡视观感也不差。
        if len(walk) < 5:
            self.get_logger().warn(
                '只取到 %d 个可用轮廓点（连通 %d 格 = %.2f m2），'
                '空间太窄走不成圈，改为沿长轴往复'
                % (len(walk), n_reach, n_reach * res * res))
            sw = self._shuttle_walk(wx, wy, robot_pose, _los_ok)
            if not sw:
                far_i = int(np.argmax((wx - robot_pose[0]) ** 2
                                      + (wy - robot_pose[1]) ** 2))
                sw = [(float(wx[far_i]), float(wy[far_i]))]
                self.get_logger().warn('长轴也走不通，退化为最远单点往返')
            walk = sw
            self.shuttle = True
        if not walk:
            self.get_logger().error('规划不到航点')
            self.state = 'DONE'
            return

        # Separate arrival disks; otherwise a stationary robot may satisfy both
        # ends of a short shuttle and report a complete loop every second.
        gap = 2*max(self.reach_radius, self.nav_goal_tolerance)+.05
        separated = separate_waypoints(walk, gap, self.shuttle)
        if len(separated) != len(walk):
            self.get_logger().info('过滤过近航点：%d → %d，最小间距%.2fm' % (len(walk), len(separated), gap))
        walk = separated

        # ⑧ 生成航点朝向
        self.waypoints = []
        if self.shuttle:
            # 往复模式：yaw 全部朝同一侧，回程由 Nav2 自动走倒车，不用掉头
            for (x, y) in walk:
                self.waypoints.append((x, y, self.shuttle_axis))
            self.get_logger().info(
                '往复方向 %+.0f 度：去程正向、回程倒车（%d 个点）'
                % (math.degrees(self.shuttle_axis), len(walk)))
        else:
            # yaw 取「来路方向」而不是「去路方向」或角平分线。
            # 阿克曼 |wz| <= |vx|/0.35，vx=0 时转向完全归零 —— 它没法原地转头。
            # 若目标 yaw 和来路差 45 度以上，Nav2 会尝试先转头，车转不动、
            # 位置不变，10 秒后被 progress_checker 判「没有进展」直接 ABORTED。
            # 取来向则车直着开过去，到达时朝向本就满足 yaw_goal_tolerance。
            n = len(walk)
            for i, (x, y) in enumerate(walk):
                if i == 0 and start_back:
                    # 后方起点：保持车头朝向，交给 REEDS_SHEPP 决定前进/倒车
                    yaw = robot_pose[2]
                else:
                    px, py = walk[i - 1] if i else (robot_pose[0],
                                                    robot_pose[1])
                    yaw = math.atan2(y - py, x - px)
                self.waypoints.append((x, y, _norm(yaw)))

        total = sum(
            math.hypot(self.waypoints[i][0] - (self.waypoints[i - 1][0]
                                               if i else robot_pose[0]),
                       self.waypoints[i][1] - (self.waypoints[i - 1][1]
                                               if i else robot_pose[1]))
            for i in range(len(self.waypoints)))

        self.get_logger().info(
            '规划完成：%d 个航点，总长约 %.1f m'
            % (len(self.waypoints), total))
        for i, (x, y, yaw) in enumerate(self.waypoints):
            self.get_logger().info(
                '  #%d  (%.2f, %.2f)  yaw %+.0f°'
                % (i, x, y, math.degrees(yaw)))

        self._report_coverage([(wp[0], wp[1]) for wp in self.waypoints],
                              reach, occ, w, h, ox, oy, res)
        self._publish_markers()

    # ================================================================ 执行
    def _nav_tick(self):
        now = self._now()

        if self.route_probe_pending:
            if time.monotonic() > self.route_probe_deadline:
                self.route_probe_seq += 1
                self.route_probe_pending = False
                if self.route_probe_handle is not None:
                    self.route_probe_handle.cancel_goal_async()
                self._fail('route_check_timeout')
            self._publish_state()
            return

        if self.backup_phase is not None:
            self._publish_state()
            return

        if self.state == 'BLOCKED':
            # 车被物理卡住，继续发目标毫无意义
            self._publish_state()
            return

        if self.canceling:
            if (getattr(self, 'recovery_cancel_seq', None) is not None
                    and time.monotonic() > self.recovery_cancel_deadline):
                self.recovery_cancel_seq = None
                self.goal_seq += 1
                self.goal_handle = None
                self.canceling = False
                self._backup_block('卡住目标取消后未收到导航终态，暂停倒退')
            self._publish_state()
            return

        if len(self.waypoints) == 0:
            self.state = 'DONE'
            return

        if self.inspect_state == 'SELECTING':
            if time.monotonic() > self.inspect_search_deadline:
                if self.inspect_plan_handle is not None:
                    self.inspect_plan_handle.cancel_goal_async()
                self._inspection_failed('候选路径验证超时')
            self._publish_state()
            return

        # ---- 异物拖住的「停车识别」阶段 ----
        if self.inspect_state == 'WAIT':
            if now >= self.inspect_until:
                self._finish_inspection(now)
                if self.anomaly is not None:
                    self.inspected.append(
                        (self.anomaly[0], self.anomaly[1], now))
                    self.inspected = [v for v in self.inspected
                                      if now - v[2] < self.inspected_ttl]
                self.get_logger().info('识别窗口结束，恢复巡视')
                self.inspect_state = None
                self.anomaly = None
                self.wait_until = now + self.inspect_resume_wait
            else:
                self._publish_state()
                return

        if (self.semantic_replan_pending and self.goal_handle is None
                and not self.canceling and now >= self.wait_until
                and (getattr(self, 'semantic_replan_urgent', False)
                     or now-self.last_replan >= self.replan_cooldown)):
            if getattr(self, 'semantic_replan_urgent', False):
                self._replan(force=True)
            else:
                self._replan()
            return

        if self.anomaly is None and self.inspect_state is None and self.goal_handle is None:
            while self.review_queue:
                ident = self.review_queue.pop(0)
                obj = next((o for o in self.registry.objects if o['id'] == ident), None)
                if obj is not None and obj['state'] == 'needs_review':
                    self.anomaly, self.semantic_object = (obj['x'], obj['y']), obj
                    self.anomaly_seen = now
                    self.get_logger().info('对象 #%d 移动后重新观察识别' % ident)
                    break

        # ---- 有待查看的异物，且当前没在导航 ----
        if (self.anomaly is not None and self.inspect_state is None
                and self.goal_handle is None and now >= self.wait_until):
            if now - self.anomaly_seen > self.anomaly_timeout:
                self.get_logger().info('异物信息已过期，忽略')
                self.anomaly = None
            else:
                self._start_inspect(now)
                return

        if self.goal_handle is None:
            if self.canceling:
                self._publish_state()   # 等 Nav2 回话，别急着发新目标
                return
            if now < self.wait_until:
                self._publish_state()
                return
            if self.idx >= len(self.waypoints):
                if now-getattr(self, 'loop_started', now) < 5.0:
                    self.idx = 0
                    self.reached_this_loop = 0
                    self.wait_until = now+max(5., self.empty_loop_cooldown)
                    self.loop_started = self.wait_until
                    self.get_logger().warn('航点短时间内全部结束，不计巡视圈数；冷却后重试，避免原地空转')
                    return
                self.loop_count += 1
                self.loop_started = now
                if self.loops and self.loop_count >= self.loops:
                    self.get_logger().info('完成 %d 圈巡视' % self.loop_count)
                    self.state = 'DONE'
                    self._publish_state()
                    return
                self.idx = 0
                self.fails.clear()          # 新一圈重新给每个点机会
                if self.reached_this_loop == 0 and self.waypoints:
                    # 整圈一个点都没到达（Nav2 一直规划失败），别空转
                    self.get_logger().warn(
                        '第 %d 圈没有任何航点成功，冷却 %.0fs 后重试'
                        % (self.loop_count, self.empty_loop_cooldown))
                    self.wait_until = now + self.empty_loop_cooldown
                else:
                    self.get_logger().info('开始第 %d 圈' % (self.loop_count + 1))
                self.reached_this_loop = 0

            self._send_goal(self.idx)
            return

        # 停滞检测：跟踪「最后一次真的移动」的时刻，跟出发位姿无关。
        # 原来的实现依赖 _dispatch 时取到的位姿，TF lookup 一超时就整段跳过，
        # 结果卡满 goal_timeout(90s) 才放弃。
        pose = self._robot_pose()
        if self._blind_blocked(pose):
            try:
                self.registry.mark_blocked(pose, self.motion_cmd[0], self._now())
            except OSError as exc:
                self.get_logger().error('受阻记录写入失败：%s' % exc)
            self.semantic_replan_pending = True
            self.get_logger().warn('持续有行驶指令但位移不足，已记录巡航避让区；取消并跳过目标')
            self._cancel_for_backup('持续有行驶指令但位移不足')
            return
        if pose is not None:
            if (self.last_pose is None
                    or math.hypot(pose[0] - self.last_pose[0],
                                  pose[1] - self.last_pose[1]) >= self.stall_dist):
                self.last_pose = pose
                self.last_move_time = now
        if (self.stall_timeout > 0
                and now - self.last_move_time > self.stall_timeout):
            self.get_logger().warn(
                '航点 #%d 卡住：%.0fs 没有有效位移（< %.2fm），放弃该点'
                % (self.idx, now - self.last_move_time, self.stall_dist))
            self._cancel_for_backup('巡航目标持续没有有效位移')
            return

        # 超时保护
        if now - self.goal_start > self.goal_timeout:
            self.get_logger().warn('航点 #%d 超时 %.0fs，放弃'
                                   % (self.idx, self.goal_timeout))
            self._abort_goal()
            return

        self._publish_state()

    def _motion_command_cb(self, msg):
        if self.backup_phase == 'ESCAPE' and (msg.linear.x > .001
                or abs(msg.angular.z) > .01 or msg.linear.x < -self.contact_escape_speed-.01):
            self._backup_block('退出期间收到冲突运动指令')
        old = self.motion_cmd[0]
        self.motion_cmd = (msg.linear.x, time.monotonic())
        if old*msg.linear.x < 0:
            self.blind_watch_pose = None

    def _blind_blocked(self, pose):
        now = time.monotonic()
        velocity, stamp = self.motion_cmd
        if (self.blind_stall_timeout <= 0 or pose is None
                or self.goal_handle is None or isinstance(self.goal_handle, str)
                or now-stamp > 1.0 or abs(velocity) < .03
                or not 0 <= self.robot_tf_age <= 1.5
                or self.scan_received_at is None or now-self.scan_received_at > 1.5):
            self.blind_watch_pose, self.blind_watch_time = pose, now
            return False
        if (self.blind_watch_pose is None or math.hypot(
                pose[0]-self.blind_watch_pose[0], pose[1]-self.blind_watch_pose[1]) >= .04
                or abs(_norm(pose[2]-self.blind_watch_pose[2])) >= math.radians(10)):
            self.blind_watch_pose, self.blind_watch_time = pose, now
        return now-self.blind_watch_time >= self.blind_stall_timeout

    def _send_goal(self, idx):
        if idx in self.backup_skip:
            self.idx += 1
            return
        x, y, yaw = self.waypoints[idx]
        pose = self._robot_pose()
        if pose is not None:
            d = math.hypot(x - pose[0], y - pose[1])
            if d < self.reach_radius:
                # 已经在容差内，直接算到达。绝不能「跳过」——
                # 跳过会让后续航点变成够不着的大跨度（旧版就栽在这）
                self.get_logger().info(
                    '航点 #%d 距车仅 %.2fm，已在容差内，视为到达'
                    % (idx, d))
                self.reached_this_loop += 1
                self.fails.pop(self.idx, None)
                self.idx += 1
                self.wait_until = self._now()
                return
            if d < self.min_goal_dist:
                # 目标压在车体上，Nav2 规划器会拒（ABORTED），也不该发
                self.get_logger().info(
                    '航点 #%d 距车仅 %.2fm（< %.2fm），跳过'
                    % (idx, d, self.min_goal_dist))
                self.idx += 1
                self.wait_until = self._now()
                return
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position = Point(x=x, y=y, z=0.0)
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)

        self.get_logger().info('前往航点 #%d (%.2f, %.2f)'
                               % (idx, x, y))
        self._dispatch_patrol_checked(goal)

    def _dispatch_patrol_checked(self, goal):
        if not any(o.get('planning_blocked') for o in self.registry.objects):
            self._dispatch(goal)
            return
        if not self.inspect_plan_ac.server_is_ready():
            self._fail('route_planner_unavailable')
            return
        self.route_probe_seq += 1
        seq = self.route_probe_seq
        self.route_probe_pending = True
        self.route_probe_deadline = time.monotonic()+10.0
        request = ComputePathToPose.Goal()
        request.goal, request.planner_id, request.use_start = goal.pose, 'GridBased', False
        try:
            self.route_probe_request = self.inspect_plan_ac.send_goal_async(request)
            self.route_probe_request.add_done_callback(lambda f: self._route_probe_accepted(f, seq, goal))
        except Exception as exc:
            self.route_probe_pending = False
            self.get_logger().warn('发送巡视路径检查失败：%s' % exc)
            self._fail('route_check_error')

    def _route_probe_accepted(self, future, seq, goal):
        try:
            handle = future.result()
            if seq != self.route_probe_seq or not self.route_probe_pending:
                if handle.accepted:
                    handle.cancel_goal_async()
                return
            if not handle.accepted:
                self.route_probe_pending = False
                self._fail('route_check_rejected')
                return
            self.route_probe_handle = handle
            handle.get_result_async().add_done_callback(lambda f: self._route_probe_done(f, seq, goal))
        except Exception as exc:
            if seq == self.route_probe_seq:
                self.route_probe_pending = False
                self.get_logger().warn('巡视路径检查失败：%s' % exc)
                self._fail('route_check_error')

    def _route_probe_done(self, future, seq, goal):
        if seq != self.route_probe_seq or not self.route_probe_pending:
            return
        self.route_probe_pending = False
        self.route_probe_handle = None
        try:
            result = future.result()
            path = result.result.path
            points = [(p.pose.position.x, p.pose.position.y) for p in path.poses]
            if (time.monotonic() > self.route_probe_deadline or result.status != 4
                    or path.header.frame_id != 'map' or len(points) < 2
                    or math.hypot(points[-1][0]-goal.pose.pose.position.x,
                                  points[-1][1]-goal.pose.pose.position.y) > .30):
                self._fail('route_check_failed')
                return
            if path_crosses_blocked(self.registry.objects, points):
                self.get_logger().warn('巡视路径穿过已记录受阻区，本次不执行该路径')
                self._fail('blocked_route')
                return
            goal.pose.header.stamp = self.get_clock().now().to_msg()
            self._dispatch(goal)
        except Exception as exc:
            self.get_logger().warn('巡视路径结果异常：%s' % exc)
            self._fail('route_check_error')

    def _semantic_observation_cb(self, msg):
        try:
            obs = json.loads(msg.data)
            now = self._now()
            if obs['frame_id'] != 'map' or not 0 <= now-float(obs['stamp']) <= 2.0:
                return
            for obj in self.registry.objects:
                if (obj['id'] == obs['object_id'] and obj['state'] == 'confirmed'
                        and math.hypot(float(obs['x'])-obj['x'], float(obs['y'])-obj['y']) <= 0.30):
                    # Renew visibility, not identity confirmation or fixed position.
                    obj['last_seen'] = max(obj['last_seen'], float(obs['stamp']))
                    break
        except (ValueError, TypeError, KeyError, OverflowError):
            return

    def _object_updates_cb(self, msg):
        try:
            events = self.object_lifecycle.apply(json.loads(msg.data), self._now())
        except (ValueError, TypeError, KeyError, OverflowError, OSError) as exc:
            self.get_logger().warn('动态对象更新未完成：%s' % exc)
            return
        for event in events:
            self.object_event_pub.publish(String(data=json.dumps(event)))
            self.get_logger().info('动态对象 #%d：%s map(%.2f, %.2f)'
                % (event['object_id'], event['event'], event['x'], event['y']))
            if event.get('removal_evidence'):
                evidence = event['removal_evidence']
                self.get_logger().info('对象#%d移除证据：扫空%d帧，持续%.1fs，其中支持的无回波%d帧' % (
                    event['object_id'], evidence['free_frames'], evidence['free_seconds'], evidence['no_return_frames']))
            if event.get('affects_planning', True):
                self.semantic_replan_pending = True
            if event['event'] == 'moved_review' and event['object_id'] not in self.review_queue:
                self.review_queue.append(event['object_id'])
        target = self.semantic_object
        if (events and target is not None
                and (target['state'] == 'removed' or self.anomaly is not None
                     and math.dist(self.anomaly, (target['x'], target['y'])) > .20)):
            if self.inspect_state is None:
                if target['state'] == 'removed':
                    self.get_logger().info('待观察对象 #%d 已移除，清除排队观察任务' % target['id'])
                    self.anomaly = None
                    self.semantic_object = None
                    self.inspection_votes = None
                else:
                    self.anomaly = (target['x'], target['y'])
                    self.anomaly_seen = self._now()
            elif self.inspect_state == 'GOING':
                self._abort_goal()
            else:
                if self.inspect_plan_handle is not None:
                    self.inspect_plan_handle.cancel_goal_async()
                self._inspection_failed('对象已移动或移除，本次观察结果作废')
        if events:
            self.review_queue = [ident for ident in self.review_queue if any(
                o['id'] == ident and o['state'] != 'removed' for o in self.registry.objects)]
            self._publish_semantics()
            for event in events:
                self.attack.object_removed(event)

    def _detection_cb(self, msg):
        if hasattr(self, 'attack'):
            self.attack.observe(msg)
        if self.inspect_state != 'WAIT' or self.inspection_votes is None or self.anomaly is None:
            return
        pose = self._robot_pose()
        if pose is None:
            return
        ax, ay = self.anomaly
        delta = _norm(math.atan2(ay-pose[1], ax-pose[0])-pose[2])
        distance = math.hypot(ax-pose[0], ay-pose[1])
        # Assumes the fixed camera optical axis points forward along base x.
        if abs(delta) > math.radians(25) or distance < self.inspect_min_dist:
            return  # 未对准或太近时，不把空检测当成普通障碍物
        try:
            payload = json.loads(msg.data)
            self.inspection_votes.add(payload, self._now(), -math.degrees(delta))
        except (ValueError, TypeError, KeyError, OverflowError):
            return

    def _finish_inspection(self, now):
        label = self.inspection_votes.result() if self.inspection_votes else 'unknown'
        obj = self.semantic_object
        if obj is None or self.anomaly is None:
            return
        if obj['state'] == 'removed' or math.dist(self.anomaly, (obj['x'], obj['y'])) > .20:
            self._inspection_failed('对象已移动或移除，不保存过期识别结果')
            return
        # Position comes from the lidar record, including small stable updates
        # during the window; do not restore an older locked anomaly position.
        try:
            self.registry.confirm(obj, label, now)
        except OSError as exc:
            self.get_logger().error('语义结果已更新到内存，但保存失败：%s' % exc)
        result = dict(object_id=obj['id'], label=label, state=obj['state'],
                      x=obj['x'], y=obj['y'], stamp=now,
                      valid_frames=self.inspection_votes.messages if self.inspection_votes else 0)
        self.inspection_pub.publish(String(data=json.dumps(result)))
        self.get_logger().info('观察结果：对象 #%d = %s，状态 %s，已保存语义记录'
                               % (obj['id'], label, obj['state']))
        if label != 'unknown':
            # 怪兽也是物理障碍。此处只记录和更新路线，不启动旧决策运动模式。
            self.semantic_replan_pending = True
        if label == 'monster' and hasattr(self, 'attack'):
            update_standoff(obj, getattr(getattr(self.attack, 'core', None), 'cfg', {}).get('attack_min_distance', .8))
            self.semantic_replan_urgent = True
            self.attack.start(obj)
        self.inspection_votes = None
        self.semantic_object = None
        self._publish_semantics()

    def _publish_semantics(self):
        now = self._now()
        for obj in self.registry.objects:
            update_standoff(obj, self.attack.core.cfg['attack_min_distance'] if hasattr(self, 'attack') else .8)
            if obj['state'] == 'confirmed' and now-obj['last_seen'] > self.semantic_ttl:
                obj['state'] = 'needs_review'
        try:
            self.registry.save()
        except OSError as exc:
            self.get_logger().error('语义记录保存失败：%s' % exc)
        self.semantic_pub.publish(String(data=json.dumps(
            dict(frame_id='map', stamp=now, objects=self.registry.objects))))
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        colors = {'ultraman': (0.1, 1.0, 0.2), 'monster': (1.0, 0.1, 0.1),
                  'obstacle': (0.3, 0.6, 1.0), 'unknown': (1.0, 0.6, 0.1)}
        for obj in self.registry.objects:
            if obj['state'] == 'removed':
                continue
            for text in (False, True):
                marker = Marker()
                marker.header.frame_id = 'map'
                marker.header.stamp = self.get_clock().now().to_msg()
                marker.ns = 'semantic_text' if text else 'semantic_object'
                marker.id = obj['id']
                marker.type = Marker.TEXT_VIEW_FACING if text else Marker.SPHERE
                marker.action = Marker.ADD
                marker.pose.position = Point(x=float(obj['x']), y=float(obj['y']), z=0.35 if text else 0.1)
                marker.pose.orientation.w = 1.0
                marker.scale.x = marker.scale.y = 0.20
                marker.scale.z = 0.12 if text else 0.20
                marker.color.r, marker.color.g, marker.color.b = colors.get(obj['label'], colors['unknown'])
                marker.color.a = 1.0 if obj['state'] == 'confirmed' else 0.5
                marker.text = '#%d %s [%s]' % (obj['id'], obj['label'], obj['state'])
                check = obj.get('removal_check')
                if text and check:
                    names = {'range_or_blind_zone': '距离/盲区', 'invalid_scan_geometry': '扫描无效',
                        'outside_scan_fov': '视野外', 'invalid_return': '无有效回波', 'occluded': '遮挡',
                        'static_map_not_free': '底图非空闲', 'insufficient_clearance': '扫空余量不足',
                        'too_few_rays': '束数不足', 'surface_returns': '原位有回波',
                        'unique_movement_candidate': '候选移动待确认', 'ambiguous_movement_candidates': '移动关联不明确'}
                    names['supported_no_return'] = '无回波且两侧支持扫空'
                    if now-check['stamp'] > 3.:
                        marker.text += '\n移除证据未更新'
                    elif check['status'] == 'free':
                        marker.text += '\n扫空%d/%d帧 %.1f/%.1fs' % (check['free_frames'],
                            check['required_frames'], check['free_seconds'], check['required_seconds'])
                    else:
                        marker.text += '\n'+ '/'.join(names.get(r, r) for r in check['reason'].split(','))
                if obj.get('source') == 'motion_blocked':
                    marker.color.r, marker.color.g, marker.color.b, marker.color.a = 1.0, 0.5, 0.0, 0.8
                    marker.text = '#%d %s' % (obj['id'], '受阻避让区(推断)' if obj.get('planning_blocked') else '运动异常/待复核')
                markers.markers.append(marker)
        self.semantic_marker_pub.publish(markers)
        if self.map_msg is not None and self.publish_semantic_map:
            msg = OccupancyGrid()
            msg.header.frame_id = 'map'
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.info = self.map_msg.info
            msg.data = overlay(msg.info, self.map_msg.data, navigation_objects(self.registry.objects, now), self.semantic_radius)
            self.semantic_map_pub.publish(msg)

    def _start_inspect(self, now):
        """保持观察距离及车头朝向，不满足条件时通过Nav2调整观察位。"""
        if (self.semantic_object is not None and (self.semantic_object['state'] == 'removed'
                or not any(o['id'] == self.semantic_object['id'] for o in self.registry.objects))):
            self.get_logger().info('待观察对象已不在当前语义地图中，取消观察')
            self.anomaly = None
            self.semantic_object = None
            return
        pose = self._robot_pose()
        if pose is None:
            self.anomaly = None
            return
        ax, ay = self.anomaly
        d = math.hypot(ax - pose[0], ay - pose[1])

        bearing = math.atan2(ay-pose[1], ax-pose[0])
        facing = abs(_norm(bearing-pose[2])) < math.radians(15)
        if self.inspect_min_dist <= d <= self.inspect_dist+0.30 and facing:
            self.get_logger().info(
                '异物距车仅 %.2fm，直接停车识别 %.0fs'
                % (d, self.inspect_duration))
            self.inspect_state = 'WAIT'
            self.inspect_until = now + self.inspect_duration
            self.inspection_votes = InspectionVotes(now)
            return

        self.inspect_candidates = observation_candidates(
            self.map_msg.info, self.map_msg.data, pose, self.anomaly,
            self.inspect_dist, self.inspect_min_dist, self.inspect_candidate_clearance)[:10]
        if not self.inspect_candidates:
            self._inspection_failed('没有通过静态地图净空和视线初筛的观察位')
            return
        if not self.inspect_plan_ac.server_is_ready():
            self._inspection_failed('compute_path_to_pose动作不可用')
            return
        self.inspect_search_seq += 1
        self.inspect_state = 'SELECTING'
        self.inspect_search_deadline = time.monotonic()+self.inspect_search_timeout
        self.get_logger().info('观察位初筛得到 %d 个候选，开始Nav2路径验证' % len(self.inspect_candidates))
        self._next_inspect_candidate(self.inspect_search_seq)

    def _inspection_failed(self, reason, recovering=False):
        self.inspect_search_seq += 1  # 超时后到达的规划回调不得再发导航目标
        now = self._now()
        if self.anomaly is not None:
            self.inspect_failures.append((*self.anomaly, now))
        if self.semantic_object is not None and self.semantic_object.get('state') != 'removed':
            try:
                self.registry.confirm(self.semantic_object, 'unknown', now)
            except OSError as exc:
                self.get_logger().error('保存待复核记录失败：%s' % exc)
        self.get_logger().warn('观察任务放弃：%s；该区域冷却 %.0fs，%s'
                               % (reason, self.inspect_fail_cooldown,
                                  '准备脱困，成功后恢复巡视' if recovering else '继续巡视'))
        self.inspect_state = None
        self.anomaly = None
        self.semantic_object = None
        self.inspection_votes = None
        self.wait_until = max(self.wait_until, now+3.0)

    def _next_inspect_candidate(self, seq):
        if seq != self.inspect_search_seq or self.inspect_state != 'SELECTING':
            return
        if not self.inspect_candidates or time.monotonic() > self.inspect_search_deadline:
            self._inspection_failed('候选均不可达或已超过规划时间预算')
            return
        x, y, yaw = self.inspect_candidates.pop(0)
        self.get_logger().info('验证观察候选 (%.2f, %.2f)，剩余 %d 个'
                               % (x, y, len(self.inspect_candidates)))
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position = Point(x=x, y=y, z=0.0)
        pose.pose.orientation.z = math.sin(yaw/2)
        pose.pose.orientation.w = math.cos(yaw/2)
        request = ComputePathToPose.Goal()
        request.goal = pose
        request.planner_id = 'GridBased'
        request.use_start = False
        try:
            self.inspect_plan_request = self.inspect_plan_ac.send_goal_async(request)
            self.inspect_plan_request.add_done_callback(
                lambda f: self._inspect_plan_accepted(f, seq, pose))
        except Exception as exc:
            self._inspection_failed('发送规划请求失败：%s' % exc)

    def _inspect_plan_accepted(self, fut, seq, pose):
        try:
            handle = fut.result()
            if seq != self.inspect_search_seq or self.inspect_state != 'SELECTING':
                if handle.accepted:
                    handle.cancel_goal_async()
                return
            if not handle.accepted:
                self._inspection_failed('规划服务器拒绝请求')
                return
            self.inspect_plan_handle = handle
            handle.get_result_async().add_done_callback(
                lambda f: self._inspect_plan_done(f, seq, pose))
        except Exception as exc:
            if seq == self.inspect_search_seq:
                self._inspection_failed('规划请求异常：%s' % exc)

    def _inspect_plan_done(self, fut, seq, pose):
        if seq != self.inspect_search_seq or self.inspect_state != 'SELECTING':
            return
        self.inspect_plan_handle = None
        if time.monotonic() > self.inspect_search_deadline:
            self._inspection_failed('候选路径返回时已超过时间预算')
            return
        try:
            response = fut.result()
            path = response.result.path
            if response.status != 4 or len(path.poses) < 2:
                self._next_inspect_candidate(seq)
                return
            end = path.poses[-1].pose
            # Smac may return a tolerance endpoint: verify distance and heading too.
            ax, ay = self.anomaly
            distance = math.hypot(end.position.x-ax, end.position.y-ay)
            q = end.orientation
            yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
            bearing = math.atan2(ay-end.position.y, ax-end.position.x)
            if (path.header.frame_id != 'map'
                    or path_crosses_blocked(self.registry.objects,
                                           [(p.pose.position.x, p.pose.position.y) for p in path.poses])
                    or math.hypot(end.position.x-pose.pose.position.x,
                                  end.position.y-pose.pose.position.y) > 0.30
                    or not self.inspect_min_dist+0.10 <= distance <= self.inspect_dist+0.50
                    or abs(_norm(yaw-bearing)) > math.radians(20)):
                self._next_inspect_candidate(seq)
                return
            self.get_logger().info('候选路径验证通过，前往观察点 (%.2f, %.2f)，期望距离 %.2fm'
                                   % (pose.pose.position.x, pose.pose.position.y,
                                      math.hypot(pose.pose.position.x-ax, pose.pose.position.y-ay)))
            goal = NavigateToPose.Goal()
            pose.header.stamp = self.get_clock().now().to_msg()
            goal.pose = pose
            self.inspect_state = 'GOING'
            self._dispatch(goal)
        except Exception as exc:
            self._inspection_failed('读取候选路径失败：%s' % exc)

    def _plan_evidence_cb(self, msg):
        if (self.goal_handle is None or self.current_goal_target is None
                or msg.header.frame_id != 'map' or len(msg.poses) < 2):
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
        if stamp < self.current_goal_stamp or stamp > self._now() + 1.0:
            return
        end = msg.poses[-1].pose.position
        if math.hypot(end.x-self.current_goal_target[0], end.y-self.current_goal_target[1]) <= 0.30:
            self.current_goal_has_path = True
            if path_crosses_blocked(self.registry.objects, [(p.pose.position.x, p.pose.position.y) for p in msg.poses]):
                self.get_logger().warn('导航路径进入疑似受阻区，取消本次目标')
                self.current_goal_forbidden = True
                if not isinstance(self.goal_handle, str):
                    self._abort_goal()

    def _dispatch(self, goal):
        self.current_goal_forbidden = False
        self.blind_watch_pose = None
        self.blind_watch_time = time.monotonic()
        self.current_goal_has_path = False
        self.current_goal_target = (goal.pose.pose.position.x, goal.pose.pose.position.y)
        self.current_goal_stamp = self._now()
        self.goal_seq += 1
        seq = self.goal_seq
        fut = self.ac.send_goal_async(goal)
        self.goal_request = fut
        fut.add_done_callback(lambda f: self._goal_response(f, seq))
        self.goal_start = self._now()
        self.last_move_time = self.goal_start
        self.last_pose = self._robot_pose()   # 拿不到也不要紧
        self.goal_handle = 'pending'

    def _goal_response(self, fut, seq):
        try:
            handle = fut.result()
        except Exception as exc:
            self.get_logger().error('发送目标失败: %s' % exc)
            self._fail('send_error')
            return
        if seq != self.goal_seq:
            if handle.accepted:
                handle.cancel_goal_async()
            return
        if not handle.accepted:
            if getattr(getattr(self, 'attack', None), 'pending', False):
                self.goal_handle = None
                self.attack.navigation_ended(6)
                return
            self.get_logger().warn('目标被拒绝')
            self._fail('rejected')
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(
            lambda f: self._goal_done(f, seq))
        if getattr(getattr(self, 'attack', None), 'pending', False):
            handle.cancel_goal_async()
        elif self.current_goal_forbidden:
            self._abort_goal()

    def _goal_done(self, fut, seq):
        if seq != self.goal_seq:
            return                     # 旧目标的结果，别记到新航点头上
        if getattr(getattr(self, 'attack', None), 'pending', False):
            self.goal_handle = None
            try:
                status = fut.result().status
            except Exception:
                status = None
            self.attack.navigation_ended(status)
            return
        recovering = getattr(self, 'recovery_cancel_seq', None) == seq
        if recovering:
            self.recovery_cancel_seq = None
            self.canceling = False
        self.goal_handle = None
        try:
            res = fut.result()
            status = res.status
        except Exception as exc:
            self.get_logger().error('取结果失败: %s' % exc)
            if recovering:
                self._backup_block('卡住目标导航终态无法确认')
                return
            self._fail('result_error')
            return

        if recovering and status in (5, 6):
            context = 'inspection' if self.inspect_state == 'GOING' else 'patrol'
            if context == 'inspection':
                self._inspection_failed('观察目标卡住，导航已结束，进入倒退恢复', recovering=True)
            self._begin_backup(context=context)
            return
        if recovering and status != 4:
            self._backup_block('卡住目标返回非终态状态 %s' % status)
            return

        if self.inspect_state == 'GOING':
            if status == 4:
                self.get_logger().info(
                    '到达观察点，停车识别 %.0fs' % self.inspect_duration)
                self.inspect_state = 'WAIT'
                self.inspect_until = self._now() + self.inspect_duration
                self.inspection_votes = InspectionVotes(self._now())
            elif status == 6 and self.backup_on_abort and (self.backup_force or self.current_goal_has_path):
                # The observation goal is terminal; do not launch another patrol
                # goal from a potentially occupied starting pose. Cool this object
                # and run the same recovery without consuming the patrol waypoint.
                self._inspection_failed('观察位导航中止（status 6），进入倒退恢复',
                                        recovering=True)
                self._begin_backup(context='inspection')
            else:
                self._inspection_failed('观察位导航未完成（status %d）' % status)
            return

        if status == 4:      # STATUS_SUCCEEDED
            self.get_logger().info('到达航点 #%d' % self.idx)
            self.fails.pop(self.idx, None)
            self.reached_this_loop += 1
            self.stuck_streak = 0
            self.idx += 1
        elif status == 6:    # STATUS_ABORTED
            if self.backup_on_abort and (self.backup_force or self.current_goal_has_path):
                self._begin_backup()
                return
            if self.backup_on_abort:
                self.get_logger().warn('本次目标未收到有效路径，不把规划失败当成碰撞，不自动倒退；跳过失败点')
            self.get_logger().warn('航点 #%d 中止（可能被 watchdog 取消或规划失败）'
                                   % self.idx)
            self._fail('aborted')
        elif status == 5:    # STATUS_CANCELED
            self.get_logger().warn('航点 #%d 被取消（watchdog 脱困中）' % self.idx)
            self._fail('canceled', skip=False)
        else:
            self.get_logger().warn('航点 #%d 状态 %d' % (self.idx, status))
            self._fail('status%d' % status)

    def _backup_scan_cb(self, msg):
        if msg.ranges and msg.angle_increment != 0:
            self.scan_received_at = time.monotonic()
            self.escape_scan = msg
            self.escape_scans.append((msg, self.scan_received_at))

    def _backup_block(self, reason):
        if self.backup_phase in ('ESCAPE', 'ESCAPE_WAIT', 'ESCAPE_STOP', 'FORCED_REVERSE', 'FORCED_STOP'):
            self._escape_stop()
            self.escape_stop_until = time.monotonic()+.6
        self.backup_phase = 'BLOCKED'
        self.state = 'BLOCKED'
        if self.backup_handle is not None:
            self.backup_handle.cancel_goal_async()
        self.get_logger().error('倒退脱困暂停：%s；请遥控移到安全区域后重启巡航' % reason)

    def _begin_backup(self, context='patrol'):
        # 仅从 NavigateToPose 的终态调用，不与仍在执行的导航抢控制权。
        # ABORTED 也可能是规划失败，不等同于接触式碰撞传感器报警。
        self.backup_context = context
        if self.backup_attempts >= self.backup_max_attempts:
            self._backup_block('已达到连续脱困尝试次数上限')
            return
        # 不用最后一条速度推断后方是否安全：恢复动作和等待会使其变旧，
        # 倒车接近目标也会留下负速度。直接模式不依赖这些证据；
        # backup_force=False 时才交给Nav2及接触退出检查。
        self.backup_attempts += 1
        self.backup_phase = 'WAIT'
        self.backup_deadline = time.monotonic() + max(1.0, self.cancel_settle)
        self.inspect_state = None
        self.anomaly = None
        origin = '观察位导航中止（保留巡航航点 #%d）' if context == 'inspection' else '航点 #%d 中止'
        self.get_logger().warn((origin+'，导航已结束；准备低速倒退 %.2fm（第 %d/%d 次）')
                               % (self.idx, self.backup_distance,
                                  self.backup_attempts, self.backup_max_attempts))

    def _backup_tick(self):
        phase = self.backup_phase
        if phase is None:
            return
        if phase == 'BLOCKED':
            if time.monotonic() < self.escape_stop_until:
                self._escape_stop()
            return
        now = time.monotonic()
        if phase in ('FORCED_REVERSE', 'FORCED_STOP'):
            self._timed_backup_tick(now)
            return
        if phase in ('ESCAPE_WAIT', 'ESCAPE', 'ESCAPE_STOP'):
            self._escape_tick(now)
            return
        if phase == 'WAIT':
            if now < self.backup_deadline:
                return
            if self.backup_force:
                duration = min(self.backup_distance/self.backup_speed, self.backup_timeout)
                self.backup_phase = 'FORCED_REVERSE'
                self.backup_deadline = now+duration
                self.get_logger().warn('直接定时倒退：速度 %.2fm/s，执行 %.1fs；不检查雷达、地图或TF'
                                       % (self.backup_speed, duration))
                self._timed_backup_tick(now)
                return
            if self.scan_received_at is None or now - self.scan_received_at > 1.0:
                self._backup_block('没有新鲜 /scan 数据')
                return
            if not self.backup_ac.server_is_ready():
                self._backup_block('Nav2 /backup 动作不可用')
                return
            goal = BackUp.Goal()
            goal.target.x = -self.backup_distance
            goal.speed = self.backup_speed
            goal.time_allowance = rclpy.duration.Duration(
                seconds=self.backup_timeout).to_msg()
            self.backup_phase = 'PENDING'
            self.backup_deadline = now + self.backup_timeout + 3.0
            self.backup_request = self.backup_ac.send_goal_async(goal)
            self.backup_request.add_done_callback(self._backup_accepted)
            return
        if now > self.backup_deadline:
            self._backup_block('倒退动作超时，已请求取消')
        elif self.scan_received_at is None or now - self.scan_received_at > 1.0:
            self._backup_block('倒退期间雷达数据中断，已请求取消')

    def _backup_accepted(self, fut):
        try:
            handle = fut.result()
            if not handle.accepted:
                self._backup_block('Nav2 拒绝倒退')
                return
            self.backup_handle = handle
            if self.backup_phase != 'PENDING':
                handle.cancel_goal_async()  # 超时后才被接受，也必须取消
                return
            self.backup_phase = 'RUNNING'
            handle.get_result_async().add_done_callback(self._backup_done)
        except Exception as exc:
            self._backup_block('发送倒退失败：%s' % exc)

    def _backup_done(self, fut):
        self.backup_handle = None
        if self.backup_phase == 'BLOCKED':
            return
        try:
            status = fut.result().status
        except Exception as exc:
            self._backup_block('读取倒退结果失败：%s' % exc)
            return
        if status != 4:
            if status == 6 and self.contact_escape_enabled:
                self.backup_phase = 'ESCAPE_WAIT'
                self.backup_deadline = time.monotonic()+3.0
                self.escape_reason = '等待导航终态、局部地图、车体轮廓和雷达'
                self.get_logger().warn('标准倒退中止；检查是否可低速退出前端接触（不忽略后方障碍）')
                return
            self._backup_block('倒退未成功（status %d）；请查看 behavior_server 日志，不能仅凭状态判断后方障碍' % status)
            return
        self._backup_complete()

    def _backup_complete(self):
        self.backup_attempts = 0
        completed = '定时倒退指令执行结束（未确认实际位移）' if self.backup_phase == 'FORCED_STOP' else '倒退完成'
        if self.backup_context == 'inspection':
            self.get_logger().info('%s，尝试次数已清零；该异物已冷却，停车后恢复巡航航点 #%d'
                                   % (completed, self.idx))
        else:
            self.backup_skip.add(self.idx)
            self.get_logger().info('%s，尝试次数已清零，跳过航点 #%d；停车等待后由 Nav2 重新规划下一点'
                                   % (completed, self.idx))
            self.idx += 1
        self.backup_context = 'patrol'
        self.backup_phase = None
        self.wait_until = max(self.wait_until, self._now() + max(1.0, self.cancel_settle))

    def _timed_backup_tick(self, now):
        # Called only after our navigation goal is terminal and settled. This
        # deliberately bypasses sensor/TF/path evidence per the selected mode.
        if self.backup_phase == 'FORCED_REVERSE':
            if now < self.backup_deadline:
                command = Twist()
                command.linear.x = -self.backup_speed
                self.escape_pub.publish(command)
                return
            self._escape_stop()
            self.backup_phase = 'FORCED_STOP'
            self.backup_deadline = now+.5
        elif self.backup_phase == 'FORCED_STOP':
            self._escape_stop()
            if now >= self.backup_deadline:
                self._backup_complete()

    def _escape_costmap_cb(self, msg):
        self.escape_costmap = (msg, time.monotonic())

    def _escape_footprint_cb(self, msg):
        self.escape_footprint = (msg, time.monotonic())
        self.escape_footprints.append(self.escape_footprint)

    def _escape_status_cb(self, msg, key):
        self.escape_other_active[key] = any(s.status in (1, 2, 3) for s in msg.status_list)
        if any(self.escape_other_active.values()) and self.backup_phase == 'ESCAPE':
            self._backup_block('检测到其他活动导航/倒退目标，停止接触退出')

    def _escape_stop(self):
        self.escape_pub.publish(Twist())

    def _escape_record_history(self):
        # Store actual scan-time observations in odometry while driving. This
        # cannot be reconstructed on restart from a static map or zero cmd_vel.
        # Do not refresh history using our own recovery motion.
        if self.backup_force or self.backup_phase is not None:
            return
        now = time.monotonic()
        for scan, received in reversed(self.escape_scans):
            age = self._now()-(scan.header.stamp.sec+scan.header.stamp.nanosec/1e9)
            if now-received > .6 or not 0 <= age <= .6 or not scan.header.frame_id:
                continue
            try:
                tf = self.buf.lookup_transform('odom_combined', scan.header.frame_id,
                    rclpy.time.Time.from_msg(scan.header.stamp), rclpy.duration.Duration(seconds=0.))
                pose = self._escape_pose(tf)
            except (tf2_ros.TransformException, ValueError):
                continue
            self.escape_free_history.add(scan, pose, now-age)
            return

    @staticmethod
    def _escape_pose(tf):
        t, q = tf.transform.translation, tf.transform.rotation
        # Accept planar yaw, and roll=pi for an upside-down laser; reject tilt.
        if (abs(2*(q.x*q.z-q.w*q.y)) > .05
                or abs(2*(q.y*q.z+q.w*q.x)) > .05):
            raise ValueError('退出检查不支持倾斜的传感器/坐标系')
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        handedness = 1 if 1-2*(q.x*q.x+q.y*q.y) > 0 else -1
        pose = (t.x, t.y, yaw, handedness)
        if not all(math.isfinite(v) for v in pose):
            raise ValueError('退出检查收到无效 TF')
        return pose

    def _escape_inputs(self, now):
        if not self.escape_scans or now-self.escape_scans[-1][1] > .6:
            raise ValueError('没有新鲜雷达扫描')
        if self.escape_costmap is None or now-self.escape_costmap[1] > 1.5:
            raise ValueError('没有新鲜完整局部代价地图（需 always_send_full_costmap=true）')
        if self.escape_footprint is None or now-self.escape_footprint[1] > 1.0:
            raise ValueError('没有新鲜实际车体轮廓')
        grid, _ = self.escape_costmap
        for msg, limit in [(grid, 1.5)]:
            age = self._now()-(msg.header.stamp.sec+msg.header.stamp.nanosec/1e9)
            if not -.1 <= age <= limit or not msg.header.frame_id:
                raise ValueError('雷达/局部地图/车体轮廓时间戳或坐标系无效')
        # This timer shares a single-threaded executor with TF subscriptions.
        # Blocking here cannot ingest the transform we are waiting for. Keep
        # short sensor histories and use the newest exact-time TF-ready sample.
        wait = rclpy.duration.Duration(seconds=0.)
        current = self.buf.lookup_transform('odom_combined', 'base_footprint',
                                            rclpy.time.Time(), wait)
        age = self._now()-(current.header.stamp.sec+current.header.stamp.nanosec/1e9)
        if not -.1 <= age <= .35:
            raise ValueError('里程计 TF 过期')
        odom = self._escape_pose(current)[:3]
        # Tie laser acquisition to fixed odometry, then express it in the current
        # base frame. Latest-only laser TF would overlook motion since the scan.
        scan = None
        for candidate, received in reversed(self.escape_scans):
            age = self._now()-(candidate.header.stamp.sec+candidate.header.stamp.nanosec/1e9)
            if now-received > .6 or not 0 <= age <= .6 or not candidate.header.frame_id:
                continue
            try:
                laser_tf = self.buf.lookup_transform_full(
                    'base_footprint', rclpy.time.Time.from_msg(current.header.stamp),
                    candidate.header.frame_id, rclpy.time.Time.from_msg(candidate.header.stamp),
                    'odom_combined', wait)
            except tf2_ros.TransformException:
                continue
            scan = candidate
            break
        if scan is None:
            raise ValueError('等待雷达时间对应的 TF（0.6秒内无已同步扫描）')
        laser = self._escape_pose(laser_tf)
        footprint = None
        for candidate, received in reversed(self.escape_footprints):
            age = self._now()-(candidate.header.stamp.sec+candidate.header.stamp.nanosec/1e9)
            if now-received > 1. or not 0 <= age <= 1. or not candidate.header.frame_id:
                continue
            try:
                footprint_tf = self.buf.lookup_transform(
                    'base_footprint', candidate.header.frame_id,
                    rclpy.time.Time.from_msg(candidate.header.stamp), wait)
            except tf2_ros.TransformException:
                continue
            footprint = candidate
            break
        if footprint is None:
            raise ValueError('等待车体轮廓时间对应的 TF（1秒内无已同步轮廓）')
        shape_pose = self._escape_pose(footprint_tf)
        points = [escape_transform((p.x, p.y), shape_pose) for p in footprint.polygon.points]
        if len(points) < 3 or not all(math.isfinite(v) for p in points for v in p):
            raise ValueError('车体轮廓无效')
        bounds = (min(p[0] for p in points), max(p[0] for p in points),
                  min(p[1] for p in points), max(p[1] for p in points))
        base_tf = self.buf.lookup_transform(grid.header.frame_id, 'base_footprint',
                                            rclpy.time.Time.from_msg(current.header.stamp), wait)
        base = self._escape_pose(base_tf)[:3]
        origin = grid.info.origin
        q = origin.orientation
        origin_yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        data = dict(width=grid.info.width, height=grid.info.height,
                    resolution=grid.info.resolution,
                    origin=(origin.position.x, origin.position.y, origin_yaw), data=grid.data)
        return odom, bounds, data, base, scan, laser

    def _escape_tick(self, now):
        phase = self.backup_phase
        if phase == 'ESCAPE_STOP':
            self._escape_stop()
            if now >= self.backup_deadline:
                self._backup_complete()
            return
        if any(self.escape_other_active.values()):
            if phase == 'ESCAPE' or now > self.backup_deadline:
                self._backup_block('其他导航/倒退动作尚未确认结束')
            return
        try:
            odom, bounds, grid, base, scan, laser = self._escape_inputs(now)
            travel = 0.0
            if phase == 'ESCAPE':
                sx, sy, yaw = self.escape_start
                dx, dy = odom[0]-sx, odom[1]-sy
                travel = -(dx*math.cos(yaw)+dy*math.sin(yaw))
                lateral = abs(-dx*math.sin(yaw)+dy*math.cos(yaw))
                if abs(_norm(odom[2]-yaw)) > math.radians(8) or lateral > .035 or travel < -.015:
                    raise ValueError('退出期间转向、侧偏或向前运动，停止直线倒退')
                if travel > self.contact_escape_distance+.04:
                    raise ValueError('退出位移异常，可能里程计跳变')
                if travel >= self.contact_escape_distance:
                    self._escape_stop()
                    self.backup_phase = 'ESCAPE_STOP'
                    self.backup_deadline = now+.5
                    self.get_logger().info('接触退出已后退 %.2fm，停车后%s'
                                           % (travel, '恢复原巡航点' if self.backup_context == 'inspection'
                                              else '跳过失败航点'))
                    return
            remaining = max(.01, self.contact_escape_distance-travel)
            history_used = [False]
            def blind_clear(point):
                clear = self.escape_free_history.clear(escape_transform(point, odom), now)
                history_used[0] |= clear
                return clear
            safe, reason = check_corridor(bounds, remaining, grid, base, scan, laser,
                                           require_contact=phase == 'ESCAPE_WAIT', blind_clear=blind_clear)
            if not safe:
                raise ValueError(reason)
        except Exception as exc:
            self.escape_reason = str(exc)
            if phase == 'ESCAPE' or now > self.backup_deadline:
                self._backup_block('接触退出检查未通过：%s' % exc)
            return
        if phase == 'ESCAPE_WAIT':
            self.escape_start = odom
            self.escape_best = 0.0
            self.escape_progress_at = now
            self.backup_deadline = now + self.contact_escape_distance/self.contact_escape_speed + 2.0
            self.backup_phase = 'ESCAPE'
            self.get_logger().warn('接触退出检查通过：允许脱离前端已有接触；低速直线后退 %.2fm，速度 %.2fm/s'
                                   % (self.contact_escape_distance, self.contact_escape_speed))
            if history_used[0]:
                self.get_logger().warn('近距盲区已由30秒内同一里程计坐标系的历史雷达自由射线补证；当前地图及可见后方仍通过检查')
        else:
            if travel > self.escape_best+.005:
                self.escape_best = travel
                self.escape_progress_at = now
            if now-self.escape_progress_at > 1.5 or now > self.backup_deadline:
                self._backup_block('接触退出无实际位移或超时，停止施加倒退指令')
                return
        command = Twist()
        command.linear.x = -self.contact_escape_speed
        self.escape_pub.publish(command)

    def _fail(self, reason, skip=True):
        self.goal_handle = None
        if self.inspect_state == 'GOING':
            self._inspection_failed('观察位导航请求失败：%s' % reason)
            return
        n = self.fails.get(self.idx, 0) + 1
        self.fails[self.idx] = n
        if n >= self.max_fails:
            self.get_logger().warn(
                '航点 #%d 已失败 %d 次，本次巡视跳过' % (self.idx, n))
            self.idx += 1
        elif skip and reason == 'aborted':
            self.idx += 1
        self.wait_until = self._now() + self.fail_cooldown
        if n >= self.max_fails and self.replan_on_fail:
            self._replan()

    def _replan(self, force=False):
        """按当前位姿 + 已标记的危险点重算航点，绕开反复卡死的地方。"""
        now = self._now()
        if not force and now - self.last_replan < self.replan_cooldown:
            left = self.replan_cooldown - (now - self.last_replan)
            self.get_logger().info(
                '暂不重规划（冷却还剩 %.0fs）' % left)
            return
        pose = self._robot_pose()
        if pose is None:
            self.get_logger().warn('拿不到当前位姿，跳过重规划')
            return
        key = (round(pose[0], 2), round(pose[1], 2), len(self.hazards), self.registry.revision)
        if not force and key == self.last_replan_key:
            self.get_logger().info(
                '位姿和危险点都没变，重规划结果会和上次一样，跳过')
            return
        self.last_replan_key = key
        self.last_replan = now
        self.semantic_replan_pending = False
        self.semantic_replan_urgent = False
        self.get_logger().warn(
            '重新规划巡视路线：位姿 (%.2f, %.2f)，危险点 %d 个'
            % (pose[0], pose[1], len(self.hazards)))
        self.waypoints = []
        self.backup_skip.clear()
        self.idx = 0
        self.fails.clear()
        self.reached_this_loop = 0
        self.shuttle = False
        self.state = 'PLANNING'
        self._plan(pose)

    def _cancel_for_backup(self, reason):
        gh = self.goal_handle
        if not self.backup_on_abort or gh is None or isinstance(gh, str):
            self._abort_goal()
            return
        self.recovery_cancel_seq = self.goal_seq
        self.recovery_cancel_deadline = time.monotonic()+8.0
        self.canceling = True
        self.get_logger().warn(reason+'；请求取消，收到导航终态后倒退恢复')
        try:
            future = gh.cancel_goal_async()
            seq = self.goal_seq
            future.add_done_callback(lambda f: self._recovery_cancel_ack(f, seq))
        except Exception as exc:
            self.recovery_cancel_seq = None
            self.goal_seq += 1
            self.goal_handle = None
            self.canceling = False
            self._backup_block('卡住目标取消请求失败：%s' % exc)

    def _recovery_cancel_ack(self, future, seq):
        if seq is None or seq != getattr(self, 'recovery_cancel_seq', None) or seq != self.goal_seq:
            return
        try:
            response = future.result()
            count = len(response.goals_canceling) if response is not None else 0
            self.get_logger().info('卡住目标取消请求已返回（%d个目标），继续等待导航终态' % count)
        except Exception as exc:
            self.get_logger().warn('取消请求响应异常，仍等待导航终态：%s' % exc)

    def _abort_goal(self):
        was_inspecting = self.inspect_state == 'GOING'
        gh = self.goal_handle
        self.goal_handle = None
        self.goal_seq += 1             # 让这个目标的所有后续回调失效
        if not was_inspecting:
            self.idx += 1
            self.stuck_streak += 1

        # 必须先等 Nav2 确认取消。原来 cancel_goal_async() 发出去就不管，
        # 6 秒后直接发新目标，而 bt_navigator 可能还在跑旧行为树 / recovery，
        # 两个行为树互相顶 -> 车彻底不动。
        if gh is not None and not isinstance(gh, str):
            try:
                self.canceling = True
                gh.cancel_goal_async().add_done_callback(self._cancel_done)
            except Exception as exc:
                self.canceling = False
                self.get_logger().warn('取消目标失败: %s' % exc)
        else:
            self.canceling = False

        if self.stuck_streak >= self.max_stuck_streak:
            self.state = 'BLOCKED'
            self.get_logger().error(
                '连续 %d 个航点卡住/失败。遥控能开动却在这里卡住，说明这几个位置 '
                'Nav2 确实过不去（地图上那里是空的）。'
                '巡视已暂停 —— 请封住低矮空间后重新建图，或重启本节点重试。'
                % self.stuck_streak)
        self.wait_until = self._now() + self.fail_cooldown
        if was_inspecting:
            self._inspection_failed('观察位导航停滞或超时，已请求取消')

    def _cancel_done(self, fut):
        self.canceling = False
        settle = self._now() + self.cancel_settle
        if settle > self.wait_until:
            self.wait_until = settle
        try:
            resp = fut.result()
            n = len(resp.goals_canceling) if resp is not None else 0
            self.get_logger().info('Nav2 已确认取消（%d 个目标），再等 %.0fs 发下一个'
                                   % (n, self.cancel_settle))
        except Exception as exc:
            self.get_logger().warn('取消失败: %s' % exc)

    # ================================================================ 工具
    def _now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def _robot_pose(self):
        try:
            tf = self.buf.lookup_transform('map', 'base_footprint',
                                           rclpy.time.Time(),
                                           rclpy.duration.Duration(seconds=0.2))
        except Exception:
            self.robot_tf_age = math.inf
            return None
        t = tf.transform.translation
        q = tf.transform.rotation
        self.robot_tf_age = self._now()-(tf.header.stamp.sec+tf.header.stamp.nanosec/1e9)
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                         1 - 2 * (q.y * q.y + q.z * q.z))
        return (t.x, t.y, yaw)

    @staticmethod
    def _world_to_idx(x, y, w, h, res, ox, oy):
        cx, cy = int((x - ox) / res), int((y - oy) / res)
        if 0 <= cx < w and 0 <= cy < h:
            return cy * w + cx
        return None

    @staticmethod
    def _coverage_check(walk, reach, occ2d, w, h, ox, oy, res):
        """这条巡视路线上，每个航点的 360 度雷达合起来能看到多少可通行格。

        视线用 occ2d 做遮挡判定（墙、家具都会挡住），采样密度每 2 格一个点。
        """
        ids = np.array([i for i, v in enumerate(reach) if v], dtype=np.int64)
        if len(ids) == 0 or not walk:
            return 1.0, 0, 0
        pix = np.stack([ids % w, ids // w], axis=1).astype(np.float64)
        src = np.array([[int((p[0] - ox) / res), int((p[1] - oy) / res)]
                        for p in walk], dtype=np.float64)
        sx = src[:, 0] + 0.5
        sy = src[:, 1] + 0.5
        tx = pix[:, 0] + 0.5
        ty = pix[:, 1] + 0.5
        dmax = float(np.max(np.hypot(tx[None, :] - sx[:, None],
                                     ty[None, :] - sy[:, None])))
        nm = max(8, int(dmax / 2.0))
        tt = np.linspace(0.5 / nm, 1.0, nm)
        dx = (tx[None, :] - sx[:, None])[:, :, None]
        dy = (ty[None, :] - sy[:, None])[:, :, None]
        gxi = np.clip((sx[:, None, None] + dx * tt[None, None, :]).astype(np.int32),
                      0, w - 1)
        gyi = np.clip((sy[:, None, None] + dy * tt[None, None, :]).astype(np.int32),
                      0, h - 1)
        covered = (~occ2d[gyi, gxi].any(axis=2)).any(axis=0)
        return float(covered.sum()) / len(ids), int(covered.sum()), len(ids)

    def _report_coverage(self, walk, reach, occ2d, w, h, ox, oy, res):
        if not self.coverage_check:
            return
        try:
            frac, hit, tot = self._coverage_check(walk, reach, occ2d, w, h,
                                                  ox, oy, res)
        except Exception as exc:
            self.get_logger().warn('覆盖率自检失败: %s' % exc)
            return
        msg = ('雷达覆盖自检：%d/%d 格 = %.1f%%（遮挡已计入，%d 个航点）'
               % (hit, tot, 100.0 * frac, len(walk)))
        if frac >= self.coverage_min:
            self.get_logger().info(msg)
        else:
            self.get_logger().warn(
                msg + ' —— 低于 %.0f%%，有 %d 格是死角，可减小 spacing 或提高 clearance 重试'
                % (100.0 * self.coverage_min, tot - hit))

    @staticmethod
    def _trace_outer(reach, w, h):
        """Moore 邻域追踪可达区外边界，返回格坐标序列（闭合）。

        极角扇区分箱只在近似凸的区域成立；L 形、家具、桌腿这些非凸边界会让
        相邻扇区点连线穿障碍（宿舍实测 36 个扇区丢 22 个）。边界追踪沿 8 邻接
        逐格走，对任意形状都成立，相邻点天然连通。
        """
        dirs = [(1, 0), (1, -1), (0, -1), (-1, -1),
                (-1, 0), (-1, 1), (0, 1), (1, 1)]

        def ok(cx, cy):
            return 0 <= cx < w and 0 <= cy < h and reach[cy * w + cx]

        start = None
        for i, v in enumerate(reach):
            if v:
                start = i
                break
        if start is None:
            return []
        sx, sy = start % w, start // w

        contour = [(sx, sy)]
        cur = (sx, sy)
        back = (sx - 1, sy)          # 回溯点：起点左侧，必不在区内
        limit = 8 * w * h
        while limit > 0:
            limit -= 1
            d0 = 4
            delta = (back[0] - cur[0], back[1] - cur[1])
            if delta in dirs:
                d0 = dirs.index(delta)
            nxt = None
            for k in range(1, 9):
                d = (d0 + k) % 8
                nx, ny = cur[0] + dirs[d][0], cur[1] + dirs[d][1]
                if ok(nx, ny):
                    nxt = (nx, ny)
                    pd = (d - 1) % 8
                    back = (cur[0] + dirs[pd][0], cur[1] + dirs[pd][1])
                    break
            if nxt is None:
                break
            cur = nxt
            if cur == (sx, sy):
                break
            contour.append(cur)
        return contour

    def _shuttle_walk(self, wx, wy, robot_pose, los_ok):
        """狭长空间：沿最长轴生成往复航点。

        回程不倒车掉头，而是保持同一朝向让 Nav2 倒车走 —— 阿克曼掉头横向
        需净宽约 1.1m，窄场地画不出来，正向走 / 倒车回来才走得通。
        """
        def far_from(px, py):
            i = int(np.argmax((wx - px) ** 2 + (wy - py) ** 2))
            return float(wx[i]), float(wy[i])

        a = far_from(robot_pose[0], robot_pose[1])
        b = far_from(a[0], a[1])
        axis = math.atan2(b[1] - a[1], b[0] - a[0])
        ux, uy = math.cos(axis), math.sin(axis)

        proj = (wx - a[0]) * ux + (wy - a[1]) * uy
        pmin, pmax = float(proj.min()), float(proj.max())
        span = max(pmax - pmin, 1e-6)
        if span < self.spacing * 0.5:
            return None

        # 沿长轴投影分箱，每箱取横向中位点（把并排的格压成一个代表点）
        n_bin = max(3, int(round(span / self.spacing)))
        bins = [[] for _ in range(n_bin)]
        for px, py, pp in zip(wx.tolist(), wy.tolist(), proj.tolist()):
            k = int((pp - pmin) / span * n_bin)
            bins[min(max(k, 0), n_bin - 1)].append((px, py))
        pts = []
        for cell in bins:
            if cell:
                pts.append((sum(c[0] for c in cell) / len(cell),
                            sum(c[1] for c in cell) / len(cell)))
        if len(pts) < 2:
            return None

        # 相邻代表点大致可走才留下（长轴若穿过缺口，这里会断开）
        keep = [pts[0]]
        for p in pts[1:]:
            if los_ok(keep[-1], p, tol=0.45):
                keep.append(p)
        while len(keep) > 2 and math.hypot(keep[0][0] - robot_pose[0],
                                           keep[0][1] - robot_pose[1]) \
                < self.skip_near:
            keep.pop(0)
        if len(keep) < 2:
            return None

        # yaw 取与车头夹角小于 90 度的那一侧，否则第一步就被要求掉头
        hdiff = math.atan2(math.sin(axis - robot_pose[2]),
                           math.cos(axis - robot_pose[2]))
        if abs(hdiff) > math.pi / 2.0:
            axis += math.pi
        self.shuttle_axis = axis
        self.get_logger().info(
            '往复长轴 %.2f m，角度 %+.0f 度，%d 个代表点（车头差 %.0f 度）'
            % (span, math.degrees(axis), len(keep), math.degrees(hdiff)))
        return keep

    @staticmethod
    def _nearest_free(free, w, h, idx):
        if idx is None:
            for i in range(len(free)):
                if free[i]:
                    return i
            return None
        cx, cy = idx % w, idx // w
        for r in range(1, 20):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < w and 0 <= ny < h and free[ny * w + nx]:
                        return ny * w + nx
        return None

    # ================================================================ 发布
    def _publish_state(self):
        now = self._now()
        if now - self._last_pub < 0.5 and self.state != 'DONE':
            return
        self._last_pub = now
        msg = {
            'state': self.state,
            'total': len(self.waypoints),
            'index': self.idx,
            'loop': self.loop_count,
            'fails': {str(k): v for k, v in self.fails.items()},
            'inspect': self.inspect_state,
            'attack': self.attack.core.snapshot() if hasattr(self, 'attack') else None,
            'backup': self.backup_phase,
            'backup_context': self.backup_context,
            'escape_reason': self.escape_reason,
            'anomaly': list(self.anomaly) if self.anomaly else None,
        }
        self.state_pub.publish(String(data=json.dumps(msg, ensure_ascii=False)))

    def _publish_markers(self):
        arr = MarkerArray()
        for i, (x, y, yaw) in enumerate(self.waypoints):
            mk = Marker()
            mk.header.frame_id = 'map'
            mk.header.stamp = self.get_clock().now().to_msg()
            mk.ns = 'patrol'
            mk.id = i
            mk.type = Marker.ARROW
            mk.action = Marker.ADD
            mk.pose.position = Point(x=x, y=y, z=0.05)
            mk.pose.orientation.z = math.sin(yaw / 2.0)
            mk.pose.orientation.w = math.cos(yaw / 2.0)
            mk.scale.x = 0.5
            mk.scale.y = 0.08
            mk.scale.z = 0.08
            mk.color.r = 0.2
            mk.color.g = 0.9
            mk.color.b = 0.3
            mk.color.a = 0.9
            arr.markers.append(mk)
        self.marker_pub.publish(arr)


def main(args=None):
    # Keep the context alive on Ctrl+C so finally can publish the stop command.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = PatrolPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if hasattr(node, 'attack'):
            node.attack.shutdown()
        # Stop before waiting for any action callback during shutdown.
        if node.backup_phase in ('ESCAPE', 'ESCAPE_WAIT', 'ESCAPE_STOP', 'FORCED_REVERSE', 'FORCED_STOP') and rclpy.ok():
            node._escape_stop()
        node.backup_phase = 'BLOCKED'  # cleanup spins must never restart escape
        node.state = 'BLOCKED'
        node.goal_seq += 1
        if node.goal_handle is not None and not isinstance(node.goal_handle, str):
            future = node.goal_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(node, future, timeout_sec=2.)
        elif node.goal_request is not None and not node.goal_request.done():
            rclpy.spin_until_future_complete(node, node.goal_request, timeout_sec=2.)
        node.route_probe_seq += 1
        if node.route_probe_request is not None and not node.route_probe_request.done():
            rclpy.spin_until_future_complete(node, node.route_probe_request, timeout_sec=2.0)
        if node.route_probe_handle is not None:
            future = node.route_probe_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(node, future, timeout_sec=2.0)
        node.inspect_search_seq += 1
        if node.inspect_plan_request is not None and not node.inspect_plan_request.done():
            rclpy.spin_until_future_complete(node, node.inspect_plan_request, timeout_sec=2.0)
        if node.inspect_plan_handle is not None:
            future = node.inspect_plan_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(node, future, timeout_sec=2.0)
        node.backup_phase = 'BLOCKED'
        if node.backup_request is not None and not node.backup_request.done():
            rclpy.spin_until_future_complete(node, node.backup_request, timeout_sec=2.0)
        if node.backup_handle is not None:
            future = node.backup_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(node, future, timeout_sec=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
