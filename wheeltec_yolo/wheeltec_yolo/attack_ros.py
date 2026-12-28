"""Patrol adapter for the LED-only mobile attack demo and Nav2 actions."""
import json
import math
import time
import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from std_msgs.msg import String
from wheeltec_yolo.attack_controller import AttackController, DEFAULTS, norm, update_standoff
from wheeltec_yolo.fast_monster_gate import FastMonsterGate
from wheeltec_yolo.object_lifecycle import overlay
from wheeltec_yolo.observation_planner import candidates
from wheeltec_yolo.contact_escape import inverse


class PatrolAttack:
    def __init__(self, node):
        self.node, self.slot = node, None
        self.sequence = 0
        self.halted = False
        self.retreat_blocked_target = None
        self.retreat_resume_at = None
        self.pending_target = None
        node.declare_parameter('attack_fast_enabled', True)
        self.fast_enabled = bool(node.get_parameter('attack_fast_enabled').value)
        for key, value in [('attack_fast_frames', 2), ('attack_fast_confidence', .5),
                           ('attack_fast_angle_deg', 12.), ('attack_fast_max_gap', 2.)]:
            node.declare_parameter(key, value)
        self.fast_gate = FastMonsterGate(node.get_parameter('attack_fast_frames').value,
            node.get_parameter('attack_fast_confidence').value, node.get_parameter('attack_fast_angle_deg').value,
            node.get_parameter('attack_fast_max_gap').value)
        settings = {}
        for key, value in DEFAULTS.items():
            node.declare_parameter(key, value)
            settings[key] = node.get_parameter(key).value
        self.state_pub = node.create_publisher(String, '/attack_state', 10)
        self.result_pub = node.create_publisher(String, '/attack_result', 10)
        self.event_pub = node.create_publisher(String, '/attack_event', 10)
        self.effect_pub = node.create_publisher(String, '/attack_effect', 10)
        self.gimbal_pub = node.create_publisher(String, '/gimbal_cmd', 10)
        node.create_subscription(String, '/attack_cmd', self.command, 10)
        self.core = AttackController(self, settings)
        self.tracking_stopped = False
        self.tracking_id = None
        self.visual_pan = None
        self.pan_active = False
        self.pan_timer = node.create_timer(.1, self.track_pan)
        self.diagnostic_maps = {}
        diagnostic_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                   durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for topic in ('/semantic_map', '/global_costmap/costmap', '/local_costmap/costmap'):
            node.create_subscription(OccupancyGrid, topic,
                lambda msg, name=topic: self.diagnostic_maps.update({name: (msg, self.now())}), diagnostic_qos)

    @property
    def active(self):
        return self.core.active

    @property
    def pending(self):
        return self.pending_target is not None

    def start(self, obj):
        if self.node.goal_handle is not None or self.node.backup_phase is not None:
            return False
        return self.core.start(obj)

    def tick(self):
        if self.pending:
            if self.now() > self.pending_deadline:
                self._fast_failure('fast_navigation_cancel_timeout')
            elif not self.pending_wait_terminal and self.node.goal_handle is None:
                self._begin_fast()
            if self.pending:
                self.state(dict(active=True, phase='FAST_CANCELING', object_id=self.pending_target,
                                rounds=0, total=0 if self.core.cfg.get('attack_until_lost', True)
                                else int(self.core.cfg['attack_rounds'])))
        if self.active and self.core.attack_prepared:
            obj = self.target(self.core.object_id)
            if obj is not None and obj.get('retreat_nav_until', 0.)-self.ros_now() < 15.:
                self._prepare_target_navigation(self.core.object_id)
        self.core.tick()
        if self.halted:
            self.node._escape_stop()
            self.effect(False)
            if (self.retreat_resume_at is not None and self.ros_now() >= self.retreat_resume_at
                    and not self.busy() and self.robot() is not None):
                self.node._replan(force=True)
                if not self.node.semantic_replan_pending:
                    self.halted = False
                    self.retreat_resume_at = None
                    self.node.get_logger().info('退避目标已移除，已重新规划巡航')

    def object_removed(self, event):
        if event.get('event') == 'removed' and event['object_id'] == getattr(self, 'tracking_id', None):
            self.visual_pan = None
            self.tracking_id = None
        if (self.halted and self.retreat_blocked_target is not None
                and event['object_id'] == self.retreat_blocked_target
                and event['event'] == 'removed' and event.get('removal_evidence')):
            self.retreat_blocked_target = None
            self.retreat_resume_at = self.ros_now()+2.
            self.node.get_logger().info('雷达已确认退避目标 #%d 移除，等待地图更新后恢复巡航' % event['object_id'])

    def observe(self, message):
        try:
            payload = json.loads(message.data)
        except (ValueError, TypeError):
            return
        self.cache_visual_pan(payload)
        if self.active:
            self.core.observe(payload)
            return
        if (self.halted or not self.fast_enabled or not self.core.cfg['attack_enabled']
                or self.node.state != 'NAV' or self.node.backup_phase is not None
                or self.node.canceling):
            return
        ident = self.fast_gate.update(payload, self.ros_now(), self.robot(), self.node.registry.objects)
        if self.pending:
            if ident == self.pending_target:
                self.pending_seen = self.now()
            return
        if ident is not None:
            try:
                self._request_fast(ident)
            except (OSError, ValueError, TypeError, RuntimeError) as exc:
                self.node.get_logger().error('直接攻击接管异常：'+str(exc))
                self._fast_failure('fast_handoff_error')

    def _request_fast(self, ident):
        obj = self.target(ident)
        if obj is None:
            return
        self.node.registry.confirm(obj, 'monster', self.ros_now())
        update_standoff(obj, self.core.cfg['attack_min_distance'])
        self.node.semantic_replan_pending = self.node.semantic_replan_urgent = True
        self.pending_target, self.pending_seen = ident, self.now()
        self.pending_wait_terminal = self.node.goal_handle is not None
        self.pending_deadline = self.now()+8.
        self.node.inspect_search_seq += 1
        self.node.route_probe_seq += 1
        self.node.route_probe_pending = False
        for handle in (self.node.inspect_plan_handle, self.node.route_probe_handle):
            if handle is not None:
                handle.cancel_goal_async()
        self.node.inspect_state = self.node.anomaly = self.node.semantic_object = self.node.inspection_votes = None
        self.node.inspection_pub.publish(String(data=json.dumps(dict(object_id=ident, label='monster',
            state='confirmed', x=obj['x'], y=obj['y'], stamp=self.ros_now(), valid_frames=self.fast_gate.count,
            source='continuous_yolo'))))
        self.node._publish_semantics()
        self.node.get_logger().info('连续YOLO确认怪兽#%d；取消当前导航后直接进入攻击，无需先到观察点' % ident)
        handle = self.node.goal_handle
        if handle is None:
            self._begin_fast()
        elif not isinstance(handle, str):
            try:
                handle.cancel_goal_async()
            except Exception:
                self._fast_failure('fast_navigation_cancel_failed')

    def navigation_ended(self, status):
        if not self.pending:
            return
        if status not in (4, 5, 6):
            self._fast_failure('fast_navigation_terminal_unknown')
        else:
            self.pending_wait_terminal = False
            self._begin_fast()

    def _begin_fast(self):
        ident = self.pending_target
        obj = self.target(ident)
        last_seen = self.pending_seen
        self.pending_target = None
        if obj is not None and self.now()-last_seen < self.core.cfg['attack_lost_timeout'] and self.start(obj):
            self.core.last_seen = last_seen
            self.core.last_detection_stamp = self.fast_gate.last_stamp
        else:
            self.node.wait_until = max(self.node.wait_until, self.ros_now()+2.)

    def _fast_failure(self, reason):
        ident, self.pending_target = self.pending_target, None
        handle = self.node.goal_handle
        if handle is not None and not isinstance(handle, str):
            try:
                handle.cancel_goal_async()
            except Exception:
                pass
        self.node.goal_seq += 1
        self.node.goal_handle = None
        self.halted = True
        self.node.state = 'BLOCKED'
        self.effect(False)
        self.node._escape_stop()
        self.node.get_logger().error('直接攻击接管暂停：'+reason)
        self.result_pub.publish(String(data=json.dumps(dict(object_id=ident, reason=reason, blocked=True, rounds=0))))

    def command(self, message):
        if message.data.strip() == 'resume_tracking':
            self.tracking_stopped = False
            return
        if message.data.strip() == 'stop':
            self.tracking_stopped = True
            self.visual_pan = None
            if getattr(self, 'pan_active', False):
                self.aim(0.)
                self.pan_active = False
            self.retreat_blocked_target = None
            self.retreat_resume_at = None
            if self.pending:
                self._fast_failure('operator_stop')
            else:
                self.core.stop()

    def now(self):
        return time.monotonic()

    def ros_now(self):
        return self.node._now()

    def target(self, ident):
        return next((obj for obj in self.node.registry.objects if obj['id'] == ident), None)

    def robot(self):
        pose = self.node._robot_pose()
        if pose is not None and all(math.isfinite(v) for v in pose) and abs(self.node.robot_tf_age) <= 1.5:
            return pose
        if self.now()-getattr(self, 'last_pose_warning', -math.inf) >= 2.:
            self.last_pose_warning = self.now()
            self.node.get_logger().warn('攻击位姿暂不可用：TF缺失或超时，age=%.2fs；等待短恢复检查'
                                        % self.node.robot_tf_age)
        return None

    def moving(self):
        speed, stamp = self.node.motion_cmd
        return self.now()-stamp <= .7 and abs(speed) >= .015

    def prepare_attack(self, ident):
        self.log_start_costs('before_target_lease')
        self._prepare_target_navigation(ident)
        self.node.get_logger().info('攻击接管：目标暂用实体占用；路径仍校验攻击最小距离，结束后恢复保距占用')

    def prepare_retreat(self, ident):
        self._prepare_target_navigation(ident)
        self.node.get_logger().warn('退避准备：临时使用目标实体占用，保留雷达避障；等待代价地图更新后只规划远离路径')

    def _prepare_target_navigation(self, ident):
        obj = self.target(ident)
        if obj is None:
            return
        obj['retreat_nav_radius'] = obj.get('monster_previous_radius') or self.node.semantic_radius
        obj['retreat_nav_started'] = self.ros_now()
        obj['retreat_nav_until'] = self.ros_now()+45.
        self.node._publish_semantics()

    def restore_retreat(self):
        obj = self.target(getattr(self.core, 'object_id', None))
        if obj is not None and 'retreat_nav_until' in obj:
            for field in ('retreat_nav_radius', 'retreat_nav_started', 'retreat_nav_until'):
                obj.pop(field, None)
            self.node._publish_semantics()
            self.node.get_logger().info('目标导航临时许可结束，恢复怪兽保距占用')

    def candidates(self, robot, target, retreat, leg, cfg):
        grid = self.node.map_msg
        if grid is None:
            return []
        # The target's keepout disk is a Nav2 motion constraint, not an opaque
        # wall for camera line-of-sight. Other objects remain in this initial map.
        other_objects = [obj for obj in self.node.registry.objects if obj['id'] != self.core.object_id]
        data = overlay(grid.info, grid.data, other_objects, self.node.semantic_radius)
        radii = [cfg['attack_distance']+d for d in (0., -.1, .1, .2, .4)
                 if cfg['attack_distance']+d >= cfg['attack_min_distance']+.25]
        if retreat:
            radii = sorted(set(radii+[cfg['attack_min_distance']+d for d in (.15, .25, .4)]))
        options = candidates(grid.info, data, robot, target, cfg['attack_distance'],
            cfg['attack_min_distance'], self.node.inspect_candidate_clearance,
            angles=[0]+[d*s for d in range(15, 181, 15) for s in (1, -1)],
            radii=radii)
        raw_count = len(options)
        if retreat:
            options = [p for p in options if math.dist(p[:2], target) >= max(
                cfg['attack_min_distance']+.1, math.dist(robot[:2], target)+.1)]
            options.sort(key=lambda p: math.dist(p[:2], robot[:2]))
            chosen = options[:12]
            self.node.get_logger().info('退避选位：地图初筛%d个，通过距离筛选%d个' % (raw_count, len(chosen)))
            return chosen
        base = math.atan2(robot[1]-target[1], robot[0]-target[0])
        preferred = 1 if leg % 2 == 0 else -1
        normal = [p for p in options if .25 <= math.dist(p[:2], robot[:2]) <= .95]
        normal.sort(key=lambda p: abs(norm(math.atan2(p[1]-target[1], p[0]-target[0])-base)
                                       -preferred*math.radians(30)))
        # Sample close to the robot's current radius, including radial moves
        # in corridors. Keep the same footprint, sight line and Nav2 checks.
        radius = math.dist(robot[:2], target)
        near = [radius + i*.05 for i in range(-8, 9)
                if cfg['attack_min_distance']+.11 <= radius+i*.05 <= cfg['attack_distance']+.4]
        short = candidates(grid.info, data, robot, target, cfg['attack_distance'],
            cfg['attack_min_distance'], self.node.inspect_candidate_clearance,
            angles=range(-90, 91, 5), radii=near) if near else []
        short = [p for p in short if .18 <= math.dist(p[:2], robot[:2]) <= .41]
        short.sort(key=lambda p: abs(math.dist(p[:2], robot[:2])-.24)
                   + .12*abs(norm(p[2]-robot[2])))
        retry = bool(getattr(self.core, 'motion_retries', 0))
        ordered = short + normal if retry or not normal else normal[:2] + short + normal[2:]
        chosen = []
        for p in ordered:
            if any(math.dist(p[:2], q[:2]) < .12 for q in getattr(self.core, 'avoid_goals', ())):
                continue
            if all(math.dist(p[:2], q[:2]) >= .08 for q in chosen):
                chosen.append(p)
                if len(chosen) == 12:
                    break
        self.node.get_logger().info('攻击选位：常规%d个，短步%d个，待验证%d个，短步优先=%s' %
                                    (len(normal), len(short), len(chosen), retry or not normal))
        return chosen

    def path_ok(self, path, goal, target, retreat, cfg):
        if path is None or path.header.frame_id != 'map' or len(path.poses) < 2:
            return False
        points = [(p.pose.position.x, p.pose.position.y) for p in path.poses]
        if math.dist(points[-1], goal[:2]) > .20:
            return False
        distances = [math.dist(p, target) for p in points]
        if distances[-1] < cfg['attack_min_distance']+.1:
            return False
        if retreat:
            farthest = distances[0]
            for a, b, distance in zip(points, points[1:], distances[1:]):
                dx, dy = b[0]-a[0], b[1]-a[1]
                factor = max(0., min(1., ((target[0]-a[0])*dx+(target[1]-a[1])*dy)/(dx*dx+dy*dy))) if dx*dx+dy*dy else 0.
                nearest = math.dist((a[0]+factor*dx, a[1]+factor*dy), target)
                if nearest < farthest-.03:
                    return False
                farthest = max(farthest, distance)
            return distances[-1] > distances[0]+.10
        for a, b in zip(points, points[1:]):
            dx, dy = b[0]-a[0], b[1]-a[1]
            factor = max(0., min(1., ((target[0]-a[0])*dx+(target[1]-a[1])*dy)/(dx*dx+dy*dy))) if dx*dx+dy*dy else 0.
            if math.dist((a[0]+factor*dx, a[1]+factor*dy), target) < cfg['attack_min_distance']:
                return False
        return True

    def busy(self):
        return self.slot is not None

    def send(self, kind, pose, done):
        if self.slot is not None:
            raise RuntimeError('attack action already in progress')
        slot = dict(kind=kind, done=done, handle=None, cancel=False)
        self.slot = slot
        client = self.node.inspect_plan_ac if kind == 'plan' else self.node.ac
        if not client.server_is_ready():
            self._settle(slot, 6)
            return
        goal_pose = PoseStamped()
        goal_pose.header.frame_id = 'map'
        goal_pose.header.stamp = self.node.get_clock().now().to_msg()
        goal_pose.pose.position.x, goal_pose.pose.position.y = float(pose[0]), float(pose[1])
        goal_pose.pose.orientation.z, goal_pose.pose.orientation.w = math.sin(pose[2]/2), math.cos(pose[2]/2)
        if kind == 'plan':
            request = ComputePathToPose.Goal()
            request.goal, request.planner_id, request.use_start = goal_pose, 'GridBased', False
        else:
            request = NavigateToPose.Goal()
            request.pose = goal_pose
        try:
            client.send_goal_async(request).add_done_callback(lambda future: self._accepted(slot, future))
        except Exception:
            self._settle(slot, None)

    def _accepted(self, slot, future):
        try:
            handle = future.result()
            if not handle.accepted:
                self._settle(slot, 6)
                return
            slot['handle'] = handle
            handle.get_result_async().add_done_callback(lambda result: self._result(slot, result))
            if slot['cancel'] or self.slot is not slot or self.halted:
                handle.cancel_goal_async()
        except Exception:
            self._settle(slot, None)

    def _result(self, slot, future):
        try:
            result = future.result()
            status, path = result.status, getattr(result.result, 'path', None)
        except Exception:
            status, path = None, None
        self._settle(slot, status, path)

    def _settle(self, slot, status, path=None):
        if self.slot is not slot:
            return
        self.slot = None
        if slot['kind'] == 'plan' and status != 4 and hasattr(self, 'log_start_costs'):
            self.log_start_costs('attack_plan_failed')
        slot['done'](slot['kind'], status, path)

    def _grid_probe(self, grid, pose):
        q = grid.info.origin.orientation
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        x, y = inverse(pose[:2], (grid.info.origin.position.x, grid.info.origin.position.y, yaw))
        col, row = math.floor(x/grid.info.resolution), math.floor(y/grid.info.resolution)
        width, height = grid.info.width, grid.info.height
        if not (0 <= col < width and 0 <= row < height):
            return dict(outside=True, cell=[col, row])
        patch = [int(grid.data[r*width+c]) for r in range(max(0, row-2), min(height, row+3))
                 for c in range(max(0, col-2), min(width, col+3))]
        return dict(cell=[col, row], center=int(grid.data[row*width+col]),
                    patch_max=max(patch), lethal_cells=sum(v == 100 for v in patch),
                    patch=patch, resolution=grid.info.resolution)

    def log_start_costs(self, stage):
        if self.now()-getattr(self, 'last_cost_diagnostic', -math.inf) < 2.:
            return
        self.last_cost_diagnostic = self.now()
        try:
            pose = self.robot()
            report = dict(stage=stage, robot=pose, object_id=getattr(self.core, 'object_id', None), maps={})
            maps = dict(self.diagnostic_maps)
            if self.node.map_msg is not None:
                maps['/map'] = (self.node.map_msg, None)
            for topic, (grid, received) in maps.items():
                frame = grid.header.frame_id
                point = pose
                if frame != 'map':
                    tf = self.node.buf.lookup_transform(frame, 'base_footprint', rclpy.time.Time())
                    point = (tf.transform.translation.x, tf.transform.translation.y)
                item = self._grid_probe(grid, point) if point is not None else dict(error='pose_unavailable')
                item.update(frame=frame, received_age=None if received is None else self.now()-received,
                            stamp=grid.header.stamp.sec+grid.header.stamp.nanosec*1e-9)
                report['maps'][topic] = item
            report['semantic_nearby'] = [dict(id=obj['id'], label=obj.get('label'), state=obj.get('state'),
                x=obj['x'], y=obj['y'], distance=math.dist(pose[:2], (obj['x'], obj['y'])),
                planning_radius=obj.get('planning_radius', self.node.semantic_radius),
                temporary_radius=obj.get('retreat_nav_radius'), lease_until=obj.get('retreat_nav_until'))
                for obj in self.node.registry.objects if pose is not None
                and math.dist(pose[:2], (obj['x'], obj['y'])) < 1.5]
            self.node.get_logger().warn('攻击起点诊断 '+json.dumps(report, ensure_ascii=False))
        except Exception as exc:
            self.node.get_logger().warn('攻击起点诊断未完成：'+str(exc))

    def cancel(self):
        if self.slot is not None:
            self.slot['cancel'] = True
            if self.slot['handle'] is not None:
                try:
                    self.slot['handle'].cancel_goal_async()
                except Exception:
                    pass  # controller's terminal deadline will pause the task

    def effect(self, enabled):
        self.sequence += 1
        self.effect_pub.publish(String(data=json.dumps(dict(seq=self.sequence, led=bool(enabled),
            laser=False, ttl=.7, object_id=getattr(getattr(self, 'core', None), 'object_id', None)))))

    def cache_visual_pan(self, payload):
        # Fixed camera: image-right is positive, ROS pan-left is positive.
        try:
            stamp = float(payload['stamp'])
            if (self.tracking_stopped or payload.get('error') or not 0 <= self.ros_now()-stamp <= 1.5
                    or (self.visual_pan and stamp <= self.visual_pan[0])):
                return
            matches = [float(d['angle_deg']) for d in payload['detections']
                       if d.get('name') == 'monster' and self.fast_gate.confidence <= float(d['conf']) <= 1.]
            if len(matches) == 1 and abs(matches[0]) <= 90.:
                self.visual_pan = stamp, -matches[0]
        except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
            return

    def track_pan(self):
        if self.tracking_stopped or self.node.dry_run:
            return
        now = self.ros_now()
        lock = self.core.object_id if self.active else self.pending_target
        objects = [o for o in self.node.registry.objects
                   if o.get('label') == 'monster' and o.get('state') == 'confirmed'
                   and (lock is None or lock == o['id'])
                   and 0 <= now-max(o.get('last_seen') or 0., o.get('last_confirmed') or 0.) <= 5.]
        pose = self.robot() if objects else None
        pan = None
        if pose is not None:
            x, y, yaw = pose
            obj = min(objects, key=lambda o: (o['id'] != self.tracking_id, math.hypot(o['x']-x, o['y']-y)))
            self.tracking_id = obj['id']
            pan = math.degrees(norm(math.atan2(obj['y']-y, obj['x']-x)-yaw))
        elif self.visual_pan and 0 <= now-self.visual_pan[0] <= 1.5:
            pan = self.visual_pan[1]
        if pan is not None and math.isfinite(pan):
            self.aim(pan)
            self.pan_active = True
        elif self.pan_active:
            self.aim(0.)
            self.pan_active = False
            self.tracking_id = None

    def aim(self, degrees):
        self.sequence += 1
        # Existing bridge accepts pan/tilt/laser. No laser is enabled here.
        self.gimbal_pub.publish(String(data=json.dumps(dict(seq=self.sequence,
            pan=max(-85., min(85., degrees)), tilt=0., laser=False))))

    def event(self, event, data):
        self.node.get_logger().info('攻击演示：%s 对象#%s，已完成%d轮' %
                                    (event, data['object_id'], data['rounds']))
        self.event_pub.publish(String(data=json.dumps(dict(data, event=event, stamp=self.ros_now()))))

    def state(self, data):
        self.state_pub.publish(String(data=json.dumps(dict(data, stamp=self.ros_now()))))

    def finish(self, result, cooldown):
        self.restore_retreat()
        obj = self.target(result['object_id'])
        if obj is not None:
            obj['attack_cooldown_until'] = self.ros_now()+cooldown
            obj['last_attack'] = dict(result, stamp=self.ros_now())
            try:
                self.node.registry.save()
            except OSError as exc:
                self.node.get_logger().error('攻击结果保存失败：'+str(exc))
        self.halted = result['blocked']
        self.retreat_blocked_target = (result['object_id'] if self.halted
            and result['reason'] == 'retreat_distance_insufficient' else None)
        self.retreat_resume_at = None
        self.node._escape_stop()
        self.node.state = 'BLOCKED' if self.halted else 'NAV'
        self.node.wait_until = max(self.node.wait_until, self.ros_now()+2.)
        self.node.semantic_replan_pending = True
        self.node.semantic_replan_urgent = True
        self.result_pub.publish(String(data=json.dumps(dict(result, stamp=self.ros_now()))))
        self.event('finished:'+result['reason'], result)
        self.state(result)

    def shutdown(self):
        self.tracking_stopped = True
        self.halted = True
        self.retreat_blocked_target = None
        self.retreat_resume_at = None
        self.pending_target = None
        self.core.active = False
        self.core.phase = 'SHUTDOWN'
        if hasattr(self, 'restore_retreat'):
            self.restore_retreat()
        self.effect(False)
        self.aim(0.)
        self.cancel()
        self.node._escape_stop()
