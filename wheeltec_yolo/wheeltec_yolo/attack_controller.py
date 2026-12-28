"""Mobile monster encounter demo. Effects are LED commands, never laser fire.

The controller owns one Nav2 action at a time through a small adapter. All
termination/replanning waits for action RESULTS, not cancel acknowledgements.
"""
import math


DEFAULTS = dict(attack_enabled=True, attack_until_lost=True, attack_rounds=3, attack_round_duration=2.,
    attack_timeout=30., attack_lost_timeout=5., attack_distance=1.2,
    attack_min_distance=.8, attack_cooldown=60., attack_plan_timeout=3.,
    attack_radar_timeout=5.,
    attack_cancel_timeout=8., attack_confidence=.5, attack_pose_grace=3.,
    attack_stall_timeout=3., attack_motion_retries=2)


def norm(value):
    return math.atan2(math.sin(value), math.cos(value))


def update_standoff(obj, minimum):
    """Keep confirmed monsters away from ordinary patrol as well as attacks."""
    if obj.get('source') == 'motion_blocked':
        return
    if obj.get('label') == 'monster':
        if not obj.get('monster_standoff'):
            obj['monster_previous_radius'] = obj.get('planning_radius')
        obj['monster_standoff'] = True
        obj['planning_radius'] = max(minimum, obj.get('monster_previous_radius') or 0.)
    elif obj.get('label') in ('obstacle', 'ultraman') and obj.pop('monster_standoff', False):
        original = obj.pop('monster_previous_radius', None)
        if original is None:
            obj.pop('planning_radius', None)
        else:
            obj['planning_radius'] = original


class AttackController:
    def __init__(self, port, settings=None):
        self.port = port
        self.cfg = dict(DEFAULTS, **(settings or {}))
        for key, value in self.cfg.items():
            if key not in ('attack_enabled', 'attack_until_lost') and (not math.isfinite(float(value)) or float(value) <= 0):
                raise ValueError(key+' must be positive and finite')
        if int(self.cfg['attack_rounds']) != self.cfg['attack_rounds']:
            raise ValueError('attack_rounds must be an integer')
        if int(self.cfg['attack_motion_retries']) != self.cfg['attack_motion_retries']:
            raise ValueError('attack_motion_retries must be an integer')
        if self.cfg['attack_distance'] <= self.cfg['attack_min_distance']+.2:
            raise ValueError('attack_distance must exceed attack_min_distance by >0.2m')
        self.active = False
        self.phase = 'IDLE'
        self.last_detection_stamp = -math.inf
        self.vision_present = False

    def start(self, obj):
        if (not self.cfg['attack_enabled'] or self.active or self.port.busy()
                or obj.get('label') != 'monster' or obj.get('state') != 'confirmed'
                or obj.get('attack_cooldown_until', 0.) > self.port.ros_now()):
            return False
        self.object_id = obj['id']
        self.active = True
        self.phase = 'SELECT'
        self.started = self.last_seen = self.last_tick = self.port.now()
        self.last_visual_frame = self.started
        self.last_radar_received = self.started
        self.last_motion = -math.inf
        self.previous_pose = self.port.robot()
        self.rounds = 0
        self.pulse_time = 0.
        self.leg = 0
        self.pending = None
        self.retreat_prepared = False
        self.attack_prepared = False
        self.motion_retries = 0
        self.avoid_goals = []
        self.last_detection_stamp = -math.inf
        self.vision_present = True  # entered immediately after confirmed inspection
        self.port.effect(False)
        self.port.event('started', self.snapshot())
        return True

    def snapshot(self):
        return dict(active=self.active, phase=self.phase,
            object_id=getattr(self, 'object_id', None), rounds=getattr(self, 'rounds', 0),
            total=0 if self.cfg['attack_until_lost'] else int(self.cfg['attack_rounds']),
            moving_effect_seconds=getattr(self, 'pulse_time', 0.),
            until_target_lost=self.cfg['attack_until_lost'],
            motion_retries=getattr(self, 'motion_retries', 0),
            stationary_seconds=max(0., self.port.now()-getattr(self, 'motion_at', self.port.now()))
                if self.phase in ('MOVE', 'RETREAT', 'STATIONARY') else 0.,
            pending_reason=self.pending[1] if getattr(self, 'pending', None) else None)

    def observe(self, payload):
        if not self.active:
            return
        try:
            stamp = float(payload['stamp'])
            if (not math.isfinite(stamp) or stamp <= self.last_detection_stamp
                    or not 0 <= self.port.ros_now()-stamp <= 1.5 or payload.get('error')):
                return
            self.last_detection_stamp = stamp
            if not isinstance(payload.get('detections'), list):
                return
            self.last_visual_frame = self.port.now()
            self.vision_present = False
            obj, pose = self.port.target(self.object_id), self.port.robot()
            if obj is None or pose is None:
                return
            expected = -math.degrees(norm(math.atan2(obj['y']-pose[1], obj['x']-pose[0])-pose[2]))
            for detection in payload['detections']:
                if (detection.get('name') == 'monster'
                        and float(detection.get('conf', 0.)) >= self.cfg['attack_confidence']
                        and abs(float(detection.get('angle_deg', 180.))-expected) <= 15.):
                    self.last_seen = self.port.now()
                    self.vision_present = True
                    return
        except (KeyError, TypeError, ValueError, OverflowError):
            return

    def stop(self, reason='operator_stop'):
        if self.active:
            self._interrupt('finish', reason, blocked=reason in ('operator_stop', 'detector_unavailable', 'radar_unavailable'))

    def _interrupt(self, mode, reason='', blocked=False):
        self.port.effect(False)
        self.pending = (mode, reason, blocked)
        self.phase = 'CANCELING'
        self.deadline = self.port.now()+self.cfg['attack_cancel_timeout']
        if self.port.busy():
            self.port.cancel()
        else:
            self._after_cancel()

    def _after_cancel(self):
        mode, reason, blocked = self.pending
        self.pending = None
        if mode == 'finish':
            self._finish(reason, blocked)
        elif mode == 'stationary':
            self._stationary(reason)
        elif mode == 'next_candidate':
            self._next_candidate()
        elif mode == 'pose_wait':
            self.phase = 'POSE_WAIT'
            self.deadline = self.pose_missing_since+self.cfg['attack_pose_grace']
        else:
            self._select(mode == 'retreat')

    def _pose_lost(self):
        self.pose_missing_since = self.port.now()
        self.pose_good_frames = 0
        self.port.event('localization_wait', self.snapshot())
        self._interrupt('pose_wait', 'localization_temporarily_unavailable')

    def _finish(self, reason, blocked=False):
        self.port.effect(False)
        self.active = False
        self.phase = 'FINISHED'
        self.port.finish(dict(self.snapshot(), reason=reason, blocked=blocked,
                              elapsed=self.port.now()-self.started), self.cfg['attack_cooldown'])

    def _select(self, retreat=False):
        self.retreat = retreat
        obj, pose = self.port.target(self.object_id), self.port.robot()
        if obj is None:
            self._finish('target_removed')
            return
        if pose is None:
            self._pose_lost()
            return
        self.anchor = (obj['x'], obj['y'])
        if not self.attack_prepared and hasattr(self.port, 'prepare_attack'):
            self.port.prepare_attack(self.object_id)
            self.attack_prepared = True
            self.phase, self.deadline = 'ATTACK_MAP_WAIT', self.port.now()+2.
            return
        self.port.event('retreat_requested' if retreat else 'move_requested', self.snapshot())
        if retreat and not self.attack_prepared and not self.retreat_prepared and hasattr(self.port, 'prepare_retreat'):
            self.port.prepare_retreat(self.object_id)
            self.retreat_prepared = True
            self.phase, self.deadline = 'RETREAT_MAP_WAIT', self.port.now()+2.
            return
        self.options = self.port.candidates(pose, self.anchor, retreat, self.leg, self.cfg)
        self.options = [option for option in self.options if all(
            math.dist(option[:2], previous[:2]) >= .12 for previous in self.avoid_goals)]
        self._next_candidate()

    def _stationary(self, reason):
        # Enter only after Nav2 has relinquished the goal. No chassis commands.
        self.port.effect(False)
        self.phase = 'STATIONARY'
        self.motion_at = self.port.now()
        self.motion_anchor = self.port.robot()
        self.deadline = self.motion_at + 6.
        self.port.event('stationary_demo:' + reason, self.snapshot())

    def _next_candidate(self):
        if not self.options:
            if self.retreat:
                self._finish('retreat_position_unavailable', blocked=True)
            else:
                self._stationary('attack_position_unavailable')
            return
        self.goal = self.options.pop(0)
        self.phase = 'PLAN_RETREAT' if self.retreat else 'PLAN_ATTACK'
        self.deadline = self.port.now()+self.cfg['attack_plan_timeout']
        self.port.send('plan', self.goal, self.on_action)

    def on_action(self, kind, status, path=None):
        if not self.active:
            return
        if status is None:
            # Transport loss gives no proof the old robot action has ended.
            self._finish('navigation_terminal_unknown', blocked=True)
            return
        if self.phase == 'CANCELING':
            if status not in (4, 5, 6):
                self._finish('navigation_terminal_unknown', blocked=True)
            else:
                self._after_cancel()
            return
        if kind == 'plan':
            obj, pose = self.port.target(self.object_id), self.port.robot()
            if obj is None or obj.get('state') == 'removed':
                self._finish('target_removed')
                return
            if pose is None:
                self._pose_lost()
                return
            if not self.retreat and math.dist(pose[:2], (obj['x'], obj['y'])) < self.cfg['attack_min_distance']:
                self._select(True)
                return
            if not self.retreat and (obj.get('label') != 'monster' or obj.get('state') != 'confirmed'):
                self._finish('target_needs_review')
                return
            if math.dist((obj['x'], obj['y']), self.anchor) > .15:
                self._select(self.retreat)
                return
            if status != 4 or not self.port.path_ok(path, self.goal, self.anchor, self.retreat, self.cfg):
                self._next_candidate()
                return
            self.phase = 'RETREAT' if self.retreat else 'MOVE'
            self.nav_start = pose
            self.motion_anchor = pose
            self.motion_at = self.port.now()
            self.port.event('path_validated', self.snapshot())
            self.port.send('nav', self.goal, self.on_action)
        else:
            self.port.effect(False)
            if not self.retreat and status == 6:
                self._stationary('attack_navigation_failed')
                return
            if status != 4:
                self._finish('retreat_navigation_failed' if self.retreat else 'attack_navigation_failed',
                             blocked=self.retreat)
                return
            self.leg += 1
            pose, obj = self.port.robot(), self.port.target(self.object_id)
            if not self.retreat and pose is not None and math.dist(pose[:2], self.nav_start[:2]) < .02:
                self._stationary('goal_within_tolerance')
                return
            self.motion_retries = 0
            self.avoid_goals.clear()
            if self.retreat and pose is None:
                self._pose_lost()
                return
            if self.retreat and (obj is None or
                    math.hypot(pose[0]-obj['x'], pose[1]-obj['y']) < self.cfg['attack_min_distance']+.1):
                self._finish('retreat_distance_insufficient', blocked=True)
                return
            if self.retreat and not self.attack_prepared and hasattr(self.port, 'restore_retreat'):
                self.port.restore_retreat()
                self.retreat_prepared = False
                self.phase, self.deadline = 'STANDOFF_WAIT', self.port.now()+2.
                return
            self.phase = 'SELECT'

    def tick(self):
        if not self.active:
            return
        now = self.port.now()
        dt, self.last_tick = max(0., min(.5, now-self.last_tick)), now
        if self.phase == 'CANCELING':
            if now > self.deadline:
                self._finish('navigation_cancel_timeout', blocked=True)
            self.port.state(self.snapshot())
            return
        if self.phase == 'POSE_WAIT':
            self.port.effect(False)
            pose = self.port.robot()
            self.pose_good_frames = self.pose_good_frames+1 if pose is not None else 0
            if not self.cfg['attack_until_lost'] and now-self.started >= self.cfg['attack_timeout']:
                self._finish('timeout_during_localization_wait', blocked=True)
            elif self.pose_good_frames >= 2:
                self.previous_pose = pose
                self.port.event('localization_recovered', self.snapshot())
                obj = self.port.target(self.object_id)
                if obj is None:
                    self._finish('target_removed')
                else:
                    self._select(math.dist(pose[:2], (obj['x'], obj['y'])) < self.cfg['attack_min_distance'])
            elif now >= self.deadline:
                self._finish('localization_unavailable', blocked=True)
            self.port.state(self.snapshot())
            return
        obj, pose = self.port.target(self.object_id), self.port.robot()
        if obj is None or obj.get('state') == 'removed':
            self.stop('target_removed')
            return
        if pose is None:
            self._pose_lost()
            return
        distance = math.hypot(pose[0]-obj['x'], pose[1]-obj['y'])
        if not self.cfg['attack_until_lost'] and now-self.started >= self.cfg['attack_timeout']:
            self._interrupt('finish', 'timeout', blocked=distance < self.cfg['attack_min_distance'])
            return
        if self.phase == 'ATTACK_MAP_WAIT':
            # Both direct attack and close-target retreat must let the Nav2
            # map consume the physical-radius lease before submitting a plan.
            self.port.effect(False)
            if now >= self.deadline:
                self._select(distance < self.cfg['attack_min_distance'])
            self.port.state(self.snapshot())
            return
        if self.phase == 'RETREAT' and distance >= self.cfg['attack_min_distance']+.1:
            self.port.event('retreat_clearance_reached', self.snapshot())
            self._interrupt('move', 'retreat_clearance_reached')
            return
        retreating = self.phase in ('RETREAT', 'PLAN_RETREAT', 'RETREAT_MAP_WAIT')
        if distance < self.cfg['attack_min_distance'] and not retreating:
            self.motion_retries = 0
            self.avoid_goals.clear()
            self._interrupt('retreat', 'target_too_close')
            return
        if not retreating and (obj.get('label') != 'monster' or obj.get('state') != 'confirmed'):
            self.stop('target_needs_review')
            return
        radar_fresh = 0 <= self.port.ros_now()-obj.get('last_observed', -math.inf) <= 2.
        if radar_fresh:
            self.last_radar_received = now
        if self.cfg['attack_until_lost'] and now-self.last_radar_received >= self.cfg['attack_radar_timeout']:
            self.stop('radar_unavailable')
            return
        if not self.cfg['attack_until_lost'] and not retreating and now-self.last_seen >= self.cfg['attack_lost_timeout']:
            self.stop('detector_unavailable' if now-self.last_visual_frame >= self.cfg['attack_lost_timeout']
                      else 'target_lost')
            return
        if self.previous_pose is not None and math.dist(pose[:2], self.previous_pose[:2]) >= .005:
            self.last_motion = now
        self.previous_pose = pose
        if self.phase in ('MOVE', 'RETREAT'):
            if (math.dist(pose[:2], self.motion_anchor[:2]) >= .02
                    or abs(norm(pose[2]-self.motion_anchor[2])) >= math.radians(5)):
                self.motion_anchor, self.motion_at = pose, now
            if now-self.motion_at >= self.cfg['attack_stall_timeout']:
                self.motion_retries += 1
                self.avoid_goals.append(self.goal)
                self.port.event('motion_stalled_replan', self.snapshot())
                if self.motion_retries > self.cfg['attack_motion_retries']:
                    self._interrupt('finish' if retreating else 'stationary', 'motion_stalled', blocked=retreating)
                else:
                    self._interrupt('retreat' if self.phase == 'RETREAT' else 'move', 'motion_stalled')
                return
        bearing = norm(math.atan2(obj['y']-pose[1], obj['x']-pose[0])-pose[2])
        stationary = self.phase == 'STATIONARY'
        if stationary:
            if (self.motion_anchor is None or self.port.moving()
                    or math.dist(pose[:2], self.motion_anchor[:2]) >= .02
                    or abs(norm(pose[2]-self.motion_anchor[2])) >= math.radians(5)):
                self.motion_anchor, self.motion_at = pose, now
            if now >= self.deadline:
                self.motion_retries = 0
                self.avoid_goals.clear()
                self._interrupt('move', 'stationary_retry')
                return
        if (self.phase in ('PLAN_ATTACK', 'MOVE', 'PLAN_RETREAT', 'RETREAT')
                and math.dist((obj['x'], obj['y']), self.anchor) > .15):
            self._interrupt('retreat' if retreating else 'move', 'target_moved')
            return
        if self.phase in ('RETREAT_MAP_WAIT', 'STANDOFF_WAIT', 'ATTACK_MAP_WAIT'):
            self.port.effect(False)
            if now >= self.deadline:
                self._select(self.phase == 'RETREAT_MAP_WAIT')
        elif self.phase == 'SELECT':
            self._select(False)
        elif self.phase.startswith('PLAN_') and now > self.deadline:
            self._interrupt('next_candidate', 'planning_timeout')
        else:
            target_present = (radar_fresh and obj.get('visibility') == 'present') if self.cfg['attack_until_lost'] else (
                self.vision_present and now-self.last_seen <= 1.5)
            ready = ((self.phase == 'MOVE' and now-self.last_motion <= .7 and self.port.moving())
                     or (stationary and now-self.motion_at >= .5 and not self.port.busy()))
            firing = (ready and target_present
                and self.cfg['attack_min_distance'] <= distance <= self.cfg['attack_distance']+.4
                and abs(bearing) <= math.radians(85))
            self.port.effect(firing)
            if firing:
                self.pulse_time += dt
                if self.pulse_time >= self.cfg['attack_round_duration']:
                    self.rounds += 1
                    self.pulse_time = 0.
                    self.port.event('round_completed', self.snapshot())
                    completed = not self.cfg['attack_until_lost'] and self.rounds >= self.cfg['attack_rounds']
                    if completed or not stationary:
                        self._interrupt('finish' if completed else 'move', 'completed' if completed else '')
        self.port.state(self.snapshot())
