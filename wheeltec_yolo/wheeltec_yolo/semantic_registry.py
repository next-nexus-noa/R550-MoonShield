"""Small, ROS-independent registry for a single-map demonstration."""
import json
import math
import os
from pathlib import Path


class SemanticRegistry:
    def __init__(self, filename, radius=0.3):
        self.path = Path(filename).expanduser()
        self.archive_path = self.path.with_name(self.path.stem+'_removed.json')
        self.removed_history = []
        self.archive_dirty = False
        if self.archive_path.exists():
            self.removed_history = json.loads(self.archive_path.read_text(encoding='utf-8')).get('removed_objects', [])
        self.radius = radius
        self.objects = []
        next_id = 1
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding='utf-8'))
            self.objects = data['objects']
            next_id = int(data.get('next_id', 1))
            # History is not proof that objects are still present after restarting.
            for obj in self.objects:
                for field in ('retreat_nav_radius', 'retreat_nav_started', 'retreat_nav_until'):
                    obj.pop(field, None)  # a previous process cannot authorize a new retreat
                if obj['state'] != 'removed':
                    obj['state'] = 'needs_review'
                obj.setdefault('dynamic_active', obj.get('last_confirmed') is not None and obj['state'] != 'removed')
                obj.setdefault('anchor_x', obj['x'])
                obj.setdefault('anchor_y', obj['y'])
                if (obj.get('source') == 'motion_blocked' and not obj.get('verified_blocked', False)
                        and obj.get('restriction_policy') != 'patrol_avoid_requested'):
                    obj['planning_blocked'] = False  # migrate legacy inferred exclusions
        self.next_id = max(next_id, max((o['id'] for o in self.objects+self.removed_history), default=0)+1)
        self._archive_removed()
        self.revision = 0

    def _allocate_id(self):
        ident = max(self.next_id, max((o['id'] for o in self.objects), default=0)+1)
        self.next_id = ident+1
        return ident

    def _archive_removed(self):
        archived = {o['id'] for o in self.removed_history}
        for obj in self.objects:
            if obj.get('state') == 'removed' and obj['id'] not in archived:
                self.removed_history.append(json.loads(json.dumps(obj)))
                self.archive_dirty = True
                archived.add(obj['id'])
        self.objects[:] = [o for o in self.objects if o.get('state') != 'removed']

    def observe(self, x, y, now):
        matches = [o for o in self.objects
                   if o.get('state') != 'removed' and o.get('source') != 'motion_blocked'
                   and math.hypot(o['anchor_x'] - x, o['anchor_y'] - y) <= self.radius]
        obj = min(matches, key=lambda o: math.hypot(o['anchor_x']-x, o['anchor_y']-y)) if matches else None
        if obj is None:
            obj = dict(id=self._allocate_id(),
                       label='unknown', state='unknown', x=x, y=y, anchor_x=x, anchor_y=y,
                       last_seen=now, last_confirmed=None)
            self.objects.append(obj)
        else:
            # Raw laser centroids must not drag the identity through a chain of
            # nearby observations or move an already-confirmed semantic marker.
            obj.update(last_observed_x=x, last_observed_y=y, last_seen=now)
        return obj

    def confirm(self, obj, label, now):
        history = obj.setdefault('history', [])
        history.append(dict(stamp=now, label=label, x=obj['x'], y=obj['y']))
        del history[:-50]
        obj['label'] = label
        obj['evidence_reset_at'] = now
        obj['state'] = 'needs_review' if label == 'unknown' else 'confirmed'
        if label != 'unknown':
            obj['last_confirmed'] = now
            obj.update(dynamic_active=True, confirmed_x=obj['x'], confirmed_y=obj['y'])
        self.revision += 1
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._archive_removed()
        if self.removed_history and (self.archive_dirty or not self.archive_path.exists()):
            archive_temp = self.archive_path.with_suffix('.json.tmp')
            archive_temp.write_text(json.dumps(dict(version=1, removed_objects=self.removed_history),
                                              ensure_ascii=False, indent=2), encoding='utf-8')
            os.replace(archive_temp, self.archive_path)
            self.archive_dirty = False
        temp = self.path.with_suffix(self.path.suffix + '.tmp')
        temp.write_text(json.dumps(dict(version=2, next_id=self.next_id, objects=self.objects),
                                   ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(temp, self.path)

    def import_blocked(self, payload):
        """Import inferred exclusions, never turn them into visual confirmations."""
        if payload.get('frame_id') != 'map':
            raise ValueError('受阻记录必须为map坐标系')
        count = 0
        for region in payload.get('regions', []):
            x, y, radius = (float(region[k]) for k in ('x', 'y', 'radius'))
            if not all(math.isfinite(v) for v in (x, y, radius)) or not 0 < radius <= 1.0:
                continue
            existing = next((o for o in self.objects if o.get('source') == 'motion_blocked'
                             and math.hypot(o['x']-x, o['y']-y) <= .20), None)
            if existing is not None:
                if existing.get('restriction_policy') != 'patrol_avoid_requested':
                    existing.update(planning_blocked=True, restriction_policy='patrol_avoid_requested',
                                    planning_radius=max(radius, existing.get('planning_radius', 0)))
                    count += 1
                continue
            obj = dict(id=self._allocate_id(),
                       x=x, y=y, anchor_x=x, anchor_y=y, label='obstacle', state='needs_review',
                       source='motion_blocked', confidence='suspected',
                       verified_blocked=bool(region.get('verified_blocked', False)),
                       planning_blocked=True, restriction_policy='patrol_avoid_requested',
                       planning_radius=radius, last_seen=float(region.get('stamp', 0)),
                       last_confirmed=None, reason=region.get('reason', 'motion_blocked'))
            self.objects.append(obj)
            count += 1
        if count:
            self.revision += 1
            self.save()
        return count

    def mark_blocked(self, pose, velocity, now):
        direction = 1 if velocity > 0 else -1
        region = dict(x=pose[0]+direction*.4*math.cos(pose[2]),
                      y=pose[1]+direction*.4*math.sin(pose[2]), radius=.20,
                      stamp=now, reason='commanded_motion_without_map_progress')
        return self.import_blocked(dict(frame_id='map', regions=[region]))


def path_crosses_blocked(objects, points, padding=.25):
    for obj in objects:
        if not obj.get('planning_blocked'):
            continue
        if not points:
            continue
        limit = obj.get('planning_radius', .20)+padding
        previous_distance = math.hypot(points[0][0]-obj['x'], points[0][1]-obj['y'])
        escaping = previous_distance <= limit
        for a, b in zip(points, points[1:]):
            dx, dy = b[0]-a[0], b[1]-a[1]
            denom = dx*dx+dy*dy
            t = max(0., min(1., ((obj['x']-a[0])*dx+(obj['y']-a[1])*dy)/denom)) if denom else 0.
            nearest = math.hypot(a[0]+t*dx-obj['x'], a[1]+t*dy-obj['y'])
            end_distance = math.hypot(b[0]-obj['x'], b[1]-obj['y'])
            if escaping:
                if nearest < previous_distance-0.01:
                    return True
                previous_distance = end_distance
                if end_distance > limit:
                    escaping = False
            elif nearest <= limit:
                return True
        if escaping:
            return True  # a path ending inside is not an escape route
    return False


class SemanticAlarmFilter:
    """Suppress only live, confirmed objects from the current semantic publisher."""
    def __init__(self, radius=0.30, ttl=180.0, lease=3.0):
        self.radius, self.ttl, self.lease = radius, ttl, lease
        self.objects = []
        self.updated = -math.inf

    def update(self, payload, now):
        self.objects = []
        if not isinstance(payload, dict):
            raise ValueError('semantic snapshot must be a mapping')
        if payload.get('frame_id') != 'map' or not 0 <= now-float(payload['stamp']) <= self.lease:
            return
        objects = payload['objects']
        if not isinstance(objects, list):
            raise ValueError('objects must be a list')
        valid = []
        for obj in objects:
            if (obj.get('state') == 'confirmed'
                    and obj.get('label') in ('obstacle', 'ultraman', 'monster')
                    and obj.get('last_confirmed') is not None
                    and all(math.isfinite(float(obj[k])) for k in ('x', 'y', 'last_seen'))):
                item = dict(obj)
                for key in ('x', 'y', 'last_seen'):
                    item[key] = float(item[key])
                valid.append(item)
        self.objects = valid
        self.updated = now

    def match(self, x, y, now):
        if not 0 <= now-self.updated <= self.lease:
            return None
        candidates = [o for o in self.objects
                      if 0 <= now-float(o['last_seen']) <= self.ttl
                      and math.hypot(float(o['x'])-x, float(o['y'])-y) <= self.radius]
        return min(candidates, key=lambda o: math.hypot(o['x']-x, o['y']-y)) if candidates else None


class InspectionVotes:
    def __init__(self, start):
        self.start = start
        self.last_stamp = -math.inf
        self.messages = 0
        self.votes = {'ultraman': 0, 'monster': 0}

    def add(self, payload, now, expected_angle, tolerance=15.0):
        stamp = float(payload['stamp'])
        if not math.isfinite(stamp) or stamp <= self.last_stamp or stamp < self.start or not 0 <= now-stamp <= 2:
            return
        # Missing/invalid detector output must not be treated as an empty result.
        detections = payload['detections']
        if not isinstance(detections, list) or payload.get('error'):
            return
        self.last_stamp = stamp
        self.messages += 1
        labels = set()
        for d in detections:
            if (d.get('name') in self.votes and float(d.get('conf', 0)) >= 0.5
                    and abs(float(d.get('angle_deg', 180))-expected_angle) <= tolerance):
                labels.add(d['name'])
        for label in labels:
            self.votes[label] += 1

    def result(self):
        # Conflicting identities are sent for review, not arbitrarily assigned.
        winners = [label for label, count in self.votes.items() if count >= 3]
        if len(winners) == 1:
            return winners[0]
        if len(winners) > 1 or self.messages < 3:
            return 'unknown'
        return 'obstacle'
