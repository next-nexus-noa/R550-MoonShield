"""Dynamic-object evidence and lifecycle rules, independent of ROS."""
import math
from wheeltec_yolo.contact_escape import transform, inverse


def active(obj):
    return obj.get('state') != 'removed' and (obj.get('planning_blocked', False)
        or obj.get('dynamic_active', obj.get('last_confirmed') is not None))


def navigation_objects(objects, now):
    """Temporary retreat leases relax only an artificial monster standoff disk."""
    result = []
    for obj in objects:
        radius = obj.get('retreat_nav_radius', 0.)
        start, end = obj.get('retreat_nav_started', 0.), obj.get('retreat_nav_until', 0.)
        if (obj.get('monster_standoff') and obj.get('source') != 'motion_blocked'
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in (radius, start, end))
                and 0 < radius <= obj.get('planning_radius', 0.)
                and start <= now < end and 0 < end-start <= 60.):
            obj = dict(obj, planning_radius=radius)
        result.append(obj)
    return result


def cell(grid, point):
    x, y = inverse(point, grid['origin'])
    col, row = math.floor(x/grid['resolution']), math.floor(y/grid['resolution'])
    if not (0 <= col < grid['width'] and 0 <= row < grid['height']):
        return -1
    return grid['data'][row*grid['width']+col]


def known_free_ray(grid, start, end):
    length = math.dist(start, end)
    count = max(1, math.ceil(length/(grid['resolution']*.45)))
    return all(0 <= cell(grid, (start[0]+(end[0]-start[0])*i/count,
                               start[1]+(end[1]-start[1])*i/count)) < 50
               for i in range(count+1))


def evidence(scan, laser, obj, grid, radius=.12, margin=.10, allow_inf_clear=False):
    """All interior rays must positively pass the old object disk to say free.

    +inf may clear with explicit opt-in and finite far returns on BOTH sides.
    NaN, -inf, blind range, static walls/unknown and partial FOV never clear.
    """
    x, y = inverse((obj['x'], obj['y']), laser)
    distance = math.hypot(x, y)
    if distance-radius < max(scan.range_min, .20) or distance > 4.:
        return dict(status='unseen', reason='range_or_blind_zone')
    angle = math.atan2(y, x)
    half = math.asin(min(.95, radius*.65/distance))
    if not scan.angle_increment or not scan.ranges:
        return dict(status='unseen', reason='invalid_scan_geometry')
    for edge in (angle-half, angle+half):
        if not any(0 <= (edge+k*2*math.pi-scan.angle_min)/scan.angle_increment <= len(scan.ranges)-1
                   for k in (-1, 0, 1)):
            return dict(status='unseen', reason='outside_scan_fov')
    rays, points = [], []
    reasons = set()
    inf_supported = False
    if allow_inf_clear and math.isfinite(scan.range_max) and scan.range_max > distance+radius+margin:
        sides = [0, 0]
        for i, value in enumerate(scan.ranges):
            delta = math.atan2(math.sin(scan.angle_min+i*scan.angle_increment-angle),
                               math.cos(scan.angle_min+i*scan.angle_increment-angle))
            if (half < abs(delta) <= half+.20 and math.isfinite(value)
                    and max(scan.range_min, distance+radius+margin) < value <= scan.range_max):
                sides[0 if delta < 0 else 1] += 1
        inf_supported = min(sides) >= 2
    for i, value in enumerate(scan.ranges):
        theta = scan.angle_min+i*scan.angle_increment
        delta = math.atan2(math.sin(theta-angle), math.cos(theta-angle))
        if abs(delta) > half:
            continue
        along = distance*math.cos(delta)
        cross = distance*math.sin(delta)
        offset = math.sqrt(max(0., radius*radius-cross*cross))
        near, far = along-offset, along+offset
        if value == math.inf and inf_supported:
            end = transform(((far+margin)*math.cos(theta), (far+margin)*math.sin(theta)), laser)
            clear = known_free_ray(grid, laser[:2], end)
            rays.append('free' if clear else 'unseen')
            reasons.add('supported_no_return' if clear else 'static_map_not_free')
        elif not math.isfinite(value) or not scan.range_min <= value <= scan.range_max:
            rays.append('unseen')
            reasons.add('invalid_return')
        elif value < near-.03:
            rays.append('occluded')
            reasons.add('occluded')
        elif value <= far+.03:
            rays.append('present')
            points.append(transform((value*math.cos(theta), value*math.sin(theta)), laser))
        elif value > far+margin:
            end = transform(((far+margin)*math.cos(theta), (far+margin)*math.sin(theta)), laser)
            clear = known_free_ray(grid, laser[:2], end)
            rays.append('free' if clear else 'unseen')
            if not clear:
                reasons.add('static_map_not_free')
        else:
            rays.append('unseen')
            reasons.add('insufficient_clearance')
    if len(points) >= 3:
        points.sort()
        # Actual returns near the original surface, not a camera-derived depth.
        return dict(status='present', reason='surface_returns', x=sum(p[0] for p in points)/len(points),
                    y=sum(p[1] for p in points)/len(points))
    if len(rays) >= 3 and all(v == 'free' for v in rays):
        return dict(status='free', reason='supported_no_return' if 'supported_no_return' in reasons else 'positive_free_rays')
    return dict(status='occluded' if 'occluded' in rays else 'unseen',
                reason=','.join(sorted(reasons)) or 'too_few_rays', ray_count=len(rays))


def clusters(scan, laser, grid, minimum=4):
    """Candidates outside static obstacles; used only for unique move proposals."""
    groups, current = [], []
    for i, value in enumerate(scan.ranges):
        if not math.isfinite(value) or not max(.25, scan.range_min) <= value <= min(4., scan.range_max):
            if current:
                groups.append(current)
                current = []
            continue
        angle = scan.angle_min+i*scan.angle_increment
        point = transform((value*math.cos(angle), value*math.sin(angle)), laser)
        if current and math.dist(current[-1], point) > .12:
            groups.append(current)
            current = []
        current.append(point)
    if current:
        groups.append(current)
    result = []
    for group in groups:
        if (len(group) < minimum or max(p[0] for p in group)-min(p[0] for p in group) > .65
                or max(p[1] for p in group)-min(p[1] for p in group) > .65):
            continue
        point = (sum(p[0] for p in group)/len(group), sum(p[1] for p in group)/len(group))
        # Keep wall-edge shifts out of association. Unknown is not free.
        if all(0 <= cell(grid, (point[0]+dx, point[1]+dy)) < 50
               for dx in (-.10, 0., .10) for dy in (-.10, 0., .10)):
            result.append(point)
    return result


def frame_updates(scan, laser, objects, grid, object_radius=.12, free_margin=.10, minimum_beams=4, allow_inf_clear=False):
    targets = [o for o in objects if o.get('state') != 'removed' and o.get('source') != 'motion_blocked']
    candidates = clusters(scan, laser, grid, minimum=minimum_beams)
    updates = []
    proposals = {}
    for obj in targets:
        row = dict(object_id=obj['id'], **evidence(scan, laser, obj, grid, radius=object_radius,
                                                margin=free_margin, allow_inf_clear=allow_inf_clear))
        if row['status'] == 'free' and active(obj) and obj.get('last_confirmed') is not None:
            possible = [p for p in candidates if .18 < math.dist(p, (obj['x'], obj['y'])) <= .65
                        and not any(other['id'] != obj['id'] and active(other) and
                            math.dist(p, (other['x'], other['y'])) <= .30 for other in targets)]
            if len(possible) == 1:
                proposals[obj['id']] = possible[0]
        updates.append(row)
    for row in updates:
        point = proposals.get(row['object_id'])
        if point is not None and sum(math.dist(point, p) < .20 for p in proposals.values()) == 1:
            row.update(status='moved', reason='unique_movement_candidate', x=point[0], y=point[1])
        elif point is not None:
            row.update(status='unseen', reason='ambiguous_movement_candidates')
    return updates


class ObjectLifecycle:
    def __init__(self, registry, remove_frames=6, remove_seconds=3., move_frames=3):
        if remove_frames < 1 or move_frames < 1 or not math.isfinite(remove_seconds) or remove_seconds <= 0:
            raise ValueError('动态对象确认帧数和持续时间须为正')
        self.registry = registry
        self.remove_frames, self.remove_seconds, self.move_frames = remove_frames, remove_seconds, move_frames
        self.runs = {}
        self.last_stamp = -math.inf

    def apply(self, payload, now):
        stamp = float(payload['stamp'])
        if (payload.get('frame_id') != 'map' or not math.isfinite(stamp)
                or not 0 <= now-stamp <= 2. or stamp <= self.last_stamp):
            return []
        self.last_stamp = stamp
        events, seen = [], set()
        for row in payload['updates']:
            ident = int(row['object_id'])
            if ident in seen:
                continue
            seen.add(ident)
            obj = next((o for o in self.registry.objects if o['id'] == ident), None)
            if obj is None or obj.get('source') == 'motion_blocked' or obj['state'] == 'removed':
                continue
            status = row['status']
            if status not in ('present', 'free', 'moved', 'occluded', 'unseen'):
                continue
            reset_at = max(obj.get('evidence_reset_at', 0.), obj.get('last_confirmed') or 0., obj.get('last_moved', 0.))
            if stamp < reset_at:
                self.runs.pop(ident, None)
                continue
            obj['visibility'], obj['last_observed'] = status, stamp
            previous = self.runs.get(ident)
            basis = (reset_at, obj['x'], obj['y'])
            was_active = active(obj)
            position = None
            if status in ('present', 'moved'):
                position = (float(row['x']), float(row['y']))
                if not all(math.isfinite(v) for v in position):
                    continue
                if math.dist(position, (obj['x'], obj['y'])) > .70:
                    continue
                obj['last_seen'] = stamp
            same = (previous is not None and previous['status'] == status and previous['basis'] == basis
                    and 0 < stamp-previous['last'] <= 1.5
                    and (position is None or math.dist(position, previous['seed_position']) <= .05))
            run = dict(status=status, count=previous['count']+1 if same else 1,
                       first=previous['first'] if same else stamp, last=stamp, position=position, basis=basis,
                       seed_position=previous['seed_position'] if same else position,
                       positions=((previous['positions'] if same else [])+[position])[-8:])
            run['no_return_frames'] = (previous.get('no_return_frames', 0) if same else 0) + int(
                status == 'free' and row.get('reason') == 'supported_no_return')
            self.runs[ident] = run
            obj['removal_check'] = dict(status=status, reason=row.get('reason', status),
                free_frames=run['count'] if status == 'free' else 0,
                free_seconds=stamp-run['first'] if status == 'free' else 0.,
                no_return_frames=run['no_return_frames'],
                required_frames=self.remove_frames, required_seconds=self.remove_seconds, stamp=stamp)
            event = None
            if status == 'free' and run['count'] >= self.remove_frames and stamp-run['first'] >= self.remove_seconds:
                obj.update(state='removed', dynamic_active=False, planning_blocked=False,
                           removed_at=stamp, removal_reason=(
                               'consecutive_supported_no_return_and_free_rays' if run['no_return_frames']
                               else 'consecutive_direct_free_rays'))
                event = 'removed'
            elif (position is not None and obj.get('last_confirmed') is not None and run['count'] >= self.move_frames
                  and stamp-run['first'] >= (1. if status == 'moved' else 2.)):
                position = (sum(p[0] for p in run['positions'])/len(run['positions']),
                            sum(p[1] for p in run['positions'])/len(run['positions']))
                if math.dist(position, (obj['x'], obj['y'])) < .10-1e-9:
                    continue
                old = (obj['x'], obj['y'])
                reference = (obj.get('confirmed_x', obj['anchor_x']), obj.get('confirmed_y', obj['anchor_y']))
                review = status == 'moved' or math.dist(position, reference) > .25
                obj.update(x=position[0], y=position[1], anchor_x=position[0], anchor_y=position[1],
                           last_moved=stamp)
                if review:
                    obj['state'] = 'needs_review'
                    for duplicate in self.registry.objects:
                        if (duplicate['id'] != ident and duplicate.get('source') != 'motion_blocked'
                                and duplicate.get('label') == 'unknown' and duplicate.get('last_confirmed') is None
                                and math.dist(position, (duplicate['x'], duplicate['y'])) <= .20):
                            duplicate.update(state='removed', dynamic_active=False,
                                             merged_into=ident, removed_at=stamp)
                event = 'moved_review' if review else 'position_updated'
                obj['previous_position'] = list(old)
            if event:
                obj.setdefault('history', []).append(dict(stamp=stamp, event=event, x=obj['x'], y=obj['y']))
                del obj['history'][:-50]
                self.registry.revision += 1
                events.append(dict(object_id=ident, event=event, stamp=stamp, x=obj['x'], y=obj['y'],
                                   affects_planning=was_active or active(obj)))
                if event == 'removed':
                    events[-1]['removal_evidence'] = dict(obj['removal_check'])
                self.runs.pop(ident, None)
        # Missing rows also break consecutive confirmation.
        self.runs = {key: value for key, value in self.runs.items() if key in seen}
        if events:
            self.registry.save()
        return events


def overlay(info, data, objects, radius=.15):
    result = list(data)
    q = info.origin.orientation
    origin = (info.origin.position.x, info.origin.position.y,
              math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)))
    res = info.resolution
    for obj in objects:
        if not active(obj):
            continue
        x, y = inverse((obj['x'], obj['y']), origin)
        r = obj.get('planning_radius', radius)
        for row in range(max(0, math.floor((y-r)/res)), min(info.height, math.ceil((y+r)/res))):
            for col in range(max(0, math.floor((x-r)/res)), min(info.width, math.ceil((x+r)/res))):
                if math.hypot((col+.5)*res-x, (row+.5)*res-y) <= r:
                    result[row*info.width+col] = 100
    return result
