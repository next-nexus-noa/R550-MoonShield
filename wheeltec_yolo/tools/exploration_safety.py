"""Geometry and movement checks for conservative frontier dispatch."""
import math
from collections import deque


def grid_cell(info, x, y):
    q = info.origin.orientation
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
    dx, dy = x-info.origin.position.x, y-info.origin.position.y
    c, s = math.cos(yaw), math.sin(yaw)
    return math.floor((c*dx+s*dy)/info.resolution), math.floor((-s*dx+c*dy)/info.resolution)


def free_disk(info, data, x, y, radius=.18):
    gx, gy = grid_cell(info, x, y)
    n = math.ceil(radius/info.resolution)
    for dy in range(-n, n+1):
        for dx in range(-n, n+1):
            if math.hypot(dx, dy)*info.resolution > radius:
                continue
            cx, cy = gx+dx, gy+dy
            if not (0 <= cx < info.width and 0 <= cy < info.height):
                return False
            if not 0 <= data[cy*info.width+cx] < 50:
                return False
    return True


def path_hits(points, regions, now, padding=.12):
    for region in regions:
        if region.get('confidence') == 'suspected' and not region.get('verified_blocked', False):
            continue  # motion disagreement is not proof of an obstacle
        if now > region['expires']:
            continue
        for a, b in zip(points, points[1:]):
            dx, dy = b[0]-a[0], b[1]-a[1]
            den = dx*dx+dy*dy
            t = max(0., min(1., ((region['x']-a[0])*dx+(region['y']-a[1])*dy)/den)) if den else 0.
            if math.hypot(a[0]+t*dx-region['x'], a[1]+t*dy-region['y']) <= region['radius']+padding:
                return True
    return False


class MotionCheck:
    def __init__(self, now, pose):
        self.positions = deque([(now, pose)])
        self.commands = deque()
        self.direction = 0
        self.expected = 0.

    def command(self, now, velocity):
        if self.commands and now < self.commands[-1][0]:
            return
        self.commands.append((now, velocity))

    def blocked(self, now, pose, velocity, command_age, timeout=6.):
        stamp = now-command_age
        if command_age >= 0 and (not self.commands or stamp > self.commands[-1][0]):
            self.command(stamp, velocity)
        self.positions.append((now, pose))
        start = now-timeout
        # Keep one sample before window start for coverage and command integration.
        while len(self.positions) > 1 and self.positions[1][0] <= start:
            self.positions.popleft()
        while len(self.commands) > 1 and self.commands[1][0] <= start:
            self.commands.popleft()
        if timeout <= 0 or self.positions[0][0] > start+0.05:
            return False
        expected, signed = 0., 0.
        events = list(self.commands)
        for i, (t, v) in enumerate(events):
            end = min(now, t+1., events[i+1][0] if i+1 < len(events) else now)
            duration = max(0., end-max(start, t))
            if abs(v) >= .03:
                expected += abs(v)*duration
                signed += v*duration
        self.expected = expected
        self.direction = 1 if signed > 0 else -1
        anchor = self.positions[0][1]
        excursion = max(math.hypot(p[0]-anchor[0], p[1]-anchor[1]) for _, p in self.positions)
        return (0 <= command_age <= 1.0 and expected >= .15
                and abs(signed) >= .6*expected and excursion < .06)


def visible_unknown(info, data, x, y, radius=1.0):
    """Count distinct first unknown cells visible along rays; walls stop rays."""
    found = set()
    for i in range(48):
        angle = i*2*math.pi/48
        for k in range(1, math.ceil(radius/(info.resolution*.5))+1):
            d = k*info.resolution*.5
            gx, gy = grid_cell(info, x+d*math.cos(angle), y+d*math.sin(angle))
            if not (0 <= gx < info.width and 0 <= gy < info.height):
                break
            index = gy*info.width+gx
            value = data[index]
            if value >= 50:
                break
            if value < 0:
                found.add(index)
                break
    return len(found)


def target_score(distance, gain, repeated=0):
    # Larger is better. A gain of 10 cells offsets roughly 1m of travel.
    return gain/(1.+distance)-5.*distance-10.*repeated
