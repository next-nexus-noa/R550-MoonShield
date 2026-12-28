"""Conservative straight reverse checks, independent of ROS.

Only shallow overlap at the FRONT of the original footprint may be exited.
Rear/side overlap, unknown cells, missing laser coverage and new obstacles veto.
The rectangle is the bounding box of Nav2's actual published footprint.
"""
import math
from collections import deque


def transform(point, pose):
    x, y = point
    if len(pose) == 4:
        y *= pose[3]  # upside-down planar lidar has reflected scan angles
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return pose[0] + c*x - s*y, pose[1] + s*x + c*y


def inverse(point, pose):
    x, y = point[0]-pose[0], point[1]-pose[1]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return c*x+s*y, (-s*x+c*y)*(pose[3] if len(pose) == 4 else 1)


def samples(lo, hi, step):
    count = max(1, math.ceil((hi-lo)/step))
    return [lo+(hi-lo)*i/count for i in range(count+1)]


def ray_intersects(origin, direction, rect, maximum):
    near, far = 0., maximum
    for position, velocity, low, high in zip(origin, direction, rect[::2], rect[1::2]):
        if abs(velocity) < 1e-12:
            if not low <= position <= high:
                return False
            continue
        a, b = (low-position)/velocity, (high-position)/velocity
        near, far = max(near, min(a, b)), min(far, max(a, b))
        if near > far:
            return False
    return far >= 0


def observed_free(scan, laser_pose, point):
    """Positive free-ray evidence, including adjacent rays; no near-blind inference."""
    x, y = inverse(point, laser_pose)
    distance = math.hypot(x, y)
    if (not math.isfinite(scan.range_min) or not math.isfinite(scan.range_max)
            or not math.isfinite(scan.angle_increment) or scan.angle_increment == 0
            or distance < scan.range_min+.02 or distance+.03 >= scan.range_max):
        return False
    raw = (math.atan2(y, x)-scan.angle_min)/scan.angle_increment
    index = next((round(raw+k*2*math.pi/scan.angle_increment) for k in (-1, 0, 1)
                  if 0 <= round(raw+k*2*math.pi/scan.angle_increment) < len(scan.ranges)), None)
    if index is None:
        return False
    for i in range(index-1, index+2):
        if abs(scan.angle_increment)*len(scan.ranges) >= 2*math.pi-.03:
            i %= len(scan.ranges)
        if not 0 <= i < len(scan.ranges):
            return False
        value = scan.ranges[i]
        if value == math.inf:
            value = scan.range_max
        if not math.isfinite(value) or not scan.range_min <= value <= scan.range_max or value < distance+.03:
            return False
    return True


class RecentFreeScans:
    """Short-lived, odometry-fixed free-ray observations, never persisted to disk.

    History is auxiliary evidence, not proof against a new object entering the
    current near blind zone. Current map and all currently visible obstacles
    still veto. Each queried point must have been OUTSIDE the old lidar blind zone.
    """
    def __init__(self, ttl=30.):
        self.ttl = ttl
        self.views = deque(maxlen=256)

    def add(self, scan, laser_odom, observed_at):
        if self.views:
            old_time, old_pose, _ = self.views[-1]
            moved = math.hypot(laser_odom[0]-old_pose[0], laser_odom[1]-old_pose[1])
            angle = abs(math.atan2(math.sin(laser_odom[2]-old_pose[2]), math.cos(laser_odom[2]-old_pose[2])))
            elapsed = observed_at-old_time
            if elapsed > 0 and (moved > max(.15, elapsed*.8) or angle > max(.3, elapsed*1.5)):
                self.views.clear()  # discontinuous odometry is not reusable free-space evidence
            if observed_at <= old_time or (observed_at-old_time < .5 and moved < .025 and angle < .05):
                return
        self.views.append((observed_at, laser_odom, scan))
        while self.views and observed_at-self.views[0][0] > self.ttl:
            self.views.popleft()

    def clear(self, point_odom, now):
        return any(0 <= now-stamp <= self.ttl and observed_free(scan, pose, point_odom)
                   for stamp, pose, scan in reversed(self.views))


def check_corridor(bounds, distance, grid, base_pose, scan, laser_pose,
                   padding=.02, contact_depth=.06, require_contact=True, blind_clear=None):
    """Return (safe, reason). Grid and base_pose share a fixed coordinate frame.

    grid = {width,height,resolution,origin:(x,y,yaw),data}; scan is a LaserScan-
    shaped object; laser_pose is scan origin in the CURRENT base frame.
    No collision layer is switched off. Unknown is never an allowed contact.
    """
    rear, front, right, left = bounds
    if not (0 < distance <= .25 and rear < 0 < front and right < 0 < left
            and .10 <= front-rear <= 1.2 and .10 <= left-right <= 1.2):
        return False, '车体轮廓或退出距离无效'
    res = grid['resolution']
    w, h = grid['width'], grid['height']
    if res <= 0 or len(grid['data']) != w*h:
        return False, '局部代价地图无效'
    origin = grid['origin']
    # Iterate every cell near the swept rectangle. Expand by half the diagonal
    # so that cell edges, rather than just centres, are included conservatively.
    halo = res/math.sqrt(2)
    corners = [inverse(transform((x, y), base_pose), origin)
               for x in (rear-distance-padding-halo, front+padding+halo)
               for y in (right-padding-halo, left+padding+halo)]
    x0 = math.floor(min(p[0] for p in corners)/res)
    x1 = math.floor(max(p[0] for p in corners)/res)
    y0 = math.floor(min(p[1] for p in corners)/res)
    y1 = math.floor(max(p[1] for p in corners)/res)
    contact = False
    for row in range(y0, y1+1):
        for col in range(x0, x1+1):
            world = transform(((col+.5)*res, (row+.5)*res), origin)
            x, y = inverse(world, base_pose)
            if not (rear-distance-padding-halo <= x <= front+padding+halo
                    and right-padding-halo <= y <= left+padding+halo):
                continue
            if not (0 <= col < w and 0 <= row < h):
                return False, '后退扫掠区域超出局部地图'
            value = grid['data'][row*w+col]
            if value < 0:
                return False, '后退扫掠区域含未知格'
            if value < 100:  # 100 = lethal; inflation is not a measured wall
                continue
            # Such a cell can only leave through the front under straight reverse.
            if x-halo >= front-contact_depth:
                contact = True
                continue
            return False, '后退扫掠区域有后方/侧方障碍，或前端接触过深'

    # Check ALL laser endpoints against the sweep, including cells the costmap
    # may not have incorporated yet. NaN/zero rays cannot prove rear clearance.
    if (not scan.ranges or not math.isfinite(scan.angle_increment)
            or scan.angle_increment == 0 or not math.isfinite(scan.range_max)
            or scan.range_max <= scan.range_min):
        return False, '雷达扫描参数无效'
    for i, value in enumerate(scan.ranges):
        angle = scan.angle_min+i*scan.angle_increment
        if not math.isfinite(value) or not scan.range_min <= value <= scan.range_max:
            if value != math.inf:
                end = transform((math.cos(angle), math.sin(angle)), laser_pose)
                direction = (end[0]-laser_pose[0], end[1]-laser_pose[1])
                if ray_intersects(laser_pose[:2], direction,
                                  (rear-distance-padding, rear-padding,
                                   right-padding, left+padding), scan.range_max):
                    return False, '车尾扫掠区域存在无效雷达束'
            continue
        x, y = transform((value*math.cos(angle), value*math.sin(angle)), laser_pose)
        if (rear-distance-padding <= x <= front+padding
                and right-padding <= y <= left+padding):
            if x >= front-contact_depth:
                contact = True
            else:
                return False, '雷达发现后方/侧方障碍或接触过深'

    # Newly occupied rear strip must have positive laser clearance. Adjacent
    # rays are checked as well, to avoid treating one gap as a free corridor.
    step = min(.02, res/2)
    for x in samples(rear-distance-padding, rear-padding, step):
        for y in samples(right-padding, left+padding, step):
            lx, ly = inverse((x, y), laser_pose)
            length = math.hypot(lx, ly)
            if length < scan.range_min:
                if blind_clear is not None and blind_clear((x, y)):
                    continue  # Previously directly observed, not assumed free from no return.
                return False, '车尾扫掠区域位于雷达近距盲区'
            angle = math.atan2(ly, lx)
            raw = (angle-scan.angle_min)/scan.angle_increment
            # Accept equivalent angles for scans crossing +/-pi.
            indices = [round(raw+k*2*math.pi/scan.angle_increment) for k in (-1, 0, 1)]
            index = next((i for i in indices if 0 <= i < len(scan.ranges)), None)
            if index is None:
                return False, '雷达未覆盖车尾扫掠区域'
            for i in range(index-1, index+2):
                # Full-circle scans wrap; partial scans do not.
                if abs(scan.angle_increment)*len(scan.ranges) >= 2*math.pi-.03:
                    i %= len(scan.ranges)
                if not 0 <= i < len(scan.ranges):
                    return False, '雷达后方覆盖不足'
                value = scan.ranges[i]
                # +inf is the LaserScan no-return convention, bounded by range_max.
                if value == math.inf:
                    value = scan.range_max
                if not math.isfinite(value) or value < max(scan.range_min, length+.02):
                    return False, '后方雷达无有效净空或被遮挡'
    if require_contact and not contact:
        return False, '未发现可沿直线后退退出的浅层前端接触'
    return True, '前端已有接触允许退出，后方新增扫掠区域可通行'
