"""Generate conservative static-map observation candidates; Nav2 validates paths."""
import math


def candidates(info, data, robot, target, distance, minimum, clearance=0.15, *, angles=None, radii=None):
    res = info.resolution
    q = info.origin.orientation
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
    c, s = math.cos(yaw), math.sin(yaw)

    def free(x, y):
        dx, dy = x-info.origin.position.x, y-info.origin.position.y
        gx, gy = math.floor((c*dx+s*dy)/res), math.floor((-s*dx+c*dy)/res)
        return (0 <= gx < info.width and 0 <= gy < info.height
                and 0 <= data[gy*info.width+gx] < 50)

    ax, ay = target
    base = math.atan2(robot[1]-ay, robot[0]-ax)
    result = []
    radii = sorted(set(radii if radii is not None else
                       (distance, distance+0.2, max(minimum+0.30, distance-0.1))),
                   key=lambda r: abs(r-distance))
    offsets = [(dx*res, dy*res) for dx in range(-math.ceil(clearance/res), math.ceil(clearance/res)+1)
               for dy in range(-math.ceil(clearance/res), math.ceil(clearance/res)+1)
               if (dx*res)**2+(dy*res)**2 <= clearance**2]
    for delta in (angles if angles is not None else (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180)):
        angle = base+math.radians(delta)
        for radius in radii:
            x, y = ax+radius*math.cos(angle), ay+radius*math.sin(angle)
            if not all(free(x+dx, y+dy) for dx, dy in offsets):
                continue
            # Static-map line of sight, excluding the target's immediate surface.
            steps = max(1, math.ceil(radius/(res*0.5)))
            if not all(free(x+(ax-x)*i/steps, y+(ay-y)*i/steps)
                       for i in range(1, steps) if radius*(1-i/steps) > 0.20):
                continue
            result.append((x, y, math.atan2(ay-y, ax-x)))
    result.sort(key=lambda p: math.hypot(p[0]-robot[0], p[1]-robot[1])
                + 0.5*abs(math.hypot(p[0]-ax, p[1]-ay)-distance))
    return result
