# -*- coding: utf-8 -*-
"""patrol_planner 规划算法的离线仿真验证（不依赖 ROS）。

把 patrol_planner._plan 里的几何部分单独实现一份，用来在改算法之前先看航点
合不合理（有没有 180 度掉头、是不是真的绕了一圈、周长多少）。

用法:  python3 sim_plan.py
"""
import math
from collections import deque

import numpy as np

RES = 0.05

DIRS8 = [(1, 0), (1, -1), (0, -1), (-1, -1),
         (-1, 0), (-1, 1), (0, 1), (1, 1)]


def make_map(name):
    W, H = 70, 60
    ox, oy = -1.75, -1.50
    g = np.zeros((H, W), dtype=np.int16)
    g[0:2, :] = 100
    g[-2:, :] = 100
    g[:, 0:2] = 100
    g[:, -2:] = 100
    if name == 'square':
        pass
    elif name == 'furniture':
        g[40:52, 48:60] = 100
    elif name == 'dorm_l':
        g[0:26, 0:44] = 100
        g[34:60, 22:70] = 100
    elif name == 'furniture_wall':
        g[20:34, 0:16] = 100
        g[38:50, 30:44] = 100
    elif name == 'dorm_narrow':
        g[0:40, :] = 100
        g[0:, 0:40] = 100
    else:
        raise ValueError(name)
    return g, ox, oy


def erode(free, occ, clr):
    rad = int(math.ceil(clr / RES))
    offs = [(dx, dy) for dy in range(-rad, rad + 1)
            for dx in range(-rad, rad + 1) if dx * dx + dy * dy <= rad * rad]
    H, W = free.shape
    blocked = np.zeros((H, W), dtype=bool)
    ys, xs = np.where(occ)
    for dx, dy in offs:
        ny, nx = ys + dy, xs + dx
        o = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
        blocked[ny[o], nx[o]] = True
    return free & ~blocked


def trace_outer(reach, w, h):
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
    cur, back = (sx, sy), (sx - 1, sy)
    limit = 8 * w * h
    while limit > 0:
        limit -= 1
        d0 = 4
        delta = (back[0] - cur[0], back[1] - cur[1])
        if delta in DIRS8:
            d0 = DIRS8.index(delta)
        nxt = None
        for k in range(1, 9):
            d = (d0 + k) % 8
            nx, ny = cur[0] + DIRS8[d][0], cur[1] + DIRS8[d][1]
            if ok(nx, ny):
                nxt = (nx, ny)
                pd = (d - 1) % 8
                back = (cur[0] + DIRS8[pd][0], cur[1] + DIRS8[pd][1])
                break
        if nxt is None:
            break
        cur = nxt
        if cur == (sx, sy):
            break
        contour.append(cur)
    return contour


def plan(name, robot=(0.0, 0.0, 0.0), clearance=0.15, spacing=0.60,
         max_points=16, skip_near=0.60):
    g, ox, oy = make_map(name)
    H, W = g.shape
    free = erode(g == 0, g > 65, clearance)
    w, h = W, H
    ff = free.reshape(-1)

    gx, gy = int((robot[0] - ox) / RES), int((robot[1] - oy) / RES)
    if 0 <= gx < w and 0 <= gy < h and ff[gy * w + gx]:
        start = gy * w + gx
    else:
        idx = np.where(ff)[0]
        if len(idx) == 0:
            return None
        start = int(idx[0])

    reach = bytearray(len(ff))
    dq = deque([start])
    reach[start] = 1
    while dq:
        i = dq.popleft()
        cx, cy = i % w, i // w
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h:
                j = ny * w + nx
                if ff[j] and not reach[j]:
                    reach[j] = 1
                    dq.append(j)
    n_reach = sum(reach)

    def los_ok(p, q, tol=0.30):
        d = math.hypot(q[0] - p[0], q[1] - p[1])
        steps = max(4, int(d / (RES * 0.5)))
        bad = 0
        for t_i in range(steps + 1):
            t = t_i / float(steps)
            qx = int((p[0] + (q[0] - p[0]) * t - ox) / RES)
            qy = int((p[1] + (q[1] - p[1]) * t - oy) / RES)
            if not (0 <= qx < w and 0 <= qy < h) or not reach[qy * w + qx]:
                bad += 1
        return bad <= max(1, int(steps * tol))

    rm = np.frombuffer(reach, dtype=np.uint8).reshape(h, w)
    ys, xs = np.where(rm != 0)
    wx = ox + (xs + 0.5) * RES
    wy = oy + (ys + 0.5) * RES

    contour = trace_outer(reach, w, h)
    if len(contour) < 8:
        return None
    pts = [(ox + (cx + 0.5) * RES, oy + (cy + 0.5) * RES) for cx, cy in contour]
    m = len(pts)
    perim = sum(math.hypot(pts[i][0] - pts[i - 1][0],
                           pts[i][1] - pts[i - 1][1]) for i in range(m))

    step_len = max(spacing, perim / float(max(1, max_points)))
    def _dist(i):
        return math.hypot(pts[i][0] - robot[0], pts[i][1] - robot[1])

    def _front(i):
        bb = math.atan2(pts[i][1] - robot[1], pts[i][0] - robot[0])
        return adiff(bb, robot[2]) <= math.radians(100.0)

    far_enough = [i for i in range(m) if _dist(i) >= skip_near] or list(range(m))
    i0 = min(far_enough, key=_dist)
    start_back = not _front(i0)
    order = [(i0 + k) % m for k in range(m)]

    walk = [pts[order[0]]]
    acc = 0.0
    for k in range(1, m):
        acc += math.hypot(pts[order[k]][0] - pts[order[k - 1]][0],
                          pts[order[k]][1] - pts[order[k - 1]][1])
        if acc >= step_len:
            walk.append(pts[order[k]])
            acc = 0.0

    shuttle = False
    axis = 0.0
    if len(walk) < 5:
        def far_from(px, py):
            i = int(np.argmax((wx - px) ** 2 + (wy - py) ** 2))
            return float(wx[i]), float(wy[i])

        a = far_from(robot[0], robot[1])
        b = far_from(a[0], a[1])
        axis = math.atan2(b[1] - a[1], b[0] - a[0])
        ux, uy = math.cos(axis), math.sin(axis)
        proj = (wx - a[0]) * ux + (wy - a[1]) * uy
        pmin, pmax = float(proj.min()), float(proj.max())
        span = max(pmax - pmin, 1e-6)
        nb = max(3, int(round(span / max(spacing, 0.01))))
        bx = [[] for _ in range(nb)]
        for px, py, pp in zip(wx.tolist(), wy.tolist(), proj.tolist()):
            kk = int((pp - pmin) / span * nb)
            bx[min(max(kk, 0), nb - 1)].append((px, py))
        reps = [(sum(c[0] for c in cell) / len(cell),
                 sum(c[1] for c in cell) / len(cell)) for cell in bx if cell]
        keep = [reps[0]] if reps else []
        for p in reps[1:]:
            if los_ok(keep[-1], p, tol=0.45):
                keep.append(p)
        while len(keep) > 2 and math.hypot(keep[0][0] - robot[0],
                                          keep[0][1] - robot[1]) < skip_near:
            keep.pop(0)
        if len(keep) >= 2:
            walk = keep
            shuttle = True
            hd = math.atan2(math.sin(axis - robot[2]), math.cos(axis - robot[2]))
            if abs(hd) > math.pi / 2:
                axis += math.pi
        elif not walk:
            fi = int(np.argmax((wx - robot[0]) ** 2 + (wy - robot[1]) ** 2))
            walk = [(float(wx[fi]), float(wy[fi]))]
            shuttle = True

    wps = []
    if shuttle:
        wps = [(x, y, axis) for (x, y) in walk]
    else:
        for i, (x, y) in enumerate(walk):
            if i == 0 and start_back:
                yy = robot[2]
            else:
                px, py = walk[i - 1] if i else (robot[0], robot[1])
                yy = math.atan2(y - py, x - px)
            wps.append((x, y, yy))

    return dict(mode='往复' if shuttle else '绕圈', n_reach=n_reach,
                area=n_reach * RES * RES, perim=perim, n_trace=len(contour),
                wps=wps)


def adiff(a, b):
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def report(name, r, robot=(0.0, 0.0, 0.0)):
    print('\n=== %s ===' % name)
    if r is None:
        print('  规划失败')
        return
    print('  连通 %d 格 = %.2f m2 | 追踪 %d 格 周长 %.2f m | 模式=%s'
          % (r['n_reach'], r['area'], r['n_trace'], r['perim'], r['mode']))
    prev = (robot[0], robot[1])
    total = mx = mout = 0.0
    for i, (x, y, yaw) in enumerate(r['wps']):
        arrive = math.atan2(y - prev[1], x - prev[0])
        turn = math.degrees(adiff(yaw, arrive))
        total += math.hypot(x - prev[0], y - prev[1])
        mx = max(mx, turn)
        print('   #%d (%5.2f,%5.2f) yaw %+5.0f  到达时需转 %3.0f'
              % (i, x, y, math.degrees(yaw), turn))
        nx2, ny2 = r['wps'][(i + 1) % len(r['wps'])][:2]
        a_out = math.atan2(ny2 - y, nx2 - x)
        mout = max(mout, math.degrees(adiff(a_out, yaw)))
        prev = (x, y)
    if r['mode'] == '往复':
        tag = 'OK（往复：需转 ~180 度的段＝倒车，正常）'
    else:
        tag = 'OK' if mx <= 92 else '仍有大角度'
    print('  总长 %.2f m | 到达时最大偏差 %.0f 度 | 离开时最大需转 %.0f 度 -> %s' % (total, mx, mout, tag))


if __name__ == '__main__':
    report('square（3.5x3.0 空矩形）', plan('square'))
    report('furniture（矩形+中间家具）', plan('furniture'))
    report('furniture_wall（家具贴墙+中间）', plan('furniture_wall'))
    report('dorm_l（宿舍 L 形 898 格≈真机 895）', plan('dorm_l'))
    report('dorm_narrow（2.0m 窄走廊）', plan('dorm_narrow'))
