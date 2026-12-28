#!/usr/bin/env python3
"""单目地平面测距标定工具（模块 C 第 0 步预实验）。

同时回答两个问题：
  1. 摆件是否落在 N10Plus 的扫描面上（/scan 在目标方位有没有回波）；
  2. 检测框下边缘 y2 与实际距离的对应关系，拟合 d = A / (y2 - B)。

用法（先跑 detect_node，再跑本节点，然后按提示输入实测距离）：

    ros2 run wheeltec_yolo range_calib

    输入 1.0      在量好的 1.0 m 处记录一组样本
    输入 v 1.2    验证：用已拟合的参数估计 1.2 m 处的距离
    输入 l        列出已记录的点
    输入 u        撤销上一个点
    输入 f        重新拟合并保存 YAML
    输入 q        退出

约定：距离的基准是相机正下方的地面点（不是车体中心），摆件正对车头摆放。
"""

import json
import math
import os
import queue
import statistics
import threading

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String


class RangeCalib(Node):
    def __init__(self):
        super().__init__('range_calib')
        self.declare_parameter('det_topic', '/target_detection')
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('target_class', '')
        self.declare_parameter('window', 15)
        self.declare_parameter('out_file',
                               '/home/wheeltec/wheeltec_ros2/range_calib.yaml')

        self.det_topic = self.get_parameter('det_topic').value
        self.scan_topic = self.get_parameter('scan_topic').value
        self.target_class = self.get_parameter('target_class').value.strip()
        self.window = int(self.get_parameter('window').value)
        self.out_file = self.get_parameter('out_file').value

        self.samples = []          # 已记录点: dict(dist, y2, spread, n, lidar)
        self.fit = None            # (A, B)
        self._recent = []          # 最近 window 个 (t, y2, cy, angle_deg)
        self._scan = None

        self.create_subscription(String, self.det_topic, self._det_cb, 10)
        self.create_subscription(LaserScan, self.scan_topic, self._scan_cb, 10)
        self.get_logger().info(
            f'标定工具就绪 | 检测={self.det_topic} 雷达={self.scan_topic} '
            f'目标类别={self.target_class or "全部"} 窗口={self.window}')
        self.get_logger().info('输入实测距离（米）后回车记录，h 查看帮助')

    # ------------------------------------------------------------------ 回调
    def _det_cb(self, msg: String):
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        best = payload.get('best')
        if not best:
            return                  # 偶发漏检不清空，由时间窗自然淘汰
        if self.target_class and best.get('name') != self.target_class:
            return
        now = self.get_clock().now().nanoseconds / 1e9
        self._recent.append((now, float(best['y2']), float(best['cy']),
                             float(best['angle_deg'])))
        self._recent = [r for r in self._recent if now - r[0] <= 3.0]
        if len(self._recent) > self.window:
            del self._recent[0]

    def _scan_cb(self, msg: LaserScan):
        self._scan = msg

    # ------------------------------------------------------------------ 雷达
    def _lidar_hint(self, angle_deg: float):
        """假设相机光轴与雷达 0° 同向，回波角度 = -angle_deg。"""
        return self._lidar_band(angle_deg, 5.0)

    def _lidar_sector_min(self, half_deg: float = 25.0):
        """车头附近扇区内的最近回波，用于判断"前方有没有东西挡着"。"""
        scan = self._scan
        if scan is None or not scan.ranges:
            return None
        band = math.radians(half_deg)
        hits = []
        for i, r in enumerate(scan.ranges):
            if not math.isfinite(r) or r < scan.range_min or r > scan.range_max:
                continue
            a = scan.angle_min + i * scan.angle_increment
            if abs(math.atan2(math.sin(a), math.cos(a))) <= band:
                hits.append(r)
        return min(hits) if hits else None

    def _lidar_band(self, angle_deg: float, half_deg: float):
        scan = self._scan
        if scan is None or not scan.ranges:
            return None
        want = -angle_deg
        band = math.radians(half_deg)
        hits = []
        for i, r in enumerate(scan.ranges):
            if not math.isfinite(r) or r < scan.range_min or r > scan.range_max:
                continue
            a = scan.angle_min + i * scan.angle_increment
            d = abs(math.atan2(math.sin(a - want), math.cos(a - want)))
            if d <= band:
                hits.append(r)
        if not hits:
            return None
        return statistics.median(hits)

    # ------------------------------------------------------------------ 拟合
    def _fit(self):
        if len(self.samples) < 2:
            return None
        # d = A/(y2-B)  <=>  y2 = B + A*(1/d)   对 (1/d, y2) 做线性最小二乘
        xs = [1.0 / s['dist'] for s in self.samples]
        ys = [s['y2'] for s in self.samples]
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        den = sum((x - mx) ** 2 for x in xs)
        if den < 1e-12:
            return None
        a = sum((xs[i] - mx) * (ys[i] - my) for i in range(n)) / den
        b = my - a * mx
        if a <= 0:
            return None          # 距离越远 y2 应越小，A 必须为正
        return (a, b)

    def _estimate(self, y2: float):
        if not self.fit:
            return None
        a, b = self.fit
        denom = y2 - b
        if denom <= 1e-6:
            return None
        return a / denom

    def _report_fit(self):
        self.fit = self._fit()
        if not self.fit:
            print('样本不足或数据异常，无法拟合（至少 2 个不同距离）')
            return
        a, b = self.fit
        print(f'\n拟合结果: d = {a:.2f} / (y2 - {b:.2f})')
        worst = 0.0
        print(f'{"真值(m)":>9} {"y2":>8} {"估计(m)":>9} {"误差(m)":>9}  抖动(px)')
        for s in self.samples:
            est = self._estimate(s['y2'])
            err = (est - s['dist']) if est else float('nan')
            worst = max(worst, abs(err))
            print(f'{s["dist"]:>9.2f} {s["y2"]:>8.1f} {est:>9.3f} '
                  f'{err:>+9.3f}  {s["spread"]:>6.1f}')
        print(f'最大绝对误差 {worst:.3f} m')

    def _save(self):
        if not self.fit:
            self._report_fit()
        if not self.fit:
            return
        a, b = self.fit
        lo = min(s['dist'] for s in self.samples)
        hi = max(s['dist'] for s in self.samples)
        lines = [
            '# 单目地平面测距标定结果（range_calib 自动生成）',
            '# d[m] = A / (y2 - B)，y2 为检测框下边缘像素坐标',
            f'# 标定范围 {lo:.2f} ~ {hi:.2f} m，样本 {len(self.samples)} 个',
            '# 超出该范围或相机俯仰改变后需重新标定',
            'range_calib:',
            '  ros__parameters:',
            f'    range_A: {a:.4f}',
            f'    range_B: {b:.4f}',
            f'    range_min_valid: {max(lo - 0.2, 0.2):.2f}',
            f'    range_max_valid: {hi + 0.3:.2f}',
        ]
        try:
            os.makedirs(os.path.dirname(self.out_file), exist_ok=True)
            with open(self.out_file, 'w', encoding='utf-8') as fh:
                fh.write('\n'.join(lines) + '\n')
            print(f'已写入 {self.out_file}')
        except OSError as exc:
            print(f'写入失败: {exc}')

    # ------------------------------------------------------------------ 记录
    def _record(self, dist: float):
        if len(self._recent) < 5:
            print(f'样本不足（{len(self._recent)}），先让目标稳定出现在画面里')
            return
        age = self.get_clock().now().nanoseconds / 1e9 - self._recent[-1][0]
        if age > 0.8:
            print(f'目标已不在画面（最近一帧 {age:.1f}s 前），挪回来再记录')
            return
        ys = [r[1] for r in self._recent]
        cy = statistics.median(r[2] for r in self._recent)
        ang = statistics.median(r[3] for r in self._recent)
        y2 = statistics.median(ys)
        spread = max(ys) - min(ys)
        lidar = self._lidar_hint(ang)

        self.samples.append({'dist': dist, 'y2': y2, 'spread': spread,
                             'n': len(ys), 'lidar': lidar, 'angle': ang,
                             'cy': cy})
        print(f'已记录 {dist:.2f} m -> y2={y2:.1f}px 抖动={spread:.1f}px '
              f'样本={len(ys)} 方位={ang:+.1f}°')
        if len(self.samples) == 1:
            print(f'  地平线参考: cy={cy:.1f}px（像素中心 240，'
                  f'明显偏离说明相机有俯仰，标定会吸收但需范围外验证）')

        if lidar is None:
            print('  雷达: 该方位无有效回波 —— 摆件未落入扫描面，'
                  'C 只能走单目测距')
        else:
            ratio = abs(lidar - dist) / dist
            tag = '疑似命中摆件' if ratio < 0.25 else '大概率是背景/墙'
            print(f'  雷达: {lidar:.2f} m（{tag}）')

        near = self._lidar_sector_min()
        if near is not None:
            warn = '  ← 前方近处有东西，防撞要减速' if near < 0.6 else ''
            print(f'  前方±25° 最近回波: {near:.2f} m{warn}')

        if spread > 6.0:
            print('  框抖动偏大，建议保持静止后重录该点')
        if len(self.samples) >= 2:
            self._report_fit()
            if len(self.samples) < 3:
                print('  提示: 2 个点拟合零残差，无法自查误差；'
                      '再量 1 个不同距离作为验证点')

    # ------------------------------------------------------------------ 交互
    HELP = ('输入:\n'
            '  <距离米数>   记录一个标定点，例如 1.0\n'
            '  v <距离>     验证：用当前拟合估计该距离\n'
            '  l 列出   u 撤销   f 重新拟合并保存   q 退出')

    def _handle(self, line: str):
        line = line.strip()
        if not line:
            return True
        low = line.lower()
        if low in ('q', 'quit', 'exit'):
            return False
        if low in ('h', 'help', '?'):
            print(self.HELP)
            return True
        if low in ('l', 'list'):
            if not self.samples:
                print('（空）')
            for i, s in enumerate(self.samples, 1):
                print(f'{i}. {s["dist"]:.2f} m  y2={s["y2"]:.1f}  '
                      f'抖动={s["spread"]:.1f}')
            return True
        if low in ('u', 'undo'):
            if self.samples:
                print(f'撤销 {self.samples.pop()["dist"]:.2f} m')
                self.fit = None
            return True
        if low in ('f', 'fit', 'save'):
            self._save()
            return True
        if low.startswith('v '):
            try:
                d = float(low[2:])
            except ValueError:
                print('用法: v 1.2')
                return True
            if len(self._recent) < 3:
                print('当前没有检测结果')
                return True
            y2 = statistics.median(r[1] for r in self._recent)
            est = self._estimate(y2)
            if not self.fit:
                print('还没有拟合，先记录两个点再输 f')
            elif est is None:
                print(f'y2={y2:.1f} 超出有效区间，测距不可用')
            else:
                print(f'y2={y2:.1f} -> 估计 {est:.3f} m'
                      f'（真值 {d:.2f} m，误差 {est - d:+.3f} m）')
            return True
        try:
            d = float(line)
        except ValueError:
            print(f'无法识别，输入 h 查看帮助: {line}')
            return True
        if d <= 0.2 or d > 8.0:
            print('距离应在 0.2 ~ 8.0 m 之间')
            return True
        self._record(d)
        return True


def _stdin_worker(q: queue.Queue):
    while True:
        try:
            q.put(input())
        except (EOFError, KeyboardInterrupt):
            q.put('q')
            return


def main(args=None):
    rclpy.init(args=args)
    node = RangeCalib()
    print(node.HELP)

    lines: queue.Queue = queue.Queue()
    threading.Thread(target=_stdin_worker, args=(lines,), daemon=True).start()

    running = True
    try:
        while running and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            try:
                running = node._handle(lines.get_nowait())
            except queue.Empty:
                pass
    except KeyboardInterrupt:
        pass
    finally:
        if node.samples:
            node._save()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
