#!/usr/bin/env python3
"""诊断 Nav2 为什么到不了某个点。

发一个 NavigateToPose 到指定坐标，每 0.5 秒打印：
    cmd_vx   Nav2 实际下发的速度
    位置     车当前在 map 里的位置
    剩余     到目标的直线距离
    cost     目标点在 global_costmap 上的代价值（>90 说明落在膨胀层里）
    路径     Nav2 规划出的路径长度（0 = 规划失败）

用法:
    python3 nav_probe.py -0.72 0.45
    python3 nav_probe.py -0.72 0.45 60      # 最多盯 60 秒

结论怎么读:
    cmd 一直是 0        -> Nav2 不发指令，看 Nav2 日志（controller_server）
    cmd 非 0 但位置不动  -> 轮子打滑 / 物理卡住
    路径 = 0            -> 规划失败，目标点不可达
    cost > 90           -> 目标落在膨胀层/障碍里
    剩余一直减小但很慢   -> 能走，只是慢
"""
import math
import sys
import time

import rclpy
import tf2_ros
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Path
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node


class NavProbe(Node):

    def __init__(self, tx, ty, dur):
        super().__init__('nav_probe')
        self.tx, self.ty, self.dur = tx, ty, dur
        self.cmd = (0.0, 0.0)
        self.path_len = 0.0
        self.costmap = None
        self.planned = False
        self.t0 = time.time()
        self.last_print = 0.0

        self.buf = tf2_ros.Buffer(rclpy.duration.Duration(seconds=10))
        tf2_ros.TransformListener(self.buf, self)
        self.create_subscription(Twist, '/cmd_vel',
                                 lambda m: setattr(self, 'cmd',
                                                   (m.linear.x, m.angular.z)), 10)
        self.create_subscription(Path, '/plan',
                                 self._path_cb, 10)
        self.create_subscription(OccupancyGrid, '/global_costmap/costmap',
                                 self._cost_cb, 1)
        self.ac = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.sent = False
        self.send_at = 0.0
        self.create_timer(0.5, self._tick)
        self.get_logger().info('探测目标 (%.2f, %.2f)，最多 %.0fs'
                               % (tx, ty, dur))

    def _path_cb(self, msg):
        L = 0.0
        ps = msg.poses
        for i in range(1, len(ps)):
            L += math.hypot(ps[i].pose.position.x - ps[i - 1].pose.position.x,
                            ps[i].pose.position.y - ps[i - 1].pose.position.y)
        self.path_len = L
        self.planned = True

    def _cost_cb(self, msg):
        self.costmap = msg

    def _pose(self):
        try:
            tf = self.buf.lookup_transform('map', 'base_footprint',
                                           rclpy.time.Time(),
                                           rclpy.duration.Duration(seconds=0.3))
        except Exception:
            return None
        t = tf.transform.translation
        return t.x, t.y

    def _target_cost(self):
        if self.costmap is None:
            return -1
        m = self.costmap.info
        gx = int((self.tx - m.origin.position.x) / m.resolution)
        gy = int((self.ty - m.origin.position.y) / m.resolution)
        if not (0 <= gx < m.width and 0 <= gy < m.height):
            return -2
        return self.costmap.data[gy * m.width + gx]

    def _tick(self):
        now = time.time()
        if now - self.t0 > self.dur:
            self.get_logger().info('探测结束')
            raise SystemExit

        # 节点在 spin 中才能看到 graph 更新，这里轮询而不是 wait_for_server
        if not self.sent:
            if self.ac.server_is_ready():
                self._do_send()
                self.sent = True
                self.last_print = 0.0
            else:
                if now - self.last_print > 2.0:
                    self.last_print = now
                    self.get_logger().warn('等 navigate_to_pose ...')
            return
        if now - self.last_print < 1.0:
            return
        self.last_print = now

        pose = self._pose()
        if pose is None:
            self.get_logger().warn('拿不到 map->base_footprint')
            return
        d = math.hypot(self.tx - pose[0], self.ty - pose[1])
        self.get_logger().info(
            'cmd vx=%+.3f wz=%+.3f | 车(%.2f,%.2f) | 剩余%.2fm | 路径%.2fm | 目标cost %d'
            % (self.cmd[0], self.cmd[1], pose[0], pose[1], d,
               self.path_len, self._target_cost()))
        if d < 0.25:
            self.get_logger().info('到达了')
            raise SystemExit

    def _do_send(self):
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = 'map'
        g.pose.header.stamp = self.get_clock().now().to_msg()
        g.pose.pose.position.x = self.tx
        g.pose.pose.position.y = self.ty
        g.pose.pose.orientation.w = 1.0     # 朝向不管，先只测能不能到
        self.ac.send_goal_async(g).add_done_callback(self._on_accepted)
        self.get_logger().info('已发目标（朝向 w=1，即 0 度）')

    def _on_accepted(self, fut):
        try:
            h = fut.result()
            self.get_logger().info('目标 %s' % ('已被接受' if h.accepted else '被拒绝'))
        except Exception as exc:
            self.get_logger().error('发目标失败: %s' % exc)


def main():
    tx = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    ty = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    dur = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0
    rclpy.init()
    node = NavProbe(tx, ty, dur)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, Exception):
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
