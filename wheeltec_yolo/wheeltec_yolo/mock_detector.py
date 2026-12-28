#!/usr/bin/env python3
"""假检测器：在没有训练好的模型时，用假数据调通决策逻辑。

用法
----
    # 默认：一直报"怪兽在画面偏右 25%"
    ros2 run wheeltec_yolo mock_detector

    # 3 秒后才出现，且慢慢向左移动（模拟车在转向对准）
    ros2 run wheeltec_yolo mock_detector --ros-args \
        -p start_delay:=3.0 -p name:=monster -p offset_start:=0.6 -p offset_step:=-0.05

    # 报一个友方
    ros2 run wheeltec_yolo mock_detector --ros-args -p name:=ultraman

参数
----
offset       固定偏移（-1 左边缘 ~ +1 右边缘），offset_step 每次变化量
start_delay  启动后多少秒才开始报
rate         发布频率 Hz
stop_after   报多少秒后停止（<=0 表示一直报）
"""

import json

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class MockDetector(Node):

    def __init__(self):
        super().__init__('mock_detector')

        self.declare_parameter('output_topic', '/target_detection')
        self.declare_parameter('name', 'monster')
        self.declare_parameter('conf', 0.90)
        self.declare_parameter('offset', 0.35)
        self.declare_parameter('offset_step', 0.0)
        self.declare_parameter('offset_limit', 0.95)
        self.declare_parameter('hfov_deg', 60.0)
        self.declare_parameter('rate', 5.0)
        self.declare_parameter('start_delay', 1.0)
        self.declare_parameter('stop_after', 0.0)

        self.topic = self.get_parameter('output_topic').value
        self.name = self.get_parameter('name').value
        self.conf = float(self.get_parameter('conf').value)
        self.offset = float(self.get_parameter('offset').value)
        self.step = float(self.get_parameter('offset_step').value)
        self.limit = float(self.get_parameter('offset_limit').value)
        self.hfov = float(self.get_parameter('hfov_deg').value)
        self.rate = max(float(self.get_parameter('rate').value), 0.2)
        self.delay = float(self.get_parameter('start_delay').value)
        self.stop_after = float(self.get_parameter('stop_after').value)

        self.pub = self.create_publisher(String, self.topic, 10)
        self.t0 = self.get_clock().now().nanoseconds / 1e9
        self.timer = self.create_timer(1.0 / self.rate, self._tick)
        self._reported = False

        self.get_logger().info(
            f'假检测器已启动 | 发布到 {self.topic} | 类别 {self.name} '
            f'| 起始 offset {self.offset} 步长 {self.step} 延迟 {self.delay}s')

    def _tick(self):
        now = self.get_clock().now().nanoseconds / 1e9
        elapsed = now - self.t0

        if elapsed < self.delay:
            return
        if self.stop_after > 0 and elapsed - self.delay > self.stop_after:
            return

        self.offset = max(-self.limit, min(self.limit, self.offset + self.step))
        angle = self.offset * self.hfov / 2.0

        det = {
            'name': self.name,
            'cls_id': 1,
            'conf': self.conf,
            'x1': 0.0, 'y1': 0.0, 'x2': 0.0, 'y2': 0.0,
            'cx': 0.0, 'cy': 0.0,
            'offset': round(self.offset, 3),
            'angle_deg': round(angle, 2),
            'area_ratio': 0.05,
        }
        payload = {
            'stamp': round(now, 3),
            'frame_id': 'camera',
            'image_width': 640,
            'image_height': 480,
            'count': 1,
            'best': det,
            'detections': [det],
            'fps': self.rate,
            'mock': True,
        }
        self.pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

        if not self._reported:
            self.get_logger().info(f'开始发布假检测: {self.name} offset={self.offset:.2f}')
            self._reported = True


def main(args=None):
    rclpy.init(args=args)
    node = MockDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
