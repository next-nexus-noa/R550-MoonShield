#!/usr/bin/env python3
"""YOLO 目标检测节点。

订阅相机图像话题，本地跑 YOLOv8 推理，把检测结果以 JSON 字符串发布到
/target_detection，供 decide_node 使用。

设计说明
--------
* 用 std_msgs/String 承载 JSON，而不是自定义 msg：不需要额外编译消息包，
  且 `ros2 topic echo` 直接就能看懂，调试方便。
* 本车是普通 USB RGB 相机（无深度），所以这里只给"方位角"，距离由
  decide_node 从激光雷达 /scan 获取。
* 未安装 ultralytics 或模型文件不存在时不会崩溃，会打印清晰提示并保持
  运行（方便先验证话题链路）。
"""

import json
import math
import os

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

import cv2
import numpy as np

try:
    from ultralytics import YOLO
    _HAS_ULTRALYTICS = True
except Exception:  # noqa: BLE001 - 缺依赖时也要能启动
    _HAS_ULTRALYTICS = False


class DetectNode(Node):

    def __init__(self):
        super().__init__('yolo_detect')

        # ---- 参数 ----
        self.declare_parameter('image_topic', '/image_raw')
        self.declare_parameter('model_path',
                               '/home/wheeltec/wheeltec_ros2/models/best.pt')
        self.declare_parameter('imgsz', 416)
        self.declare_parameter('conf', 0.40)
        self.declare_parameter('iou', 0.45)
        self.declare_parameter('max_fps', 5.0)
        self.declare_parameter('hfov_deg', 60.0)
        self.declare_parameter('output_topic', '/target_detection')
        self.declare_parameter('publish_annotated_image', False)
        # 类别别名，例如用 COCO 权重先跑通链路时把 person 映射成 ultraman
        self.declare_parameter('class_alias', '')

        self.image_topic = self.get_parameter('image_topic').value
        self.model_path = self.get_parameter('model_path').value
        self.imgsz = int(self.get_parameter('imgsz').value)
        self.conf = float(self.get_parameter('conf').value)
        self.iou = float(self.get_parameter('iou').value)
        self.max_fps = float(self.get_parameter('max_fps').value)
        self.hfov_deg = float(self.get_parameter('hfov_deg').value)
        self.output_topic = self.get_parameter('output_topic').value

        self.alias = {}
        raw_alias = self.get_parameter('class_alias').value or ''
        for pair in raw_alias.split(','):
            if ':' in pair:
                src, dst = pair.split(':', 1)
                self.alias[src.strip()] = dst.strip()

        # ---- 状态 ----
        self.model = None
        self.model_names = {}
        self._last_infer = 0.0
        self._fps = 0.0
        self._fps_t0 = None
        self._frames = 0
        self._busy = False

        self._load_model()

        # ---- 接口 ----
        self.pub = self.create_publisher(String, self.output_topic, 10)
        self.annotated_pub = None
        if self.get_parameter('publish_annotated_image').value:
            # The video server may subscribe with RELIABLE QoS. Keep only the latest frame.
            self.annotated_pub = self.create_publisher(Image, '/yolo/annotated_image', 1)
            self.get_logger().info('带框图像输出：/yolo/annotated_image')
        self.sub = self.create_subscription(
            Image, self.image_topic, self._image_cb, qos_profile_sensor_data)
        self.timer = self.create_timer(5.0, self._report_stats)

        self.get_logger().info(
            f'detect 节点就绪 | 图像: {self.image_topic} | 输出: {self.output_topic} '
            f'| imgsz={self.imgsz} conf={self.conf} max_fps={self.max_fps}')

    # ------------------------------------------------------------------ 模型
    def _load_model(self):
        if not _HAS_ULTRALYTICS:
            self.get_logger().error(
                'ultralytics 未安装，节点只做空转。安装：pip install ultralytics')
            return
        if not os.path.isfile(self.model_path):
            self.get_logger().error(
                f'模型文件不存在: {self.model_path}，节点只做空转。'
                f'把 best.pt 放到该路径或改 model_path 参数')
            return
        try:
            self.model = YOLO(self.model_path)
            names = getattr(self.model, 'names', {}) or {}
            self.model_names = {int(k): str(v) for k, v in names.items()}
            self.get_logger().info(
                f'模型加载成功: {self.model_path} | 类别: {self.model_names}')
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f'模型加载失败: {exc}')

    # ------------------------------------------------------------------ 图像
    def _to_bgr(self, msg: Image):
        """sensor_msgs/Image → BGR ndarray（不依赖 cv_bridge）。

        绕开 cv_bridge 是为了避免它与 numpy 版本的 ABI 冲突：
        ROS2 Humble 的 cv_bridge 编译时绑定 numpy 1.x，装 numpy 2.x 后会报
        "module compiled against API version ..." 而失效。
        """
        encoding = msg.encoding.lower()
        channels = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}.get(encoding)
        if channels is None:
            raise ValueError(f'不支持的图像编码: {msg.encoding}')

        expected_row = msg.width * channels
        buf = np.frombuffer(msg.data, dtype=np.uint8)

        if msg.step and msg.step != expected_row:
            buf = buf.reshape(msg.height, msg.step)[:, :expected_row]
        img = buf.reshape(msg.height, msg.width, channels)

        if encoding == 'rgb8':
            img = img[:, :, ::-1]
        elif encoding == 'rgba8':
            img = img[:, :, 2::-1]
        elif encoding == 'bgra8':
            img = img[:, :, :3]
        elif encoding == 'mono8':
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        return np.ascontiguousarray(img)

    # ------------------------------------------------------------------ 回调
    def _image_cb(self, msg: Image):
        if self.model is None or self._busy:
            return

        now = self.get_clock().now().nanoseconds / 1e9
        if now - self._last_infer < 1.0 / max(self.max_fps, 0.1):
            return
        self._last_infer = now
        self._busy = True

        try:
            frame = self._to_bgr(msg)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f'图像转换失败: {exc}')
            self._busy = False
            return

        try:
            payload = self._infer(frame, msg)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f'推理失败: {exc}')
            self._busy = False
            return

        self.pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        self._update_fps()
        self._busy = False
        if self.annotated_pub is not None and self.annotated_pub.get_subscription_count():
            try:
                self._publish_annotated(frame, msg, payload['detections'])
            except Exception as exc:
                self.get_logger().warn(f'带框图像发布失败: {exc}', throttle_duration_sec=5.0)

    def _publish_annotated(self, frame, source: Image, detections):
        canvas = frame.copy() if detections else frame
        height, width = canvas.shape[:2]
        for detection in detections:
            x1, x2 = (max(0, min(width-1, round(detection[key]))) for key in ('x1', 'x2'))
            y1, y2 = (max(0, min(height-1, round(detection[key]))) for key in ('y1', 'y2'))
            color = (0, 220, 0)
            label = f"{detection['name']} {detection['conf']:.0%}"
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            origin = (x1, max(18, y1-5))
            cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3)
            cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1)
        self.annotated_pub.publish(Image(header=source.header, height=height, width=width,
            encoding='bgr8', is_bigendian=0, step=width*3, data=canvas.tobytes()))

    def _infer(self, frame, msg: Image) -> dict:
        h, w = frame.shape[:2]
        results = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
            device='cpu',
        )

        detections = []
        if results:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                fx = (w / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)
                for box in boxes:
                    xyxy = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    name = self.model_names.get(cls_id, str(cls_id))
                    name = self.alias.get(name, name)
                    cx = (xyxy[0] + xyxy[2]) / 2.0
                    cy = (xyxy[1] + xyxy[3]) / 2.0
                    # 方位角：以图像光轴为 0，右正左负
                    angle = math.degrees(math.atan2(cx - w / 2.0, fx))
                    detections.append({
                        'name': name,
                        'cls_id': cls_id,
                        'conf': round(conf, 4),
                        'x1': round(xyxy[0], 1),
                        'y1': round(xyxy[1], 1),
                        'x2': round(xyxy[2], 1),
                        'y2': round(xyxy[3], 1),
                        'cx': round(cx, 1),
                        'cy': round(cy, 1),
                        'offset': round((cx - w / 2.0) / (w / 2.0), 4),
                        'angle_deg': round(angle, 2),
                        'area_ratio': round(
                            (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]) / float(w * h), 5),
                    })

        detections.sort(key=lambda d: d['conf'], reverse=True)
        best = detections[0] if detections else None

        return {
            'stamp': round(self.get_clock().now().nanoseconds / 1e9, 3),
            'frame_id': msg.header.frame_id,
            'image_width': w,
            'image_height': h,
            'count': len(detections),
            'best': best,
            'detections': detections,
            'fps': round(self._fps, 2),
        }

    # ------------------------------------------------------------------ 统计
    def _update_fps(self):
        self._frames += 1
        now = self.get_clock().now().nanoseconds / 1e9
        if self._fps_t0 is None:
            self._fps_t0 = now
        elif now - self._fps_t0 >= 1.0:
            self._fps = self._frames / (now - self._fps_t0)
            self._frames = 0
            self._fps_t0 = now

    def _report_stats(self):
        if self.model is None:
            self.get_logger().warn('模型未加载，未在推理（检查 ultralytics / model_path）',
                                   throttle_duration_sec=10.0)
        else:
            self.get_logger().info(f'推理帧率 ≈ {self._fps:.2f} fps',
                                   throttle_duration_sec=10.0)


def main(args=None):
    rclpy.init(args=args)
    node = DetectNode()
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
