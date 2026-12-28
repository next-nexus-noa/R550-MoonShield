"""One audio owner for patrol, inspection and LED attack demo events."""
import json
import math
from pathlib import Path
import shutil
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from ament_index_python.packages import get_package_share_directory
from wheeltec_yolo.sound_engine import SoundEngine, SoundRouter, FILES


class PatrolSound(Node):
    def __init__(self):
        super().__init__('patrol_sound')
        for name, value in [('enabled', True), ('sound_dir', '/home/wheeltec/wheeltec_ros2/sounds'),
                            ('audio_device', ''), ('bgm_enabled', False)]:
            self.declare_parameter(name, value)
        files = {}
        for key, filename in FILES.items():
            self.declare_parameter('sound_'+key, filename)
            files[key] = str(self.get_parameter('sound_'+key).value)
        self.enabled = bool(self.get_parameter('enabled').value)
        self.bgm_enabled = bool(self.get_parameter('bgm_enabled').value)
        available = shutil.which('aplay') is not None
        fallback = Path(get_package_share_directory('wheeltec_yolo'))/'sounds'
        self.engine = SoundEngine(str(self.get_parameter('sound_dir').value), fallback,
            str(self.get_parameter('audio_device').value), available=self.enabled and available,
            bgm=bool(self.get_parameter('bgm_enabled').value), files=files,
            log=lambda message: self.get_logger().info(message))
        self.router = SoundRouter(self.engine)
        self.status_pub = self.create_publisher(String, '/sound_state', 10)
        self.create_subscription(PoseStamped, '/anomaly_pose', self.anomaly, 10)
        for topic, callback in [('/inspection_result', self.router.inspection),
                ('/attack_event', self.router.event), ('/patrol_state', self.router.patrol),
                ('/object_events', self.router.object_event), ('/attack_effect', self.effect)]:
            self.create_subscription(String, topic, lambda msg, handler=callback: self.message(msg, handler), 10)
        self.create_subscription(String, '/sound_cmd', self.command, 10)
        self.create_timer(.1, self.tick)
        self.create_timer(1., self.status)
        if not available and self.enabled:
            self.engine.last_error = '找不到aplay，请安装alsa-utils；巡航继续运行'
            self.get_logger().warn(self.engine.last_error)
        self.get_logger().info('巡视音效就绪：单进程播放、优先级打断；声卡='+
                               (self.engine.device or '系统默认')+'，默认提示音可用同名WAV替换')

    def ros_now(self):
        return self.get_clock().now().nanoseconds/1e9

    def message(self, message, callback):
        try:
            payload = json.loads(message.data)
            if not isinstance(payload, dict):
                return
            if 'stamp' in payload:
                age = self.ros_now()-float(payload['stamp'])
                if not math.isfinite(age) or not 0 <= age <= 3.:
                    return
            callback(payload)
        except (ValueError, TypeError, KeyError, OverflowError, AttributeError):
            return
        except OSError as exc:
            self.engine.last_error = str(exc)
            self.get_logger().warn('音效事件处理失败：'+str(exc))

    def anomaly(self, message):
        stamp = message.header.stamp.sec+message.header.stamp.nanosec/1e9
        if message.header.frame_id == 'map' and 0 <= self.ros_now()-stamp <= 3.:
            self.router.anomaly(message.pose.position.x, message.pose.position.y)

    def effect(self, payload):
        self.engine.attack(payload.get('led') is True and self.router.attack_active)

    def command(self, message):
        key = message.data.strip()
        if key in ('stop', 'mute'):
            self.engine.stop_all()
            if key == 'mute':
                self.engine.muted = True
        elif key == 'unmute':
            self.engine.muted = False
        elif key == 'test':
            self.engine.request('startup', 100, 'test')
        elif key in FILES and key != 'bgm':
            self.engine.request(key, 100, 'test')

    def tick(self):
        try:
            self.engine.bgm = (self.bgm_enabled and not self.router.attack_active
                               and self.router.previous_inspect != 'WAIT' and self.router.previous_backup is None)
            self.engine.tick()
        except OSError as exc:
            self.engine.last_error = str(exc)
            self.get_logger().warn('音效异常，巡航不受影响：'+str(exc))

    def status(self):
        self.status_pub.publish(String(data=json.dumps(dict(enabled=self.enabled,
            backend_available=self.engine.available, muted=self.engine.muted,
            current=self.engine.current['key'] if self.engine.current else None,
            queued=[cue['key'] for cue in self.engine.queue], audio_device=self.engine.device,
            last_error=self.engine.last_error, stamp=self.ros_now()))))


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = PatrolSound()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.engine.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
