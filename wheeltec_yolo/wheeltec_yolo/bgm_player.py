#!/usr/bin/env python3
"""背景音乐循环播放节点。

* 用 aplay 循环播放一个 wav（进程结束就重启，循环无缝近似）。
* 可选：进入 INTERACT（光效展示）时自动暂停 BGM，避免盖住攻击音效。
* 文件不存在 / aplay 缺失时只告警，不崩溃。

用法：
    ros2 run wheeltec_yolo bgm_player
    ros2 run wheeltec_yolo bgm_player --ros-args \
        -p bgm_file:=bgm.wav -p duck_when_interacting:=false
"""

import json
import os
import subprocess

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


def as_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes', 'on')
    if isinstance(value, (int, float)):
        return bool(value)
    return default


class BgmPlayer(Node):

    def __init__(self):
        super().__init__('bgm_player')

        self.declare_parameter('enabled', True)
        self.declare_parameter('sound_dir', '/home/wheeltec/wheeltec_ros2/sounds')
        self.declare_parameter('bgm_file', 'bgm.wav')
        self.declare_parameter('duck_when_interacting', True)
        self.declare_parameter('state_topic', '/mission_state')
        # 留空则用系统默认设备；树莓派5 默认常是 HDMI（无声），建议指定 USB 声卡
        self.declare_parameter('audio_device', 'plughw:CARD=Device,DEV=0')

        self.enabled = as_bool(self.get_parameter('enabled').value, True)
        self.sound_dir = self.get_parameter('sound_dir').value
        self.bgm_file = self.get_parameter('bgm_file').value
        self.duck = as_bool(self.get_parameter('duck_when_interacting').value, True)
        self.audio_device = (self.get_parameter('audio_device').value or '').strip()

        path = self.bgm_file
        if not os.path.isabs(path):
            path = os.path.join(self.sound_dir, path)
        self.path = path

        self.proc = None
        self.state = ''
        self._warned = False

        self.create_subscription(
            String, self.get_parameter('state_topic').value, self._state_cb, 10)
        self.create_timer(0.2, self._tick)

        if not self.enabled:
            self.get_logger().info('BGM 已禁用（enabled:=false）')
        elif not os.path.isfile(self.path):
            self.get_logger().warn(f'BGM 文件不存在: {self.path}（节点保持空闲）')
        else:
            self.get_logger().info(
                f'BGM 就绪: {self.path} | 交互时暂停: {self.duck}')

    # ------------------------------------------------------------------
    def _state_cb(self, msg: String):
        try:
            self.state = json.loads(msg.data).get('state', '')
        except json.JSONDecodeError:
            self.state = ''

    def _start(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        try:
            cmd = ['aplay', '-q']
            if self.audio_device:
                cmd += ['-D', self.audio_device]
            cmd.append(self.path)
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            if not self._warned:
                self.get_logger().warn('找不到 aplay：sudo apt install -y alsa-utils')
                self._warned = True
        except Exception as exc:  # noqa: BLE001
            if not self._warned:
                self.get_logger().warn(f'BGM 播放失败: {exc}')
                self._warned = True

    def _stop(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=1.0)
            except Exception:  # noqa: BLE001
                try:
                    self.proc.kill()
                except Exception:  # noqa: BLE001
                    pass
        self.proc = None

    def _tick(self):
        if not self.enabled or not os.path.isfile(self.path):
            return
        if self.duck and self.state == 'INTERACT':
            self._stop()
            return
        if self.proc is None or self.proc.poll() is not None:
            self._start()

    def destroy_node(self):
        self._stop()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = BgmPlayer()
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
