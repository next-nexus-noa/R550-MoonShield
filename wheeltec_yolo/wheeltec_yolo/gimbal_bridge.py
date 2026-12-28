#!/usr/bin/env python3
"""云台串口桥接：把 ROS2 的 /gimbal_cmd 转发给 ESP32-S3。

当前舵机安装方向需要反向。仅在写串口时反转 pan，ROS 仍以左为正。
协议（每行一个 JSON，\n 结尾）
----------------------------
上位机 → ESP32:
    {"seq":12,"pan":-13.5,"tilt":0.0,"laser":true}

ESP32 → 上位机（可选，用于回调状态）:
    {"seq":12,"ok":true,"pan":-13.5,"laser":true}

安全联锁
--------
* 串口打不开时只打印告警，不阻塞其他节点。
* 超过 timeout 秒没收到新指令 → 自动发送一次 laser=false 归零指令。
* 解析失败的指令直接丢弃，不影响后续。
"""

import json
import os
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

try:
    import serial
    _HAS_SERIAL = True
except Exception:  # noqa: BLE001
    _HAS_SERIAL = False


def as_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes', 'on')
    if isinstance(value, (int, float)):
        return bool(value)
    return default


class GimbalBridge(Node):

    def __init__(self):
        super().__init__('gimbal_bridge')

        self.declare_parameter('port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('gimbal_topic', '/gimbal_cmd')
        self.declare_parameter('invert_pan', True)
        self.declare_parameter('timeout', 2.0)
        self.declare_parameter('dry_run', False)

        self.port = self.get_parameter('port').value
        self.invert_pan = self.get_parameter('invert_pan').value
        self.baudrate = int(self.get_parameter('baudrate').value)
        self.timeout = float(self.get_parameter('timeout').value)
        self.dry_run = as_bool(self.get_parameter('dry_run').value, False)

        self.ser = None
        self._last_rx = time.time()
        self._laser_on = False

        if self.dry_run:
            self.get_logger().warn('dry_run=True：只打印，不写串口')
        elif not _HAS_SERIAL:
            self.get_logger().error('pyserial 未安装（pip install pyserial），只打印')
        elif not os.path.exists(self.port):
            self.get_logger().error(f'串口设备不存在: {self.port}')
        else:
            try:
                self.ser = serial.Serial(self.port, self.baudrate, timeout=0.1)
                self.get_logger().info(f'串口已打开: {self.port} @ {self.baudrate}')
            except Exception as exc:  # noqa: BLE001
                self.get_logger().error(f'串口打开失败: {exc}')

        self.create_subscription(
            String, self.get_parameter('gimbal_topic').value, self._cmd_cb, 10)
        self.create_timer(0.5, self._watchdog)

        self.get_logger().info(f'云台桥接就绪，水平反向 invert_pan={self.invert_pan}')

    def _write(self, obj):
        line = json.dumps(obj, separators=(',', ':')) + '\n'
        if self.dry_run or self.ser is None:
            self.get_logger().info(f'[模拟] {line.strip()}')
            return
        try:
            self.ser.write(line.encode('utf-8'))
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f'串口写入失败: {exc}')

    def _cmd_cb(self, msg: String):
        try:
            cmd = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().warn(f'非法指令，忽略: {msg.data[:60]}')
            return

        out = {
            'seq': int(cmd.get('seq', 0)),
            'pan': float(cmd.get('pan', 0.0)) * (-1 if self.invert_pan else 1),
            'tilt': float(cmd.get('tilt', 0.0)),
            'laser': bool(cmd.get('laser', False)),
        }
        self._last_rx = time.time()
        self._laser_on = out['laser']
        self._write(out)

    def _watchdog(self):
        if self._laser_on and (time.time() - self._last_rx) > self.timeout:
            self.get_logger().warn('指令超时，强制关闭光效')
            self._laser_on = False
            self._write({'seq': 0, 'pan': 0.0, 'tilt': 0.0, 'laser': False})

    def destroy_node(self):
        try:
            self._write({'seq': 0, 'pan': 0.0, 'tilt': 0.0, 'laser': False})
            if self.ser is not None:
                self.ser.close()
        except Exception:  # noqa: BLE001
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = GimbalBridge()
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
