# R550 月面基地动态巡视与语义地图

在 WHEELTEC R550 上运行的室内场景演示项目。二维雷达负责建图和检测环境变化，固定相机配合 YOLOv8n 识别道具，ROS 2 管理巡航、语义地图和演示流程，ESP32-S3 驱动水平云台。

| 路径 | 内容 |
| --- | --- |
| [wheeltec_yolo](wheeltec_yolo/) | ROS 2 Python 包、节点、参数、启动脚本、测试和提示音 |
| [R550_ESP32](R550_ESP32/) | PlatformIO 工程及舵机串口测试说明 |
| [技术清单](R550_功能模块与硬件算法清单.md) | 模块、算法、硬件与实测范围 |
| [演示命令](演示命令_最精简版.md) | 建图、串口桥、巡航、Foxglove 和视频 |

## 部署

本仓库以已安装 WHEELTEC 底盘驱动、雷达、相机、Nav2、SLAM Toolbox 和 RRT 探索包的 ROS 2 Humble 工作区为基础。车端还需安装 Ultralytics、pyserial，按需安装 foxglove_bridge、web_video_server。厂商工作区、模型权重、实车地图、背景音乐及录屏由使用者另行准备。

将仓库中的 wheeltec_yolo 目录放到车端工作区 src 下，在 ROS 2 容器中执行

```bash
cd /home/wheeltec/wheeltec_ros2
source /opt/ros/humble/setup.bash
colcon build --packages-select wheeltec_yolo --symlink-install
source install/setup.bash
```

按演示命令准备地图和专用模型 `models/moonshield_v1_2.pt`。核对 `wheeltec_yolo/config/patrol_stack.json` 中的导航参数路径、相机话题和设备地址。配置文件保留早期通用模型的类别映射，使用专用模型时应按演示命令覆盖模型和类别映射。

实车启动前检查定位和周围空间。当前配置 `backup_force` 为 true，定时倒退不检查后方障碍。首次调试建议加 `-p backup_force:=false`。串口桥单独启动，水平反向默认开启。ESP32 固件用 PlatformIO 打开 R550_ESP32 工程烧录。

## 本地测试

从仓库根目录运行

```bash
cd wheeltec_yolo
python -m unittest discover -s tools -p 'test_*.py'
```

离线测试不能替代实车定位、避障和舵机方向验证。
