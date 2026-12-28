# wheeltec_yolo

R550 月面巡视小车的感知与决策包：**YOLO 检测 + 决策状态机 + 云台串口桥接**。

| 节点 | 作用 | 输入 | 输出 |
|---|---|---|---|
| `detect_node` | YOLOv8 推理 | `/image_raw` | `/target_detection` |
| `mock_detector` | 假检测器（无模型时调逻辑） | — | `/target_detection` |
| `decide_node` | 状态机：巡视→对准→接近→展示 | `/target_detection`、`/scan` | `/cmd_vel`、`/gimbal_cmd`、`/mission_state` |
| `gimbal_bridge` | 串口转 ESP32 | `/gimbal_cmd` | `/dev/ttyUSB0` |

---

## 一、安装依赖

树莓派5 有 GPU（VideoCore VII），但 **PyTorch 用不了它**（无 CUDA、无可用后端），
所以 torch 必须是 CPU 版。PyPI 上 aarch64 的 torch wheel 本来就是 CPU-only，
`pip install` 装到的就是纯 CPU 版。

### 方式 A：离线安装（推荐，不用切网）

`wheels/` 目录已备好全部 aarch64 轮子（37 个文件，约 245 MB，torch 2.5.1 纯 CPU）。

```powershell
# Windows 端：传到车上
scp -r "C:\乱七八糟的\研究生相关\深空智能探测\wheels" wheeltec@192.168.0.100:/home/wheeltec/
```

```bash
# 车上：进容器安装（全程无需外网）
ros2
pip install --no-index --find-links=/home/wheeltec/wheels ultralytics pyserial
```

### 方式 B：在线安装（需要外网）

```bash
cd /home/wheeltec/RaspberryPi5_AP_STA
./RaspberryPi5_net_switch.sh        # 菜单选 3 → 输入 SSID → 密码
ros2
pip install ultralytics pyserial
```

> 若 `pip install torch` 找不到 aarch64 轮子，改用官方 CPU 索引：
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
> ```

### ⚠️ numpy 版本注意事项

`ultralytics` 会拉到 `numpy 2.x`，而 **ROS2 Humble 的 `cv_bridge` 是按 numpy 1.x
编译的**，升级后可能报：

```
RuntimeError: module compiled against API version 0x10 but this version of numpy is 0x...
```

本包的 `detect_node` **已不依赖 cv_bridge**（直接按 encoding 把 `Image.data`
转成 ndarray），所以自己写的节点不受影响；但如果其他原厂节点（如某些相机/图像
功能包）报这个错，就降回 numpy 1.x：

```bash
# wheels/ 里已放了 numpy 1.26.4 备用
pip install --no-index --find-links=/home/wheeltec/wheels "numpy==1.26.4"
```

### 验证

```bash
python3 -c "import torch, ultralytics, numpy; \
print('torch', torch.__version__); \
print('cuda', torch.cuda.is_available()); \
print('numpy', numpy.__version__)"
```

期望 `cuda False`（正常，树莓派没有 CUDA）。

---

## 二、编译

```bash
# 宿主机：把包放到工作空间
cp -r /path/to/wheeltec_yolo /home/wheeltec/wheeltec_ros2/src/

# 进容器编译
ros2
cd /home/wheeltec/wheeltec_ros2
colcon build --packages-select wheeltec_yolo
source install/setup.bash
```

---

## 三、先跑通路（不需要模型）

### 3.1 假检测器 + 决策（不动机器人）

```bash
# 终端A：相机
ros2 launch turn_on_wheeltec_robot wheeltec_camera.launch.py

# 终端B：雷达（决策节点用 /scan 测距）
ros2 launch turn_on_wheeltec_robot wheeltec_lidar.launch.py

# 终端C：假检测 + 决策（dry_run 默认 true，不会驱动底盘）
ros2 launch wheeltec_yolo yolo_demo.launch.py use_mock:=true
```

看状态：

```bash
ros2 topic echo /mission_state
ros2 topic echo /gimbal_cmd
```

你应该看到状态从 `PATROL → CONFIRM → ALIGN`（dry_run 下不会真的动）。

### 3.2 真实模型检测（还没训练好时可用 COCO 验证链路）

```powershell
# Windows 端：把 yolov8n.pt 传上去
scp "C:\乱七八糟的\研究生相关\深空智能探测\yolov8n.pt" `
    wheeltec@192.168.0.100:/home/wheeltec/wheeltec_ros2/models/
```

```bash
# 车上容器里
ros2 launch turn_on_wheeltec_robot wheeltec_camera.launch.py     # 终端A

ros2 run wheeltec_yolo detect_node --ros-args \                   # 终端B
  -p model_path:=/home/wheeltec/wheeltec_ros2/models/yolov8n.pt \
  -p class_alias:='person:ultraman,cat:monster'

ros2 topic echo /target_detection                                  # 终端C
ros2 topic hz /target_detection                                    # 看帧率
```

这一步能确认：图像能读到 → 推理能跑 → 结果能发出 → 延迟可测。

---

## 四、换成自己训练的模型

> ⚠️ **容器只挂载 `wheeltec_ros2` / `shared_dir` / `ros2_shared_dir`**，
> 所以模型必须放在这三个目录里。默认路径是
> `/home/wheeltec/wheeltec_ros2/models/best.pt`。

```bash
# 宿主机上建目录
mkdir -p /home/wheeltec/wheeltec_ros2/models
```

```powershell
# Windows 端上传
scp best.pt wheeltec@192.168.0.100:/home/wheeltec/wheeltec_ros2/models/
```

验证（容器里）：

```bash
ls -lh /home/wheeltec/wheeltec_ros2/models/best.pt
```

---

## 五、实车跑（会让车动！）

```bash
ros2 launch wheeltec_yolo yolo_demo.launch.py dry_run:=false
```

**第一次务必**：
1. 小车架空，或周围留 2 米以上空间
2. 手边随时能 Ctrl+C
3. 先看日志里的状态流转对不对，再落地测试

带巡视（需要 Nav2 在跑）：

```bash
ros2 launch wheeltec_nav2 wheeltec_nav2.launch.py          # 终端A
ros2 launch wheeltec_yolo yolo_demo.launch.py \
    dry_run:=false patrol_enabled:=true \
    waypoints:='1.0,0.0,0.0;1.0,1.0,1.57;0.0,1.0,3.14'
```

---

## 五、音效（让自己的声音生效）

`decide_node` 在状态切换时会用 `aplay` 播放 `sounds/` 里的 wav。

### 5.1 上传音效

```powershell
# Windows 端
scp -r "C:\乱七八糟的\研究生相关\深空智能探测\wheeltec_yolo\sounds" `
    wheeltec@192.168.0.100:/home/wheeltec/wheeltec_ros2/
```

```bash
# 宿主机确认（容器里也看得到）
ls -lh /home/wheeltec/wheeltec_ros2/sounds/
```

### 5.2 确认能出声

```bash
aplay /home/wheeltec/wheeltec_ros2/sounds/alarm.wav
```

没声音先查：

```bash
sudo apt install -y alsa-utils      # 装 aplay
amixer sset 'PCM' 90%               # 调音量
alsamixer                            # 图形化调音
aplay -l                             # 列出音频设备
```

### 5.3 换成自己的音效

**保持文件名不变，直接覆盖即可**，不用改代码。

| 文件 | 触发时机 |
|---|---|
| `alarm.wav` | 确认发现怪兽、开始接近 |
| `attack.wav` | 云台对准 + 光效开启 |
| `friendly.wav` | 识别到友方 ultraman |
| `resume.wav` | 交互结束、恢复巡视 |
| `bgm.wav` | **背景音乐，循环播放** |

要求：**WAV（PCM 未压缩）**。`aplay` 不支持 mp3，需先转换：

```bash
ffmpeg -i 素材.mp3 -ar 44100 -ac 1 -sample_fmt s16 alarm.wav
ffmpeg -i 背景乐.mp3 -ar 44100 -ac 1 -sample_fmt s16 bgm.wav
```

### 5.4 背景音乐（循环播放）

独立节点，可以和决策节点分开开关：

```bash
ros2 run wheeltec_yolo bgm_player
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `enabled` | `true` | 总开关 |
| `bgm_file` | `bgm.wav` | 循环播放的文件 |
| `duck_when_interacting` | `true` | 进入 INTERACT 时自动暂停，避免盖住攻击音效 |

```bash
# 不自动暂停
ros2 run wheeltec_yolo bgm_player --ros-args -p duck_when_interacting:=false
# 换曲
ros2 run wheeltec_yolo bgm_player --ros-args -p bgm_file:=moon_theme.wav
```

> 循环用的 BGM **建议首尾做淡入淡出**，否则接缝处会有爆音。
> 没有音频编辑软件时可以用 ffmpeg 加 0.3 秒淡入淡出：
> ```bash
> ffmpeg -i in.wav -af "afade=t=in:d=0.3,afade=t=out:st=7.7:d=0.3" out.wav
> ```

详见 [`sounds/README.md`](sounds/README.md)。

---

## 六、云台（ESP32 接好后）
```bash
ros2 launch wheeltec_yolo yolo_demo.launch.py with_gimbal:=true
```

确认串口设备：

```bash
ls -l /dev/ttyUSB*        # 或 /dev/serial/by-id/
```

不是 `ttyUSB0` 就改参数：

```bash
ros2 run wheeltec_yolo gimbal_bridge --ros-args -p port:=/dev/ttyACM0
```

---

## 七、话题数据格式

`/target_detection`（`std_msgs/String`，内容为 JSON）：

```json
{
  "stamp": 1788461234.567,
  "frame_id": "camera",
  "image_width": 640,
  "image_height": 480,
  "count": 1,
  "best": {
    "name": "monster", "cls_id": 1, "conf": 0.87,
    "x1": 210.0, "y1": 120.0, "x2": 430.0, "y2": 400.0,
    "cx": 320.0, "cy": 260.0,
    "offset": 0.35, "angle_deg": 11.8, "area_ratio": 0.12
  },
  "detections": [ ... ],
  "fps": 4.6
}
```

- `offset`：框中心相对画面中心的归一化偏移（-1 左边缘 ~ +1 右边缘）
- `angle_deg`：目标相对相机光轴的方位角（右正左负），**不是云台角度**
- 本车无深度相机，所以**没有距离字段**，距离由 `decide_node` 从 `/scan` 取

`/gimbal_cmd`（`std_msgs/String`，JSON）：

```json
{"seq": 12, "pan": -13.5, "tilt": 0.0, "laser": true}
```

`/mission_state`（`std_msgs/String`，JSON）：

```json
{"state": "APPROACH", "target": "monster", "conf": 0.87,
 "angle_deg": 11.8, "forward_dist": 1.42, "laser_on": false, "dry_run": false}
```

---

## 八、状态机说明

```
PATROL ──发现目标──► CONFIRM ──连续N帧确认──► ALIGN ──方位对准──► APPROACH
   ▲                                                              │
   └──────── COOLDOWN ◄──── INTERACT ◄──── 前进到展示距离 ─────────┘
```

**为什么 ALIGN 是"边走边转"**：本车是阿克曼底盘（前轮转向 + 后轮驱动），
**物理上不能原地旋转**。所以对准阶段用 0.06 m/s 的低速前进 + 角速度画弧对准。

**安全策略**

| 条件 | 动作 |
|---|---|
| 前方 < `safety_distance`（0.35m） | 立即停车，直接进 INTERACT |
| 目标丢失超 `target_lost_frames` 帧 | 停车，进 COOLDOWN |
| 接近超 `max_approach_time`（20s） | 停车，进 INTERACT |
| `gimbal_bridge` 超时收不到指令 | 强制关闭光效 |

---

## 九、常见问题

| 现象 | 原因 | 解决 |
|---|---|---|
| `ultralytics 未安装` | 依赖没装好 | 见第一节 |
| `模型文件不存在` | 路径不对 | 放到 `/home/wheeltec/models/best.pt` |
| 节点启动了但没检测 | 图像话题名不对 | `ros2 topic list \| grep image` 后改 `image_topic` |
| 车不动 | `dry_run` 还是 true | 加 `dry_run:=false` |
| 检测帧率很低 | 树莓派 CPU 推理限制 | 降 `imgsz`（416→320）、降 `max_fps` |
| `forward_dist` 一直是 null | `/scan` 没数据 | 确认雷达在跑 |
