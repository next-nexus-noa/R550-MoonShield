# 音效目录

当前一键巡航由 `patrol_sound` 统一播放这里的 WAV，参见项目根目录的《巡视音效_使用说明.md》。默认提示音可以替换为同名语音文件。下面的 `decide_node`、`bgm_player` 独立启动说明属于旧流程，一键巡航不需要另开这两个节点。

## 文件对应关系

| 文件名 | 播放时机 | 建议时长 |
|---|---|---|
| `alarm.wav` | 确认发现怪兽、开始接近（预警） | 0.5~1.5 s |
| `attack.wav` | 云台对准 + 光效开启（协同支援） | 0.5~2 s |
| `friendly.wav` | 识别到友方 ultraman | 0.3~1 s |
| `resume.wav` | 交互结束、恢复巡视 | 0.2~1 s |
| `bgm.wav` | **背景音乐，循环播放**（`bgm_player` 节点） | 5~30 s 可循环 |

> `bgm.wav` 会自动循环（播完立刻重播），并且在进入 `INTERACT`（光效展示）时
> **自动暂停**，展示结束再续上，避免盖住攻击音效。

## 背景音乐

独立节点 `bgm_player`，与决策节点解耦：

```bash
ros2 run wheeltec_yolo bgm_player
```

参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `enabled` | `true` | 总开关 |
| `sound_dir` | `/home/wheeltec/wheeltec_ros2/sounds` | 音效目录 |
| `bgm_file` | `bgm.wav` | 循环播放的文件 |
| `duck_when_interacting` | `true` | INTERACT 时暂停 BGM |

```bash
# 不想自动暂停
ros2 run wheeltec_yolo bgm_player --ros-args -p duck_when_interacting:=false
# 换文件
ros2 run wheeltec_yolo bgm_player --ros-args -p bgm_file:=moon_theme.wav
```

> **做循环用的 BGM 建议首尾淡入淡出**（生成脚本已这样处理），否则循环接缝处会有"咔"的爆音。

## 换成自己的音效

**只要保持文件名不变，直接覆盖即可**，不用改代码。

```powershell
# Windows 端
scp alarm.wav attack.wav wheeltec@192.168.0.100:/home/wheeltec/wheeltec_ros2/sounds/
```

## 格式要求

| 项 | 要求 |
|---|---|
| 格式 | **WAV**（PCM 未压缩） |
| 声道 | 单声道或立体声均可 |
| 采样率 | 任意（44100 / 22050 都行） |
| 位深 | 16 bit |

`aplay` **不支持 mp3**。如果素材是 mp3，先转换：

```bash
sudo apt install -y ffmpeg
ffmpeg -i my_sound.mp3 -ar 44100 -ac 1 -sample_fmt s16 my_sound.wav
```

## 试听

```bash
aplay /home/wheeltec/wheeltec_ros2/sounds/alarm.wav
```

## 调整音量

```bash
amixer sset 'PCM' 80%          # 80%
amixer sset 'PCM' 100%         # 最大
alsamixer                       # 交互式调音（上下键调，Esc 退出）
```

## 更换文件名（不想改代码路径时用参数）

```bash
ros2 run wheeltec_yolo decide_node --ros-args \
  -p sound_dir:=/home/wheeltec/wheeltec_ros2/sounds \
  -p sound_alert:=my_alarm.wav \
  -p sound_attack:=my_attack.wav
```

## 关闭音效

```bash
ros2 run wheeltec_yolo decide_node --ros-args -p sound_enabled:=false
```

> 注意：文件不存在时节点**不会报错退出**，只打一条 warn 并跳过，不影响状态机。
