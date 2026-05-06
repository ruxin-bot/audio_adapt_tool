# xfyun_mic_array

Jetson Orin Nano + 科大讯飞远扬6麦克风阵列 (XFM-DP-V0.0.18) 语音控制方案。

通过串口获取唤醒事件和声源角度，通过 ADB 拉取阵列内部 AC107 8通道录音，在 Jetson 端用 Vosk 做离线语音识别，匹配机器人控制命令。

## 架构

```
远扬6麦阵列 (OpenWrt)                      Jetson Orin Nano
┌────────────────────────┐              ┌────────────────────────────────┐
│  AC107 (8ch/16kHz)     │  串口        │  voice_ctrl/wakeup_asr.py     │
│      ├── hw ──→ demo_vtn ──────────→ │    串口协议解析 + 确认帧回复    │
│      │     (MMAP独占)  │  /dev/ttyUSB0│    IVW 唤醒事件 + 声源角度     │
│      │                 │              │                                │
│      └── hw ──→ arecord│  ADB stdout  │    kill demo → ADB arecord     │
│          (识别时独占)  │ ───────────→ │    8ch demux → Vosk 识别      │
│                        │              │    命令匹配 → restart demo     │
└────────────────────────┘              └────────────────────────────────┘
```

### 工作流程

1. 串口监听，收到心跳帧后回复确认帧（握手）
2. 说"小飞小飞"触发 IVW 唤醒事件，获取波束/角度
3. 杀掉 demo_vtn 释放 AC107 硬件
4. 通过 `adb shell arecord` 拉取 8ch PCM 实时音频
5. numpy 8ch→1ch 降混（根据波束选对应麦克风通道）
6. Vosk 离线识别 → 命令关键词匹配
7. 重启 demo_vtn，回到等待唤醒

### 为什么需要 kill demo

阵列内部的 demo_vtn 以 MMAP_INTERLEAVED 模式独占打开 AC107，ALSA dsnoop 不支持 MMAP 客户端共享。因此在识别时需要临时杀掉 demo，独占录音后再重启。

## 目录结构

```
xfyun_mic_array/
├── voice_ctrl/                  # 核心语音控制脚本
│   ├── wakeup_asr.py            # 主脚本：串口唤醒 + Vosk 识别（推荐使用）
│   ├── vosk_asr_pipeline.py     # Vosk 独立管道（交互/连续/文件 3种模式）
│   ├── aiui_serial_probe.py     # 串口协议探测工具（调试用）
│   ├── anomaly_monitor.py       # 异常声音持续监听 + DOA（分时录音）
│   ├── serial_d.py              # 讯飞官方串口处理脚本（参考）
│   └── test_msc_offline.py      # MSC 离线识别测试（SDK授权已过期，参考用）
│
├── sound_localization/          # 声源定位 & 异常检测
│   ├── doa.py                   # 幅度比声源定位（6麦环形阵列）
│   └── detector.py              # 异常声音事件检测器
│
├── ros_voice_ctrl/              # ROS1 Noetic 功能包
│   ├── CMakeLists.txt
│   ├── package.xml
│   └── scripts/
│       └── voice_ctrl_node.py   # ROS 节点：发布 /voice/* 话题
│
├── reference/                   # 参考代码
│   └── AIUITester.cpp           # C++ 串口协议源码（协议格式出处）
│
└── README.md
```

## 串口协议

帧格式（源自 `reference/AIUITester.cpp` L803-833）：

```
[0xA5] [0x01] [type] [len_lo] [len_hi] [sid_lo] [sid_hi] [payload...] [checksum]
 同步头  uid    1B     2B 小端序          2B 小端序       N bytes       1B
```

校验和：`(~sum(前面所有字节) + 1) & 0xFF`

| type | 名称 | 说明 |
|------|------|------|
| 0x01 | Shake | 心跳 (~500ms) |
| 0x04 | AIUI_MSG | 业务消息（唤醒/识别等） |
| 0xFF | CONFIRM | 确认帧（必须回复） |

**关键**：每收到一帧都必须回复确认帧，否则阵列只发心跳不发业务消息。

### IVW 唤醒事件 (type=0x04)

```json
{
  "content": {
    "eventType": 4,
    "arg1": 2,
    "info": "{\"ivw\":{\"beam\":2,\"angle\":145.0,\"score\":1280.0,...}}",
    "result": "xiao3 fei1 xiao3 fei1"
  },
  "type": "aiui_event"
}
```

| 字段 | 说明 |
|------|------|
| arg1=2 | EOS（有效唤醒） |
| arg1=3 | BOS_TIMEOUT（等说话超时，忽略） |
| beam | 波束编号 (0-5)，对应 ch0-ch5 |
| angle | 声源角度 (0°~360°) |

## 硬件连接

| 连接 | 设备 | 说明 |
|------|------|------|
| USB | /dev/snd/by-id/usb-iflytek_XFM-DP-V0.0.18_* | 音频 + ADB |
| 串口 | /dev/ttyUSB0 (CH340, 115200bps) | AIUI UART 通信 |

阵列内部：
- Card 0: audiocodec（本地播放/录音）
- Card 1: AC107 8ch ADC（6麦 + 2参考，16kHz/8ch）
- Card 2: UAC1Gadget（USB Audio 暴露给 Jetson，当前静音）

## 依赖

- Python 3 + numpy, pyserial
- [Vosk](https://github.com/alphacephei/vosk-api) (`pip3 install vosk`)
- Vosk 中文模型（推荐 `vosk-model-cn-0.22`，1.3GB）
- ADB（Jetson 与阵列通信）
- ROS Noetic（仅 ROS 节点需要）

## AC107 增益设置

阵列默认增益过高导致录音削波（PGA=30 + Digital=160），需在杀 demo 后设置：

```bash
for ch in $(seq 1 8); do
    adb shell "amixer -c 1 set 'Channel $ch PGA Gain' 15"
    adb shell "amixer -c 1 set 'Channel $ch Digital' 128"
done
```

**注意**：demo_vtn 重启后会重写 AC107 寄存器，每次杀 demo 后需重新设置。

## 使用方法

### 串口唤醒 + Vosk 识别（推荐）

```bash
python3 -u voice_ctrl/wakeup_asr.py
python3 -u voice_ctrl/wakeup_asr.py --timeout 8
python3 -u voice_ctrl/wakeup_asr.py --model /path/to/vosk-model-cn-0.22
```

### Vosk 独立识别

```bash
python3 voice_ctrl/vosk_asr_pipeline.py --mode interactive --mic 0
python3 voice_ctrl/vosk_asr_pipeline.py --mode continuous --mic 0
python3 voice_ctrl/vosk_asr_pipeline.py --mode file --file test.wav
```

### 串口探测（调试）

```bash
python3 voice_ctrl/aiui_serial_probe.py --port /dev/ttyUSB0 --baud 115200
```

### 异常声音监听

```bash
python3 voice_ctrl/anomaly_monitor.py                    # 持续分时监听
python3 voice_ctrl/anomaly_monitor.py --record 10        # 单次录10s
python3 voice_ctrl/anomaly_monitor.py --replay /tmp/x.pcm # 回放PCM
python3 voice_ctrl/anomaly_monitor.py --ros              # ROS模式
```

### ROS 节点

```bash
cd ~/catkin_ws && catkin_make
source devel/setup.bash
rosrun voice_ctrl voice_ctrl_node.py
```

ROS 话题：

| 话题 | 类型 | 说明 |
|------|------|------|
| /voice/wakeup | Bool | 唤醒事件 |
| /voice/angle | Float32 | 声源角度 |
| /voice/beam | Int32 | 波束编号 |
| /voice/text | String | Vosk 原始识别文本 |
| /voice/command | String | 匹配到的命令 |

## 命令关键词

| 中文 | 命令 |
|------|------|
| 前进/往前/向前 | forward |
| 后退/往后/向后 | backward |
| 左转/往左/向左 | turn_left |
| 右转/往右/向右 | turn_right |
| 停止/停下/暂停 | stop |
| 抓取/抓 | grab |
| 放下/松开 | release |

## 已知限制

- 识别期间唤醒功能不可用（demo_vtn 已停止）
- demo 重启需约 3s 初始化，期间无法唤醒
- Vosk 小模型 (42MB) 精度有限，推荐大模型 (1.3GB)
- AC107 增益每次杀 demo 后需重新设置

## 许可证

MIT
