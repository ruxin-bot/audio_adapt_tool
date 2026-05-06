#!/usr/bin/env python3
"""
voice_ctrl_node.py — 讯飞远扬6麦阵列 ROS 节点

功能:
  1. 串口帧协议解析 + 心跳握手 → 接收 IVW 唤醒事件
  2. 唤醒后杀 demo → 设 AC107 增益 → ADB 录音 → Vosk 离线 ASR
  3. 终端输出: 唤醒事件、角度、识别结果、匹配命令
  4. ROS 话题发布: /voice/wakeup, /voice/angle, /voice/command

运行:
  rosrun voice_ctrl voice_ctrl_node.py
"""

import json
import subprocess
import sys
import time

import numpy as np
import rospy
from std_msgs.msg import Bool, Float32, String, Int32
import serial
from vosk import Model, KaldiRecognizer, SetLogLevel

# ── 音频常量 ──
SAMPLE_RATE = 16000
CHANNELS = 8
BITS = 16
FRAME_ALIGN = CHANNELS * (BITS // 8)  # 16 bytes
DEMUX_MS = 20
DEMUX_SAMPLES = int(SAMPLE_RATE * DEMUX_MS / 1000)
DEMUX_BYTES = DEMUX_SAMPLES * FRAME_ALIGN  # 5120

# ── 命令关键词映射 ──
COMMAND_MAP = {
    "前进": "forward",   "往前": "forward",   "向前": "forward",
    "后退": "backward",  "往后": "backward",  "向后": "backward",
    "左转": "turn_left", "往左": "turn_left",  "向左": "turn_left",
    "右转": "turn_right","往右": "turn_right", "向右": "turn_right",
    "停止": "stop",      "停下": "stop",      "暂停": "stop",
    "抓取": "grab",      "抓": "grab",
    "放下": "release",   "松开": "release",
}


# ── 工具函数 ──

def calc_checksum(data: bytes) -> int:
    s = sum(data) & 0xFFFF
    return (~s + 1) & 0xFF


def make_confirm(sid: int) -> bytes:
    """构造确认帧（sid 原样回传）"""
    frame = bytes([
        0xA5, 0x01, 0xFF, 0x04, 0x00,
        sid & 0xFF, (sid >> 8) & 0xFF,
        0xA5, 0x00, 0x00, 0x00,
    ])
    sum_all = sum(frame) & 0xFFFF
    ck = (~sum_all + 1) & 0xFF
    return frame + bytes([ck])


def read_frames(ser, buf: bytearray):
    """从串口读数据，返回 [(msg_type, sid, payload), ...]"""
    n = ser.in_waiting
    if n:
        buf.extend(ser.read(n))

    frames = []
    while len(buf) >= 8:
        if buf[0] != 0xA5 or buf[1] != 0x01:
            buf.pop(0)
            continue
        if len(buf) < 7:
            break
        plen = buf[3] | (buf[4] << 8)
        sid = buf[5] | (buf[6] << 8)
        total = 7 + plen + 1
        if len(buf) < total:
            break

        frame = bytes(buf[:total])
        msg_type = frame[2]
        del buf[:total]

        if calc_checksum(frame[:-1]) != frame[-1]:
            continue

        frames.append((msg_type, sid, frame[7:7 + plen]))

    return frames


def parse_aiui_msg(payload: bytes):
    """解析 AIUI_MSG payload → dict"""
    try:
        text = payload.decode("utf-8", errors="replace")
    except Exception:
        return None
    i = text.find("{")
    if i < 0:
        return None
    try:
        j = json.loads(text[i:])
    except json.JSONDecodeError:
        return None

    content = j.get("content")
    if not isinstance(content, dict):
        if j.get("type") == "started":
            return {"type": "started", "version": str(content)[:200]}
        return None

    ev = content.get("eventType")
    if ev != 4:
        return None

    result = {"type": "ivw", "arg1": content.get("arg1")}
    result["keyword"] = content.get("result", "")

    info_raw = content.get("info", "{}")
    if isinstance(info_raw, str):
        try:
            info = json.loads(info_raw).get("ivw", {})
            result["beam"] = int(info.get("beam", 0))
            result["angle"] = float(info.get("angle", 0))
            result["score"] = info.get("score", "?")
        except Exception:
            result["beam"] = result["angle"] = 0
            result["score"] = "?"
    return result


def set_ac107_gain():
    """杀 demo 后设 AC107 双级增益，避免削波"""
    for ch in range(1, 9):
        subprocess.run(
            ["adb", "shell",
             f"amixer -c 1 set 'Channel {ch} PGA Gain' 15 >/dev/null 2>&1; "
             f"amixer -c 1 set 'Channel {ch} Digital' 128 >/dev/null 2>&1"],
            capture_output=True, timeout=5)
    time.sleep(0.2)


def kill_demo():
    subprocess.run(
        ["adb", "shell",
         "start-stop-daemon -K -p /tmp/demo.pid -s 9 2>/dev/null; "
         "killall -9 demo_vtn 2>/dev/null"],
        capture_output=True, timeout=5)
    time.sleep(0.8)


def start_demo():
    subprocess.run(
        ["adb", "shell",
         "cd /data/build && start-stop-daemon -S -b -m -p /tmp/demo.pid "
         "-x /data/build/demo_vtn"],
        capture_output=True, timeout=5)
    time.sleep(2)


def demux_8ch(data: bytes, channel: int) -> bytes:
    aligned = (len(data) // FRAME_ALIGN) * FRAME_ALIGN
    if aligned < FRAME_ALIGN:
        return b""
    arr = np.frombuffer(data[:aligned], dtype=np.int16).reshape(-1, CHANNELS)
    return arr[:, channel].tobytes()


def match_command(text: str):
    if not text:
        return None
    for kw, cmd in COMMAND_MAP.items():
        if kw in text:
            return cmd
    return None


# ── ROS 节点 ──

class VoiceCtrlNode:
    def __init__(self):
        rospy.init_node("voice_ctrl_node", anonymous=False)

        # 参数
        port = rospy.get_param("~port", "/dev/ttyUSB0")
        baud = rospy.get_param("~baud", 115200)
        model_path = rospy.get_param("~model",
            "/home/rain/Offline_code/models/vosk-model-cn-0.22")
        timeout = rospy.get_param("~timeout", 6.0)

        # 话题发布
        self.pub_wakeup = rospy.Publisher("/voice/wakeup", Bool, queue_size=10)
        self.pub_angle = rospy.Publisher("/voice/angle", Float32, queue_size=10)
        self.pub_beam = rospy.Publisher("/voice/beam", Int32, queue_size=10)
        self.pub_text = rospy.Publisher("/voice/text", String, queue_size=10)
        self.pub_cmd = rospy.Publisher("/voice/command", String, queue_size=10)

        # 加载 Vosk
        SetLogLevel(-1)
        rospy.loginfo(f"加载 Vosk 模型: {model_path}")
        self.model = Model(model_path)
        rospy.loginfo("模型加载完成")

        # 打开串口
        try:
            self.ser = serial.Serial(port, baud, 8, 'N', 1, timeout=1)
        except serial.SerialException as e:
            rospy.logfatal(f"串口打开失败: {e}")
            sys.exit(1)

        self.timeout = timeout
        self.rx_buf = bytearray()
        self.handshake_ok = False
        self.rate = rospy.Rate(50)  # 50Hz

    def run(self):
        rospy.loginfo(f"串口 {self.ser.port} @ {self.ser.baudrate}")
        rospy.loginfo("等待唤醒... (说 \"小飞小飞\")")

        while not rospy.is_shutdown():
            frames = read_frames(self.ser, self.rx_buf)

            for msg_type, sid, payload in frames:
                # 心跳 → 回复确认（单次握手）
                if msg_type == 0x01 and not self.handshake_ok:
                    self.ser.write(make_confirm(sid))
                    self.ser.flush()
                    self.handshake_ok = True
                    rospy.loginfo("握手完成，等待唤醒词...")

                # AIUI 消息 → 检查 IVW 事件
                elif msg_type == 0x04:
                    ev = parse_aiui_msg(payload)
                    if ev is None or ev.get("type") != "ivw":
                        continue
                    if ev.get("arg1") == 3:  # BOS_TIMEOUT 超时
                        continue

                    self._handle_wakeup(ev)

                    # 唤醒后重置握手（demo 重启后重新握手）
                    self.handshake_ok = False

            self.rate.sleep()

        self.ser.close()

    def _handle_wakeup(self, ev: dict):
        beam = ev.get("beam", 0)
        angle = ev.get("angle", 0.0)
        score = ev.get("score", "?")

        rospy.loginfo(f"\n{'='*55}")
        rospy.loginfo(f"*** 唤醒! ***  波束={beam}  角度={angle}°  得分={score}")

        # 发布话题
        self.pub_wakeup.publish(Bool(True))
        self.pub_angle.publish(Float32(angle))
        self.pub_beam.publish(Int32(beam))

        # 录音 + 识别
        text = self._recognize(beam)

        # 发布并打印结果
        self.pub_text.publish(String(text))
        rospy.loginfo(f"识别结果: [{text}]")

        cmd = match_command(text)
        if cmd:
            self.pub_cmd.publish(String(cmd))
            rospy.loginfo(f"匹配命令: {cmd}")
        elif text:
            rospy.loginfo("未匹配到命令")
        else:
            rospy.loginfo("未检测到语音")
        rospy.loginfo(f"{'='*55}\n")

    def _recognize(self, beam: int) -> str:
        ch = min(beam, 5)
        rospy.loginfo(f"用 ch{ch} (波束={beam}) 录音中...")

        # 杀 demo → 设增益 → 录音
        kill_demo()
        set_ac107_gain()

        proc = subprocess.Popen(
            ["adb", "shell",
             f"arecord -D hw:sndac10710036 -f S16_LE -c {CHANNELS} "
             f"-r {SAMPLE_RATE} -t raw -"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)

        rec = KaldiRecognizer(self.model, SAMPLE_RATE)
        result_text = ""
        silence = 0
        max_silence = int(self.timeout / (DEMUX_MS / 1000))
        got_speech = False

        try:
            while not rospy.is_shutdown():
                chunk = proc.stdout.read(DEMUX_BYTES)
                if len(chunk) < FRAME_ALIGN:
                    break

                mono = demux_8ch(chunk, ch)
                if not mono:
                    continue

                if rec.AcceptWaveform(mono):
                    j = json.loads(rec.Result())
                    t = j.get("text", "")
                    if t:
                        result_text += t
                        got_speech = True
                        silence = 0
                else:
                    j = json.loads(rec.PartialResult())
                    if j.get("partial", ""):
                        got_speech = True
                        silence = 0
                    else:
                        silence += 1

                if got_speech and silence > max_silence:
                    break
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()

        final = json.loads(rec.FinalResult())
        text = final.get("text", "")
        if text:
            result_text += text

        # 重启 demo 恢复唤醒
        start_demo()

        return result_text.strip()


if __name__ == "__main__":
    try:
        node = VoiceCtrlNode()
        node.run()
    except rospy.ROSInterruptException:
        pass
