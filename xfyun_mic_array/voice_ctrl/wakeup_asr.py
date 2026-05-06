#!/usr/bin/env python3
"""
串口唤醒 + Vosk 离线识别 集成脚本
  1. 串口帧协议解析，心跳握手
  2. IVW 唤醒事件 → 解析波束/角度
  3. 杀 demo_vtn → 根据波束选通道 → Vosk 识别
  4. 打印结果，匹配命令关键词
  5. 重启 demo_vtn，回到等待唤醒

用法：
  python3 -u wakeup_asr.py
  python3 -u wakeup_asr.py --timeout 6
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import serial
from vosk import Model, KaldiRecognizer, SetLogLevel

# ---- 音频常量 ----
SAMPLE_RATE = 16000
CHANNELS = 8
BITS_PER_SAMPLE = 16
FRAME_ALIGN = CHANNELS * (BITS_PER_SAMPLE // 8)  # 16 bytes
DEMUX_FRAME_MS = 20
DEMUX_SAMPLES = int(SAMPLE_RATE * DEMUX_FRAME_MS / 1000)
DEMUX_8CH_BYTES = DEMUX_SAMPLES * FRAME_ALIGN  # 5120

# ---- 串口协议 ----
WO_SHUO = b'\xa5\x01\x01\x04\x00\x00\x00\xa5\x00\x00\x00\xb0'
QUEREN = b'\xA5\x01\xff\x04\x00\x00\x00\xA5\x00\x00\x00\xB2'

# ---- 命令关键词 ----
COMMAND_MAP = {
    "前进": "forward", "往前": "forward", "向前": "forward",
    "后退": "backward", "往后": "backward", "向后": "backward",
    "左转": "turn_left", "往左": "turn_left", "向左": "turn_left",
    "右转": "turn_right", "往右": "turn_right", "向右": "turn_right",
    "停止": "stop", "停下": "stop", "暂停": "stop",
    "抓取": "grab", "抓": "grab",
    "放下": "release", "松开": "release",
}


# ---- 帧协议解析 ----
def calc_checksum(data: bytes) -> int:
    s = sum(data) & 0xFFFF
    return (~s + 1) & 0xFF


class FrameReader:
    """从串口字节流中解析协议帧"""

    def __init__(self, ser):
        self.ser = ser
        self.buf = bytearray()

    def read_frames(self):
        """读取串口数据，返回所有完整帧的列表 [(msg_type, sid, payload), ...]"""
        # 非阻塞读取
        n = self.ser.in_waiting
        if n > 0:
            data = self.ser.read(n)
            self.buf.extend(data)

        frames = []
        while len(self.buf) >= 8:
            # 找同步头 A5 01
            if self.buf[0] != 0xA5:
                del self.buf[0]
                continue
            if len(self.buf) < 2:
                break
            if self.buf[1] != 0x01:
                del self.buf[0]
                continue
            if len(self.buf) < 7:
                break

            msg_type = self.buf[2]
            plen = self.buf[3] | (self.buf[4] << 8)
            sid = self.buf[5] | (self.buf[6] << 8)
            total = 7 + plen + 1

            if len(self.buf) < total:
                break

            frame = bytes(self.buf[:total])
            del self.buf[:total]

            if calc_checksum(frame[:-1]) != frame[-1]:
                continue

            payload = frame[7:7 + plen]
            frames.append((msg_type, sid, payload))

        return frames


# ---- 音频工具 ----
# AC107 两级增益（PGA Gain + Digital），amixer 通过 ADB 设值
# 调至 PGA=15, Digital=128 后信号正常，不需要软件降增益
SOFTWARE_GAIN_DIV = 1

def demux_8ch(data_8ch: bytes, channel: int = 0) -> bytes:
    aligned = (len(data_8ch) // FRAME_ALIGN) * FRAME_ALIGN
    if aligned < FRAME_ALIGN:
        return b""
    arr = np.frombuffer(data_8ch[:aligned], dtype=np.int16).reshape(-1, CHANNELS)
    mono = arr[:, channel].astype(np.int32) // SOFTWARE_GAIN_DIV
    return np.clip(mono, -32768, 32767).astype(np.int16).tobytes()


def set_ac107_gain():
    """杀demo后设置AC107双级增益，避免录音削波"""
    for ch in range(1, 9):
        subprocess.run(
            ["adb", "shell", f"amixer -c 1 set 'Channel {ch} PGA Gain' 15 >/dev/null 2>&1; "
                              f"amixer -c 1 set 'Channel {ch} Digital' 128 >/dev/null 2>&1"],
            capture_output=True, timeout=5
        )
    time.sleep(0.2)


def kill_demo_vtn():
    subprocess.run(
        ["adb", "shell", "start-stop-daemon -K -p /tmp/demo.pid -s 9 2>/dev/null; "
                  "killall -9 demo_vtn 2>/dev/null"],
        capture_output=True, timeout=5
    )
    time.sleep(0.8)


def start_demo_vtn():
    subprocess.run(
        ["adb", "shell",
         "cd /data/build && start-stop-daemon -S -b -m -p /tmp/demo.pid -x /data/build/demo_vtn"],
        capture_output=True, timeout=5
    )
    time.sleep(2)


def read_chunk(proc, size: int) -> bytes:
    data = b""
    while len(data) < size:
        remaining = size - len(data)
        chunk = proc.stdout.read(remaining)
        if not chunk:
            break
        data += chunk
    return data


# ---- IVW 事件解析 ----
def parse_aiui_msg(payload: bytes) -> dict:
    """解析 AIUI_MSG payload，返回事件信息"""
    try:
        text = payload.decode("utf-8", errors="replace")
    except Exception:
        return None

    brace_idx = text.find("{")
    if brace_idx < 0:
        return None

    try:
        j = json.loads(text[brace_idx:])
    except json.JSONDecodeError:
        return None

    content = j.get("content")
    if not isinstance(content, dict):
        # 可能是 "started" 等简单消息
        msg_type = j.get("type", "")
        if msg_type == "started":
            return {"type": "started", "content": str(content)[:200]}
        return None

    event_type = content.get("eventType")
    result = {
        "type": "aiui_event",
        "eventType": event_type,
    }

    if event_type == 4:  # IVW
        result["type"] = "ivw"
        result["arg1"] = content.get("arg1", "")
        result["keyword"] = content.get("result", "")

        # info 是嵌套的 JSON 字符串
        info_raw = content.get("info", "{}")
        if isinstance(info_raw, str):
            try:
                info = json.loads(info_raw)
                ivw = info.get("ivw", {})
                result["beam"] = int(ivw.get("beam", 0))
                result["angle"] = float(ivw.get("angle", 0))
                result["score"] = ivw.get("score", "?")
            except (json.JSONDecodeError, ValueError):
                result["beam"] = 0
                result["angle"] = 0.0
                result["score"] = "?"

    elif event_type == 1:  # STATE
        states = {0: "IDLE", 1: "READY", 2: "WORKING"}
        result["state"] = states.get(content.get("arg1", ""), "?")

    elif event_type == 5:  # RESULT
        result["type"] = "result"
        result["info"] = j.get("info", "")

    return result


# ---- 主逻辑 ----
class WakeupASR:
    def __init__(self, model_path: str, serial_port: str, baud: int, timeout: float = 5.0):
        self.serial_port = serial_port
        self.baud = baud
        self.timeout = timeout
        self.running = False

        SetLogLevel(-1)
        print(f"加载 Vosk 模型: {model_path}")
        self.model = Model(model_path)
        print("模型加载完成")

    def _do_recognize(self, beam: int, angle: float) -> str:
        mic_channel = min(beam, 5)
        print(f"  麦克风通道 ch{mic_channel} (波束={beam}, 角度={angle}°)")

        kill_demo_vtn()
        set_ac107_gain()

        arecord_cmd = f"arecord -D hw:sndac10710036 -f S16_LE -c {CHANNELS} -r {SAMPLE_RATE} -t raw -"
        proc = subprocess.Popen(
            ["adb", "shell", arecord_cmd],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
        )

        rec = KaldiRecognizer(self.model, SAMPLE_RATE)
        result_text = ""
        silence_frames = 0
        max_silence = int(self.timeout / (DEMUX_FRAME_MS / 1000))
        got_partial = False

        print("  正在听...")

        try:
            while self.running:
                chunk = read_chunk(proc, DEMUX_8CH_BYTES)
                if len(chunk) < FRAME_ALIGN:
                    print("  录音流断开")
                    break

                mono = demux_8ch(chunk, mic_channel)
                if not mono:
                    continue

                if rec.AcceptWaveform(mono):
                    j = json.loads(rec.Result())
                    text = j.get("text", "")
                    if text:
                        result_text += text
                        print(f"    [最终] {text}")
                        silence_frames = 0
                        got_partial = True
                else:
                    j = json.loads(rec.PartialResult())
                    partial = j.get("partial", "")
                    if partial:
                        print(f"    [部分] {partial}", end="\r")
                        silence_frames = 0
                        got_partial = True
                    else:
                        silence_frames += 1

                if got_partial and silence_frames > max_silence:
                    break

        except Exception as e:
            print(f"  识别异常: {e}")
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

        start_demo_vtn()
        print("  demo_vtn 已重启，等待唤醒...")

        return result_text.strip()

    def match_command(self, text: str) -> str:
        if not text:
            return None
        for keyword, cmd in COMMAND_MAP.items():
            if keyword in text:
                return cmd
        return None

    def run(self):
        self.running = True
        print(f"\n{'='*50}")
        print(f"  串口唤醒 + Vosk 离线识别")
        print(f"  串口: {self.serial_port} @ {self.baud}")
        print(f"  识别超时: {self.timeout}s")
        print(f"  说\"小飞小飞\"触发识别，Ctrl+C 退出")
        print(f"{'='*50}\n")

        try:
            ser = serial.Serial(self.serial_port, self.baud, 8, 'N', 1, timeout=1)
        except serial.SerialException as e:
            print(f"串口打开失败: {e}")
            return

        reader = FrameReader(ser)
        handshake_done = False

        try:
            while self.running:
                frames = reader.read_frames()

                for msg_type, sid, payload in frames:
                    # 心跳帧
                    if msg_type == 0x01:
                        if not handshake_done:
                            ser.write(QUEREN)
                            ser.flush()
                            handshake_done = True
                            print(f"[{datetime.now().strftime('%H:%M:%S')}] 握手完成，等待唤醒词...")

                    # AIUI 消息
                    elif msg_type == 0x04:
                        event = parse_aiui_msg(payload)
                        if not event:
                            continue

                        ts = datetime.now().strftime("%H:%M:%S")

                        if event["type"] == "ivw":
                            if event["arg1"] == 3:  # BOS_TIMEOUT
                                print(f"[{ts}] IVW 超时")
                                continue

                            beam = event.get("beam", 0)
                            angle = event.get("angle", 0.0)
                            score = event.get("score", "?")
                            keyword = event.get("keyword", "?")

                            print(f"\n[{ts}] *** 唤醒! ***  关键词={keyword}  "
                                  f"波束={beam}  角度={angle}°  得分={score}")

                            # Vosk 识别
                            text = self._do_recognize(beam, angle)
                            cmd = self.match_command(text)

                            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 识别结果: [{text}]")
                            if cmd:
                                print(f"[{datetime.now().strftime('%H:%M:%S')}] 匹配命令: {cmd}")
                            elif text:
                                print(f"[{datetime.now().strftime('%H:%M:%S')}] 未匹配到命令")
                            else:
                                print(f"[{datetime.now().strftime('%H:%M:%S')}] 未检测到语音")
                            print()

                            # 重置握手状态
                            handshake_done = False

                        elif event["type"] == "started":
                            print(f"[{ts}] AIUI 引擎启动: {event.get('content', '')[:80]}")

                        elif event["type"] == "result":
                            print(f"[{ts}] 识别结果(云端): {event.get('info', '')[:200]}")

                        elif event.get("eventType") == 1:
                            print(f"[{ts}] AIUI 状态: {event.get('state', '?')}")

                time.sleep(0.05)

        except KeyboardInterrupt:
            print("\n退出")
        finally:
            self.running = False
            ser.close()


def main():
    parser = argparse.ArgumentParser(description="串口唤醒 + Vosk 离线识别")
    parser.add_argument("--port", default="/dev/ttyUSB0", help="串口设备")
    parser.add_argument("--baud", type=int, default=115200, help="波特率")
    parser.add_argument("--model", default="/home/rain/Offline_code/models/vosk-model-cn-0.22",
                        help="Vosk 模型路径")
    parser.add_argument("--timeout", type=float, default=5.0, help="识别超时秒数")
    args = parser.parse_args()

    if not os.path.isdir(args.model):
        print(f"模型路径不存在: {args.model}")
        sys.exit(1)

    app = WakeupASR(args.model, args.port, args.baud, args.timeout)
    app.run()


if __name__ == "__main__":
    main()
