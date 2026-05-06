#!/usr/bin/env python3
"""
讯飞远扬6麦克风阵列 AIUI 串口探测脚本
用途：验证串口协议解析，回复确认帧，观察是否能收到 AIUI_MSG(0x04) 事件数据

协议格式 (源自 xfspeech_ws/src/speech_command):
  [0xA5] [uid] [type] [len_lo] [len_hi] [sid_lo] [sid_hi] [payload...] [checksum]
  checksum = (~sum(前面所有字节) + 1) & 0xFF

MsgType:
  0x01 Shake        心跳
  0x02 WIFI_SETTING WiFi配置
  0x03 AIUI_SETTING AIUI设置
  0x04 AIUI_MSG     AIUI事件（核心）
  0x05 CONTROL      控制命令
  0x2A CUSTOM_MSG   自定义消息
  0xFF CONFIRM      确认帧

用法：
  python3 aiui_serial_probe.py [--port /dev/ttyUSB1] [--baud 115200]
"""

import serial
import struct
import sys
import time
import argparse
import json
from datetime import datetime


# ---- 协议常量 ----
SYNC_HEAD = 0xA5
SYNC_HEAD_SECOND = 0x01
HEADER_SIZE = 7  # sync(1) + uid(1) + type(1) + len(2) + sid(2)
CHECKSUM_SIZE = 1


class MsgType:
    SHAKE = 0x01
    WIFI_SETTING = 0x02
    AIUI_SETTING = 0x03
    AIUI_MSG = 0x04
    CONTROL = 0x05
    CUSTOM_MSG = 0x2A
    CONFIRM = 0xFF

    NAMES = {
        0x01: "Shake",
        0x02: "WIFI_SETTING",
        0x03: "AIUI_SETTING",
        0x04: "AIUI_MSG",
        0x05: "CONTROL",
        0x2A: "CUSTOM_MSG",
        0xFF: "CONFIRM",
    }

    @classmethod
    def name(cls, t):
        return cls.NAMES.get(t, f"UNKNOWN(0x{t:02X})")


class AIUIEventType:
    NAMES = {
        1: "STATE",
        2: "WAKEUP",
        3: "SLEEP",
        4: "IVW",      # 远扬6麦: IVW唤醒事件 (含唤醒词+角度+VAD状态)
        5: "RESULT",    # 识别结果 (需联网)
        6: "CMD_RETURN",
        7: "ERROR",
    }

    @classmethod
    def name(cls, t):
        return cls.NAMES.get(t, f"UNKNOWN({t})")


# ---- 帧构造 ----
def calc_checksum(data: bytes) -> int:
    """累加和的补码校验"""
    s = sum(data) & 0xFFFF
    return (~s + 1) & 0xFF


def make_confirm(sid: int) -> bytes:
    """构造确认帧，回复给阵列表示已收到消息"""
    payload = bytes([0xA5, 0x00, 0x00, 0x00])
    header = bytes([
        0xA5,                     # sync
        0x01,                     # uid
        MsgType.CONFIRM,          # type
        len(payload) & 0xFF,      # len_lo
        (len(payload) >> 8) & 0xFF,  # len_hi
        sid & 0xFF,               # sid_lo
        (sid >> 8) & 0xFF,        # sid_hi
    ])
    frame = header + payload
    chk = calc_checksum(frame)
    return frame + bytes([chk])


def make_msg_packet(sid: int, msg_type: int, payload: bytes) -> bytes:
    """构造通用消息帧"""
    header = bytes([
        0xA5,
        0x01,
        msg_type & 0xFF,
        len(payload) & 0xFF,
        (len(payload) >> 8) & 0xFF,
        sid & 0xFF,
        (sid >> 8) & 0xFF,
    ])
    frame = header + payload
    chk = calc_checksum(frame)
    return frame + bytes([chk])


# ---- 帧解析 ----
class FrameParser:
    """状态机解析串口字节流，还原完整帧"""

    def __init__(self):
        self.buf = bytearray()
        self.frame_callback = None  # fn(frame_bytes, uid, msg_type, sid, payload)

    def feed(self, data: bytes):
        self.buf.extend(data)
        self._try_parse()

    def _try_parse(self):
        while len(self.buf) >= HEADER_SIZE + CHECKSUM_SIZE:
            # 寻找同步头
            idx = self._find_sync()
            if idx < 0:
                self.buf.clear()
                return
            if idx > 0:
                self.log(f"跳过 {idx} 字节无效数据直到同步头")
                del self.buf[:idx]

            if len(self.buf) < HEADER_SIZE:
                return

            # 解析头
            uid = self.buf[1]
            msg_type = self.buf[2]
            payload_len = self.buf[3] | (self.buf[4] << 8)
            sid = self.buf[5] | (self.buf[6] << 8)
            total_len = HEADER_SIZE + payload_len + CHECKSUM_SIZE

            if len(self.buf) < total_len:
                return  # 数据不完整，等更多

            frame = bytes(self.buf[:total_len])
            del self.buf[:total_len]

            # 校验
            expected_chk = calc_checksum(frame[:-1])
            actual_chk = frame[-1]
            if expected_chk != actual_chk:
                self.log(f"CRC错误: 期望 0x{expected_chk:02X}, 实际 0x{actual_chk:02X}, 丢弃帧")
                continue

            payload = frame[HEADER_SIZE:HEADER_SIZE + payload_len]

            if self.frame_callback:
                self.frame_callback(frame, uid, msg_type, sid, payload)

    def _find_sync(self) -> int:
        """找 0xA5 0x01 同步头，返回起始索引"""
        for i in range(len(self.buf) - 1):
            if self.buf[i] == SYNC_HEAD and self.buf[i + 1] == SYNC_HEAD_SECOND:
                return i
        return -1

    def log(self, msg):
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        print(f"[{ts}] [PARSE] {msg}")


# ---- 业务处理 ----
class AIUIProbe:
    def __init__(self, port: str, baud: int):
        self.port = port
        self.baud = baud
        self.ser = None
        self.parser = FrameParser()
        self.parser.frame_callback = self.on_frame
        self.stats = {
            "shake": 0,
            "aiui_msg": 0,
            "confirm": 0,
            "other": 0,
            "crc_err": 0,
        }

    def start(self):
        print(f"打开串口: {self.port} @ {self.baud}")
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=0.1)
        except serial.SerialException as e:
            print(f"串口打开失败: {e}")
            sys.exit(1)

        print("串口已打开，等待数据... (Ctrl+C 退出)\n")
        try:
            while True:
                avail = self.ser.in_waiting
                if avail > 0:
                    data = self.ser.read(avail)
                    self.parser.feed(data)
                else:
                    time.sleep(0.01)
        except KeyboardInterrupt:
            print(f"\n\n统计: 心跳={self.stats['shake']}  AIUI消息={self.stats['aiui_msg']}  "
                  f"确认帧={self.stats['confirm']}  其他={self.stats['other']}  CRC错误={self.stats['crc_err']}")
            self.ser.close()

    def on_frame(self, frame: bytes, uid: int, msg_type: int, sid: int, payload: bytes):
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        type_name = MsgType.name(msg_type)

        # ---- 心跳 ----
        if msg_type == MsgType.SHAKE:
            self.stats["shake"] += 1
            # 心跳也要回复确认
            self._send_confirm(sid)
            # 每10次心跳打印一次，避免刷屏
            if self.stats["shake"] % 10 == 1:
                print(f"[{ts}] [Shake #{self.stats['shake']}] sid={sid} payload={payload.hex()} (已回复确认)")
            return

        # ---- 确认帧 ----
        if msg_type == MsgType.CONFIRM:
            self.stats["confirm"] += 1
            print(f"[{ts}] [CONFIRM] sid={sid} payload={payload.hex()}")
            return

        # ---- AIUI 消息 (核心!) ----
        if msg_type == MsgType.AIUI_MSG:
            self.stats["aiui_msg"] += 1
            self._send_confirm(sid)

            # 尝试解析 JSON
            try:
                text = payload.decode("utf-8", errors="replace")
            except:
                text = payload.hex()

            print(f"\n{'='*60}")
            print(f"[{ts}] [AIUI_MSG] sid={sid} len={len(payload)}")
            print(f"  RAW: {text[:200]}")

            try:
                j = json.loads(text)
                self._print_aiui_event(j)
            except json.JSONDecodeError:
                # 可能是嵌套在协议里的，尝试找 JSON 起始
                brace_idx = text.find("{")
                if brace_idx >= 0:
                    try:
                        j = json.loads(text[brace_idx:])
                        self._print_aiui_event(j)
                    except json.JSONDecodeError:
                        print(f"  JSON解析失败, 原始: {text[:300]}")
                else:
                    print(f"  非JSON数据: {text[:300]}")
            print(f"{'='*60}\n")
            return

        # ---- 其他消息 ----
        self.stats["other"] += 1
        self._send_confirm(sid)
        print(f"[{ts}] [{type_name}] sid={sid} len={len(payload)} payload={payload.hex()[:100]}")

    def _send_confirm(self, sid: int):
        """回复确认帧"""
        pkt = make_confirm(sid)
        if self.ser and self.ser.is_open:
            self.ser.write(pkt)

    def _print_aiui_event(self, j: dict):
        """格式化打印 AIUI 事件 JSON"""
        content = j.get("content")

        if isinstance(content, dict):
            event_type = content.get("eventType")
            type_name = AIUIEventType.name(event_type) if event_type is not None else "?"
            print(f"  eventType={event_type} ({type_name})")

            if event_type == 4:  # IVW 唤醒
                arg1 = content.get("arg1", "")
                result = content.get("result", "")
                ivw_states = {2: "EOS(说完)", 3: "BOS_TIMEOUT(等说话超时)"}
                print(f"  唤醒! 关键词={result} 状态={ivw_states.get(arg1, arg1)}")
                # 解析 info 里的角度和波束
                try:
                    info = json.loads(content.get("info", "{}"))
                    ivw = info.get("ivw", {})
                    if ivw:
                        print(f"  角度={ivw.get('angle','?')}° 波束={ivw.get('beam','?')} 得分={ivw.get('score','?')}")
                except:
                    pass

            elif event_type == 1:  # STATE
                arg1 = content.get("arg1", "")
                states = {0: "IDLE", 1: "READY", 2: "WORKING"}
                print(f"  状态: {states.get(arg1, arg1)}")

            elif event_type == 2:  # WAKEUP (预留)
                print(f"  WAKEUP: {content}")

            elif event_type == 5:  # RESULT
                info = j.get("info", content.get("info", ""))
                print(f"  识别结果! info={info}")

            # 打印完整 content
            print(f"  content: {json.dumps(content, ensure_ascii=False, indent=2)[:500]}")

        elif isinstance(content, str):
            msg_type_str = j.get("type", "?")
            print(f"  type={msg_type_str}")
            print(f"  content(str): {content[:300]}")

        else:
            print(f"  完整JSON: {json.dumps(j, ensure_ascii=False, indent=2)[:500]}")


def main():
    parser = argparse.ArgumentParser(description="讯飞远扬6麦阵列 AIUI 串口探测")
    parser.add_argument("--port", default="/dev/ttyUSB1", help="串口设备 (默认 /dev/ttyUSB1)")
    parser.add_argument("--baud", type=int, default=115200, help="波特率 (默认 115200)")
    args = parser.parse_args()

    probe = AIUIProbe(args.port, args.baud)
    probe.start()


if __name__ == "__main__":
    main()
