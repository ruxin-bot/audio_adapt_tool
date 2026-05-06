#!/usr/bin/env python3
"""
Vosk 离线语音识别管道
  麦克风阵列 → adb shell arecord (8ch PCM) → numpy demux → Vosk 识别

前置条件：
  1. demo_vtn 已停止 (hw:sndac10710036 被独占，需先释放)
  2. ADB 连接正常
  3. numpy 已安装 (用于快速 demux)

配合 aiui_serial_probe.py 使用：
  - 串口收到 IVW 唤醒事件 → 开始录音识别
  - Vosk 返回识别结果 → 匹配命令关键词

用法：
  python3 vosk_asr_pipeline.py [--model /path/to/model] [--mic 0] [--timeout 5]
  python3 vosk_asr_pipeline.py --mode continuous   # 持续识别
  python3 vosk_asr_pipeline.py --mode file --file test.wav  # 文件识别
"""

import argparse
import json
import os
import subprocess
import sys
import time
import wave
from datetime import datetime

import numpy as np
from vosk import Model, KaldiRecognizer, SetLogLevel

# ---- 常量 ----
SAMPLE_RATE = 16000
CHANNELS = 8
BITS_PER_SAMPLE = 16
FRAME_ALIGN = CHANNELS * (BITS_PER_SAMPLE // 8)  # 16 bytes per sample-frame

DEMUX_FRAME_MS = 20
DEMUX_SAMPLES = int(SAMPLE_RATE * DEMUX_FRAME_MS / 1000)  # 320
DEMUX_8CH_BYTES = DEMUX_SAMPLES * FRAME_ALIGN  # 5120

# 命令关键词映射
COMMAND_MAP = {
    "前进": "forward", "往前": "forward", "向前": "forward",
    "后退": "backward", "往后": "backward", "向后": "backward",
    "左转": "turn_left", "往左": "turn_left", "向左": "turn_left",
    "右转": "turn_right", "往右": "turn_right", "向右": "turn_right",
    "停止": "stop", "停下": "stop", "暂停": "stop",
    "抓取": "grab", "抓": "grab",
    "放下": "release", "松开": "release",
}


def demux_8ch(data_8ch: bytes, channel: int = 0) -> bytes:
    """从 8ch S16_LE 交错数据中提取单通道 (numpy)"""
    aligned = (len(data_8ch) // FRAME_ALIGN) * FRAME_ALIGN
    if aligned < FRAME_ALIGN:
        return b""
    arr = np.frombuffer(data_8ch[:aligned], dtype=np.int16).reshape(-1, CHANNELS)
    return arr[:, channel].tobytes()


class VoskASRPipeline:
    def __init__(self, model_path: str, mic_channel: int = 0, timeout: float = 5.0):
        self.mic_channel = mic_channel
        self.timeout = timeout
        self.running = False
        self.adb_proc = None

        SetLogLevel(-1)
        print(f"加载 Vosk 模型: {model_path}")
        self.model = Model(model_path)
        print("模型加载完成")

    def _kill_demo_vtn(self):
        """杀掉阵列端的 demo_vtn 以释放 AC107 硬件设备"""
        print("停止 demo_vtn (释放 hw:sndac10710036)...")
        subprocess.run(
            ["adb", "shell", "start-stop-daemon -K -p /tmp/demo.pid -s 9 2>/dev/null; "
             "killall -9 demo_vtn 2>/dev/null"],
            capture_output=True, timeout=5
        )
        time.sleep(1)

    def _start_demo_vtn(self):
        """重新启动阵列端的 demo_vtn"""
        print("重启 demo_vtn...")
        subprocess.run(
            ["adb", "shell",
             "cd /data/build && start-stop-daemon -S -b -m -p /tmp/demo.pid -x /data/build/demo_vtn"],
            capture_output=True, timeout=5
        )
        time.sleep(3)

    def _start_adb_arecord(self):
        """启动 adb shell arecord 管道"""
        arecord_cmd = (
            f"arecord -D hw:sndac10710036 "
            f"-f S16_LE -c {CHANNELS} -r {SAMPLE_RATE} -t raw -"
        )
        cmd = ["adb", "shell", arecord_cmd]
        self.adb_proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
        )
        return self.adb_proc

    def _stop_adb_arecord(self):
        if self.adb_proc:
            self.adb_proc.terminate()
            try:
                self.adb_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.adb_proc.kill()
            self.adb_proc = None

    def _read_chunk(self, proc, size: int) -> bytes:
        """读取指定大小的音频数据，处理不完整读取"""
        data = b""
        while len(data) < size:
            remaining = size - len(data)
            chunk = proc.stdout.read(remaining)
            if not chunk:
                break
            data += chunk
        return data

    def recognize_once(self) -> str:
        """单次识别：杀demo→录音→demux→Vosk→重启demo"""
        self._kill_demo_vtn()
        time.sleep(0.5)

        proc = self._start_adb_arecord()
        rec = KaldiRecognizer(self.model, SAMPLE_RATE)

        result_text = ""
        silence_frames = 0
        max_silence = int(self.timeout / (DEMUX_FRAME_MS / 1000))
        got_partial = False

        print("正在听... (说话后自动停止)")

        try:
            while self.running:
                chunk = self._read_chunk(proc, DEMUX_8CH_BYTES)
                if len(chunk) < FRAME_ALIGN:
                    print("录音流断开")
                    break

                mono = demux_8ch(chunk, self.mic_channel)
                if not mono:
                    continue

                if rec.AcceptWaveform(mono):
                    j = json.loads(rec.Result())
                    text = j.get("text", "")
                    if text:
                        result_text += text
                        print(f"  [最终] {text}")
                        silence_frames = 0
                        got_partial = True
                else:
                    j = json.loads(rec.PartialResult())
                    partial = j.get("partial", "")
                    if partial:
                        print(f"  [部分] {partial}", end="\r")
                        silence_frames = 0
                        got_partial = True
                    else:
                        silence_frames += 1

                if got_partial and silence_frames > max_silence:
                    print()
                    break

        except KeyboardInterrupt:
            pass
        finally:
            self._stop_adb_arecord()
            self._start_demo_vtn()

        final = json.loads(rec.FinalResult())
        text = final.get("text", "")
        if text:
            result_text += text

        return result_text.strip()

    def match_command(self, text: str) -> str:
        if not text:
            return None
        for keyword, cmd in COMMAND_MAP.items():
            if keyword in text:
                return cmd
        return None

    def run_interactive(self):
        """交互模式：每次 Enter 触发识别"""
        self.running = True
        print(f"\n=== Vosk 离线语音识别 (通道={self.mic_channel}, 超时={self.timeout}s) ===")
        print("按 Ctrl+C 退出\n")

        try:
            while self.running:
                input("按 Enter 开始识别 (或 Ctrl+C 退出)...")
                text = self.recognize_once()
                cmd = self.match_command(text)
                print(f"\n识别结果: [{text}]")
                if cmd:
                    print(f"匹配命令: {cmd}")
                else:
                    print("未匹配到命令")
        except KeyboardInterrupt:
            print("\n退出")
        finally:
            self.running = False

    def run_continuous(self):
        """连续模式：杀demo→持续录音→Vosk→退出时重启demo"""
        self.running = True
        self._kill_demo_vtn()
        time.sleep(0.5)

        proc = self._start_adb_arecord()
        rec = KaldiRecognizer(self.model, SAMPLE_RATE)

        print(f"\n=== Vosk 连续识别 (通道={self.mic_channel}) ===")
        print("按 Ctrl+C 退出\n")

        try:
            while self.running:
                chunk = self._read_chunk(proc, DEMUX_8CH_BYTES)
                if len(chunk) < FRAME_ALIGN:
                    print("录音流断开，重连...")
                    self._stop_adb_arecord()
                    time.sleep(1)
                    proc = self._start_adb_arecord()
                    continue

                mono = demux_8ch(chunk, self.mic_channel)
                if not mono:
                    continue

                if rec.AcceptWaveform(mono):
                    j = json.loads(rec.Result())
                    text = j.get("text", "")
                    if text:
                        cmd = self.match_command(text)
                        ts = datetime.now().strftime("%H:%M:%S")
                        print(f"[{ts}] 识别: {text}  →  {cmd or '无匹配'}")
                else:
                    j = json.loads(rec.PartialResult())
                    partial = j.get("partial", "")
                    if partial:
                        print(f"  [部分] {partial}", end="\r")

        except KeyboardInterrupt:
            print("\n退出")
        finally:
            self.running = False
            self._stop_adb_arecord()
            self._start_demo_vtn()

    def run_from_file(self, wav_path: str):
        """从本地 WAV 文件识别 (测试用)"""
        wf = wave.open(wav_path, "rb")
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != SAMPLE_RATE:
            print(f"警告: WAV 格式不匹配 (ch={wf.getnchannels()}, width={wf.getsampwidth()}, "
                  f"rate={wf.getframerate()})，需要单声道/16bit/16kHz")

        rec = KaldiRecognizer(self.model, SAMPLE_RATE)
        result_text = ""

        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                j = json.loads(rec.Result())
                text = j.get("text", "")
                if text:
                    result_text += text + " "
                    print(f"  [最终] {text}")

        final = json.loads(rec.FinalResult())
        text = final.get("text", "")
        if text:
            result_text += text

        wf.close()
        print(f"\n识别结果: [{result_text.strip()}]")


def main():
    parser = argparse.ArgumentParser(description="Vosk 离线语音识别管道")
    parser.add_argument("--model", default="/home/rain/Offline_code/models/vosk-model-small-cn-0.22",
                        help="Vosk 模型路径")
    parser.add_argument("--mic", type=int, default=0,
                        help="麦克风通道 (0-5, 默认0)")
    parser.add_argument("--timeout", type=float, default=5.0,
                        help="单次识别超时秒数 (默认5)")
    parser.add_argument("--mode", choices=["interactive", "continuous", "file"],
                        default="interactive",
                        help="运行模式")
    parser.add_argument("--file", default=None, help="WAV 文件路径 (file 模式)")
    args = parser.parse_args()

    if not os.path.isdir(args.model):
        print(f"模型路径不存在: {args.model}")
        sys.exit(1)

    pipeline = VoskASRPipeline(args.model, args.mic, args.timeout)

    if args.mode == "file":
        if not args.file:
            print("file 模式需要 --file 参数")
            sys.exit(1)
        pipeline.run_from_file(args.file)
    elif args.mode == "continuous":
        pipeline.run_continuous()
    else:
        pipeline.run_interactive()


if __name__ == "__main__":
    main()
