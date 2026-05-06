#!/usr/bin/env python3
"""
anomaly_monitor.py — 异常声音持续监听 + 幅度 DOA

工作模式:
  后台运行, 通过 ADB 间歇录音 (与 demo_vtn 分时共享 AC107),
  实时做异常检测和粗粒度定位。

  由于 AC107 硬件独占问题, 录音时需短暂停止 demo_vtn,
  录完后立即重启。

用法:
  python3 anomaly_monitor.py                     # 持续监听 (分时模式)
  python3 anomaly_monitor.py --record 10         # 录 10s 测试
  python3 anomaly_monitor.py --replay /tmp/x.pcm # 回放测试
  python3 anomaly_monitor.py --ros               # ROS 模式
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque

import numpy as np

# 添加 sound_localization 到 path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../sound_localization"))
from doa import AmpRatioDOA
from detector import AnomalyDetector, EventType

# ── 常量 ──
SAMPLE_RATE = 16000
CHANNELS = 8
FRAME_ALIGN = CHANNELS * 2  # 16 bytes

# 录音命令 — 直接使用 hw 设备 (需暂停 demo_vtn)
RECORD_CMD = [
    "adb", "shell",
    "arecord -D hw:sndac10710036 -f S16_LE -c 8 -r 16000 -t raw -"
]

# demo_vtn 路径
DEMO_VTN_DIR = "/data/build"
DEMO_VTN_BIN = "/data/build/demo_vtn"

# ── 分时录音参数 ──
RECORD_SEC = 2        # 每次录音时长 (秒)
RECORD_INTERVAL = 20  # 录音间隔 (秒)
WARMUP_SEC = 5        # 首次基线录音 (秒)
DEMO_VTN_START_WAIT = 3  # demo_vtn 启动等待时间

# ── 延时时间线 ──
TIMELINE_SEC = 30


def event_icon(t: EventType) -> str:
    return {"impact": "impact", "hiss": "hiss", "rumble": "rumble", "alarm": "alarm",
            "speech": "speech", "click": "click", "unknown": "unknown"}.get(t.value, "?")


def event_label(t: EventType) -> str:
    return {"impact": "撞击", "hiss": "泄漏", "rumble": "轰鸣",
            "alarm": "警报", "speech": "人声", "click": "断裂",
            "unknown": "异常"}.get(t.value, "异常")


def compass(deg: float) -> str:
    dirs = [(0, "前"), (45, "右前"), (90, "右"), (135, "右后"),
            (180, "后"), (225, "左后"), (270, "左"), (315, "左前")]
    c = min(dirs, key=lambda d: abs((d[0] - deg) % 360))
    return c[1]


class AnomalyMonitor:
    """ADB 间歇录音 + 异常声音检测"""

    def __init__(self, threshold: float = 3.0, ros_mode: bool = False,
                 record_sec: int = RECORD_SEC, interval: int = RECORD_INTERVAL):
        self.threshold = threshold
        self.ros_mode = ros_mode
        self.record_sec = record_sec
        self.interval = interval
        self.running = True

        # 检测器
        self.detector = AnomalyDetector(
            fs=SAMPLE_RATE, threshold=threshold, min_event_duration=0.3)
        self.doa = AmpRatioDOA()

        self.warmed_up = False
        self._adb_proc = None
        self._demo_vtn_proc = None  # adb shell 进程引用
        self._event_history = deque(maxlen=50)
        self._demo_vtn_pid = None

        if ros_mode:
            self._init_ros()

    def _init_ros(self):
        import rospy
        from std_msgs.msg import String, Float32
        rospy.init_node("anomaly_monitor", anonymous=False)
        self._pub_event = rospy.Publisher("/voice/anomaly_event", String, queue_size=10)
        self._pub_angle = rospy.Publisher("/voice/anomaly_angle", Float32, queue_size=10)
        rospy.loginfo("anomaly_monitor ROS 节点已启动")

    # ── demo_vtn 管理 ──

    def _find_demo_vtn(self) -> bool:
        """检查 demo_vtn 是否在运行"""
        try:
            out = subprocess.check_output(
                ["adb", "shell", "ps | grep demo_vtn | grep -v grep"],
                timeout=5).decode().strip()
            if out:
                self._demo_vtn_pid = int(out.split(None, 1)[0])
                return True
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
            pass
        self._demo_vtn_pid = None
        return False

    def _kill_demo_vtn(self):
        if self._find_demo_vtn():
            print(f"  [demo_vtn] 暂停 PID {self._demo_vtn_pid}")
            subprocess.run(["adb", "shell", f"kill {self._demo_vtn_pid}"],
                           timeout=5, capture_output=True)
            time.sleep(0.5)

    def _start_demo_vtn(self):
        print("  [demo_vtn] 重启...")
        # 清理上一个 adb shell 进程
        if self._demo_vtn_proc:
            try:
                self._demo_vtn_proc.poll()
            except Exception:
                pass
        # 用 Popen 后台运行, 避免子进程随 adb shell 退出
        self._demo_vtn_proc = subprocess.Popen(
            ["adb", "shell",
             f"cd {DEMO_VTN_DIR} && LD_LIBRARY_PATH=. {DEMO_VTN_BIN} > /tmp/demo_vtn.log 2>&1"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # 等待就绪
        for _ in range(DEMO_VTN_START_WAIT):
            time.sleep(1)
            if self._find_demo_vtn():
                print(f"  [demo_vtn] 就绪 PID {self._demo_vtn_pid}")
                return
        print("  [demo_vtn] 警告: 未检测到进程")

    # ── ADB 录音管理 ──

    def _start_recording(self):
        """杀掉 demo_vtn, 启动录音"""
        self._kill_demo_vtn()
        print("  [录音] 启动...")
        try:
            self._adb_proc = subprocess.Popen(
                RECORD_CMD, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, bufsize=0)
        except FileNotFoundError:
            print("  [错误] ADB 未找到")
            return False
        time.sleep(0.5)
        return True

    def _stop_recording(self):
        """停止录音, 重启 demo_vtn"""
        if self._adb_proc:
            self._adb_proc.terminate()
            try:
                self._adb_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._adb_proc.kill()
            self._adb_proc = None
        print("  [录音] 停止")
        self._start_demo_vtn()

    # ── 音频处理 ──

    def _read_chunk(self, n_bytes: int) -> bytes:
        """从 ADB 管道读取固定字节"""
        raw = b""
        while len(raw) < n_bytes and self.running:
            remaining = n_bytes - len(raw)
            chunk = self._adb_proc.stdout.read(min(4096, remaining))
            if not chunk:
                break
            raw += chunk
        return raw

    def _process_chunk(self, raw: bytes, ts: float):
        """处理一段 8ch PCM 数据"""
        aligned = (len(raw) // FRAME_ALIGN) * FRAME_ALIGN
        if aligned < FRAME_ALIGN:
            return []
        audio = np.frombuffer(raw[:aligned], dtype=np.int16).reshape(-1, CHANNELS)

        if audio.shape[0] < SAMPLE_RATE * 0.2:
            return []

        events = []
        if not self.warmed_up:
            warmup_len = min(int(SAMPLE_RATE * 3), audio.shape[0])
            self.detector.warmup(audio[:warmup_len])
            self.warmed_up = True
            if audio.shape[0] > warmup_len:
                evts = self.detector.process(audio[warmup_len:], doa_estimator=self.doa)
                for e in evts:
                    e.start_time += warmup_len / SAMPLE_RATE
                    e.end_time += warmup_len / SAMPLE_RATE
                events = evts
        else:
            events = self.detector.process(audio, doa_estimator=self.doa)

        for e in events:
            e.start_time += ts
            e.end_time += ts

        return events

    # ── 主循环 ──

    def run_continuous(self, callback=None):
        """分时录音 + 检测循环"""
        print(f"[启动] 异常监听 (阈值={self.threshold})")
        print(f"[启动] 分时模式: 录音 {self.record_sec}s / 间隔 {self.interval}s")
        print()

        if not self.ros_mode:
            print("    事件监控中... (Ctrl+C 退出)")
            print("    ─────────────────────────────")

        self.warmed_up = False

        try:
            first_cycle = True
            while self.running:
                # 1) 暂停 demo_vtn, 开始录音
                if not self._start_recording():
                    time.sleep(self.interval)
                    continue

                # 2) 读取音频: 首次用 WARMUP_SEC 做基线, 之后用 record_sec
                rec_sec = WARMUP_SEC if first_cycle else self.record_sec
                n_bytes = int(SAMPLE_RATE * rec_sec * CHANNELS * 2)
                raw = self._read_chunk(n_bytes)

                # 3) 停止录音, 重启 demo_vtn
                self._stop_recording()

                if len(raw) < FRAME_ALIGN:
                    print("  [警告] 录音数据不足, 跳过")
                    time.sleep(1)
                    continue

                # 4) 处理
                ts = time.time()
                events = self._process_chunk(raw, ts)

                for e in events:
                    self._event_history.append(e)
                    if callback:
                        callback(e)
                    else:
                        self._print_event(e)
                        self._print_status()

                first_cycle = False

                # 5) 等待到下一次录音
                remaining = self.interval - rec_sec
                if remaining > 0:
                    for _ in range(int(remaining)):
                        if not self.running:
                            break
                        time.sleep(1)

        except KeyboardInterrupt:
            print("\n[停止] 用户中断")
        finally:
            if self._adb_proc:
                self._adb_proc.terminate()
            # 确保 demo_vtn 在退出时运行
            if not self._find_demo_vtn():
                self._start_demo_vtn()
            # 清理 adb shell 引用
            if self._demo_vtn_proc:
                try:
                    self._demo_vtn_proc.wait(timeout=2)
                except Exception:
                    pass
                self._demo_vtn_proc = None

    def run_once(self, duration: float):
        """单次录音 + 检测 (不干扰 demo_vtn)"""
        print(f"[单次] 录音 {duration:.0f}s (暂停 demo_vtn)...")
        if not self._start_recording():
            return

        n_bytes = int(SAMPLE_RATE * duration * CHANNELS * 2)
        raw = self._read_chunk(n_bytes)
        self._stop_recording()

        if len(raw) < FRAME_ALIGN:
            print("[错误] 录音失败")
            return

        print(f"[处理] {len(raw)} 字节")
        audio = np.frombuffer(raw, dtype=np.int16)
        aligned = (len(audio) // CHANNELS) * CHANNELS
        audio = audio[:aligned].reshape(-1, CHANNELS)

        print(f"[音频] {audio.shape[0]/SAMPLE_RATE:.1f}s, {audio.shape[1]}ch")

        warmup_len = min(int(SAMPLE_RATE * 3), audio.shape[0] // 2)
        self.detector.warmup(audio[:warmup_len])
        events = self.detector.process(audio[warmup_len:], doa_estimator=self.doa)

        if not events:
            print("[结果] 未检测到异常事件")
        else:
            print(f"[结果] 检测到 {len(events)} 个事件:")
            for e in events:
                dur = e.end_time - e.start_time
                angle_str = f"{e.angle:.0f}°" if e.angle is not None else "--"
                dir_str = compass(e.angle) if e.angle is not None else "?"
                print(f"  {event_icon(e.type)} {event_label(e.type):4s}  "
                      f"{angle_str:>4} {dir_str}  "
                      f"conf={e.confidence:.0%}  dur={dur:.1f}s  "
                      f"t={warmup_len/SAMPLE_RATE+e.start_time:.1f}s")

        doa_r = self.doa.estimate(audio)
        print(f"[全局DOA] {doa_r['angle']:.0f}° {compass(doa_r['angle'])}  "
              f"conf={doa_r['confidence']:.2f}  "
              f"chRMS: {[f'{r:.0f}' for r in doa_r['channel_rms']]}")

    # ── 输出 ──

    def _print_event(self, e):
        icon = event_icon(e.type)
        label = event_label(e.type)
        dur = e.end_time - e.start_time
        angle_str = f"{e.angle:.0f}°" if e.angle is not None else "--"
        dir_str = compass(e.angle) if e.angle is not None else "?"
        print(f"  [{time.strftime('%H:%M:%S')}] {icon} {label}  "
              f"{angle_str:>4} {dir_str}  "
              f"conf={e.confidence:.0%}  dur={dur:.1f}s")

    def _print_status(self):
        if len(self._event_history) < 2:
            return
        now = time.time()
        recent = [e for e in self._event_history if now - e.end_time < TIMELINE_SEC]
        if not recent:
            return
        line = "  [近期] "
        for e in recent[-10:]:
            t_ago = int(now - e.end_time)
            icon = event_icon(e.type)
            line += f"{icon}{t_ago}s "
        print(line)


def replay_file(path: str, threshold: float):
    """从 PCM 文件回放测试"""
    if not os.path.exists(path):
        print(f"[错误] 文件不存在: {path}")
        return

    data = np.fromfile(path, dtype=np.int16)
    aligned = (len(data) // 8) * 8
    audio = data[:aligned].reshape(-1, 8)

    print(f"[回放] {path}")
    print(f"[音频] {audio.shape[0]/SAMPLE_RATE:.1f}s, {audio.shape[1]}ch")

    monitor = AnomalyMonitor(threshold=threshold)
    warmup_len = min(int(SAMPLE_RATE * 3), audio.shape[0] // 2)
    monitor.detector.warmup(audio[:warmup_len])
    events = monitor.detector.process(audio[warmup_len:],
                                       doa_estimator=monitor.doa)

    if not events:
        print("[结果] 未检测到异常事件")
    else:
        print(f"[结果] {len(events)} 个事件:")
        for e in events:
            dur = e.end_time - e.start_time
            angle_str = f"{e.angle:.0f}°" if e.angle is not None else "--"
            dir_str = compass(e.angle) if e.angle is not None else "?"
            print(f"  {event_icon(e.type)} {event_label(e.type):4s}  "
                  f"{angle_str:>4} {dir_str}  "
                  f"conf={e.confidence:.0%}  dur={dur:.1f}s  "
                  f"t={warmup_len/SAMPLE_RATE+e.start_time:.1f}s")

    doa_r = monitor.doa.estimate(audio)
    print(f"[全局DOA] {doa_r['angle']:.0f}° {compass(doa_r['angle'])}  "
          f"conf={doa_r['confidence']:.2f}  "
          f"chRMS: {[f'{r:.0f}' for r in doa_r['channel_rms']]}")


def main():
    parser = argparse.ArgumentParser(description="异常声音持续监听 (分时模式)")
    parser.add_argument("--threshold", type=float, default=3.0,
                        help="异常检测阈值 (默认 3.0)")
    parser.add_argument("--ros", action="store_true",
                        help="ROS 模式: 发布 /voice/anomaly_event")
    parser.add_argument("--record", type=float, default=0,
                        help="单次录音 N 秒后退出 (默认持续监听)")
    parser.add_argument("--replay", type=str, default=None,
                        help="回放 PCM 文件 (不连阵列)")
    parser.add_argument("--interval", type=int, default=RECORD_INTERVAL,
                        help=f"录音间隔秒数 (默认 {RECORD_INTERVAL})")
    parser.add_argument("--duration", type=int, default=RECORD_SEC,
                        help=f"每次录音秒数 (默认 {RECORD_SEC})")
    args = parser.parse_args()

    if args.replay:
        replay_file(args.replay, args.threshold)
    elif args.record > 0:
        monitor = AnomalyMonitor(threshold=args.threshold, ros_mode=args.ros)
        monitor.run_once(args.record)
    else:
        monitor = AnomalyMonitor(
            threshold=args.threshold, ros_mode=args.ros,
            record_sec=args.duration, interval=args.interval)
        monitor.run_continuous()


if __name__ == "__main__":
    main()
